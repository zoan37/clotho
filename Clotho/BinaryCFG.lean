/-
  Clotho v5.0: Zero-Assembler-Trust Dual-Architecture Binary CFG & FIFO Fixpoint Verifier
               Targets BOTH AMD RDNA 3.5 (`gfx1151`, Strix Halo, `e_flags=0x4A`)
                       AND  AMD RDNA 4   (`gfx1201`, R9700,      `e_flags=0x4E`)!

  Upgrades Clotho beyond linear ELF scanning AND beyond assembly-text verifiers (like Lachesis):
  Reads RAW compiled `.hsaco` / `elf64-amdgpu` machine-code bytes directly from `.text`,
  decodes exact 32/64/96-bit RDNA 3.5 / RDNA 4 instruction words + register operands
  (`sdata`, `vdst`, `vaddr`, `vdata`, `ssrc`, `vsrc`) + exact PC-relative branch targets
  (`targetPC = pc + 4 + 4 * sext16(imm16)`), constructs the complete binary Control-Flow Graph,
  and runs the formally proved `Clotho.CFG` chaotic worklist fixpoint over hardware FIFOs
  (`kmFifo`, `ldFifo`, `dsFifo`), LDS store drainage (`dsStore`), Wave32 `exec_lo` divergence,
  and RDNA 4 `d16_hi` WAW hazards — with ZERO trust in `llvm-mc` or any disassembler!

  Includes zero-`sorry` Lean 4 binary CFG, EXEC-mask & split-barrier proofs (`[propext, Quot.sound]`):
    - `sext16_branch_target_forward` / `sext16_branch_target_backedge`
    - `decodeBinOp9_sgpr_roundtrip` / `decodeBinOp9_vgpr_roundtrip`
    - `binFifoJoin_drain_sound_left` / `binFifoJoin_drain_sound_right`
    - `execJoin_uniform_left` / `execJoin_uniform_right`
    - `execJoin_savedUnif_left` / `execJoin_savedUnif_right`
    - `execStep_saveAndNarrow_restore_uniform`
    - `execStep_nested_inner_still_diverged` / `execStep_nested_outer_restores_uniform`
    - `execStep_kill_blocks_restore`
    - `splitBarJoin_comm` / `splitBarJoin_idem` / `splitBarJoin_mismatch_conflict`
    - `splitBarStep_signal_wait_roundtrip` / `splitBarStep_double_signal_conflict`
    - `splitBarStep_orphan_wait_conflict` / `splitBarStep_dsStore_in_window_conflict`
    - `splitBarExitSafe_iff_idle`
    - `branchTargetPC_aligned4` / `branchTargetPC_self_loop`
    - `cfiStepSafe_term_last` / `cfiStepSafe_fall_last_unsafe`
    - `cfiStepSafe_badBranch_unsafe` / `cfiStepSafe_unresolved_branch_unsafe`
    - `vopdDecodeVdstY_opposite_parity` / `vopdDecodeVdstY_disjoint`
    - `vopdScalarBusValid_lit_sgpr_unsafe`
    - `vopdBankConflict_same_bank_unsafe`
    - `vopdSrc1BankConflict_same_bank_unsafe`
-/

import Clotho.ISA
import Clotho.WaveSem
import Clotho.CFG
import Clotho.ElfDecode

namespace Clotho.BinaryCFG

open Clotho.ISA
open Clotho.WaveSem
open Clotho.CFG
open Clotho.ElfDecode

/-! ### 1. Hardware Bitfield Decoders & Zero-`sorry` Proofs (`[propext, Quot.sound]`) -/

/-- Exact AMDGPU PC-relative branch target calculation:
    `targetPC = pc + 4 + 4 * sign_extend_16(imm16)` (returns `none` on underflow). -/
def branchTargetPC (pc imm16 : Nat) : Option Nat :=
  let imm := imm16 % 65536
  if imm < 32768 then
    some (pc + 4 + 4 * imm)
  else
    let back := 4 * (65536 - imm)
    if pc + 4 ≥ back then some (pc + 4 - back) else none

theorem sext16_branch_target_forward (pc imm : Nat) (h : imm < 32768) :
    branchTargetPC pc imm = some (pc + 4 + 4 * imm) := by
  unfold branchTargetPC
  have hmod : imm % 65536 = imm := Nat.mod_eq_of_lt (by omega)
  simp [hmod, h]

theorem sext16_branch_target_backedge (pc imm : Nat)
    (hhi : 32768 ≤ imm) (hlt : imm < 65536) (hin : 4 * (65536 - imm) ≤ pc + 4) :
    ∃ tgt, branchTargetPC pc imm = some tgt ∧ tgt ≤ pc := by
  unfold branchTargetPC
  have hmod : imm % 65536 = imm := Nat.mod_eq_of_lt hlt
  have hnot : ¬ (imm < 32768) := by omega
  refine ⟨pc + 4 - 4 * (65536 - imm), ?_, ?_⟩
  · simp [hmod, hnot, hin]
  · omega

/-- Every AMDGPU PC-relative branch from a 4-byte aligned PC lands on a 4-byte aligned target PC. -/
theorem branchTargetPC_aligned4 (pc imm tgt : Nat) (hpc : pc % 4 = 0)
    (h : branchTargetPC pc imm = some tgt) : tgt % 4 = 0 := by
  unfold branchTargetPC at h
  by_cases hlt : imm % 65536 < 32768
  · simp [hlt] at h; omega
  · simp [hlt] at h
    rcases h with ⟨hge, rfl⟩
    omega

/-- Signed `imm16 = -1` (`65535`) forms an exact self-loop (`targetPC = pc`). -/
theorem branchTargetPC_self_loop (pc : Nat) :
    branchTargetPC pc 65535 = some pc := by
  unfold branchTargetPC
  simp

/-- Decode a 9-bit AMDGPU VOP source operand (`0..105` = SGPR, `256..511` = VGPR `v0..v255`,
    other encodings = inline constants / special regs / literal `255`). -/
inductive BinReg where
  | sgpr (n : Nat)
  | vgpr (n : Nat)
  | none
  deriving Repr, BEq, Inhabited

def decodeBinOp9 (code : Nat) : BinReg :=
  let c := code % 512
  if c < 106 then .sgpr c
  else if c ≥ 256 then .vgpr (c - 256)
  else .none

def encodeBinSgpr9 (n : Nat) : Nat := n
def encodeBinVgpr9 (n : Nat) : Nat := 256 + n

theorem decodeBinOp9_sgpr_roundtrip (n : Nat) (h : n < 106) :
    decodeBinOp9 (encodeBinSgpr9 n) = .sgpr n := by
  unfold decodeBinOp9 encodeBinSgpr9
  have hmod : n % 512 = n := Nat.mod_eq_of_lt (by omega)
  simp [hmod, h]

theorem decodeBinOp9_vgpr_roundtrip (n : Nat) (h : n < 256) :
    decodeBinOp9 (encodeBinVgpr9 n) = .vgpr n := by
  unfold decodeBinOp9 encodeBinVgpr9
  have hmod : (256 + n) % 512 = 256 + n := Nat.mod_eq_of_lt (by omega)
  have h1 : ¬ (256 + n < 106) := by omega
  have h2 : 256 + n ≥ 256 := by omega
  simp [hmod, h1, h2]

/-- Direct re-export of the machine-checked FIFO semi-lattice soundness theorems
    specialized to the binary CFG abstract interpreter (`[propext, Quot.sound]`). -/
theorem binFifoJoin_drain_sound_left (a b : List (List Nat)) (k r : Nat)
    (ha : a.length ≤ 64) (hb : b.length ≤ 64)
    (hr : r ∈ fifoRegs (drainFifo a k)) :
    r ∈ fifoRegs (drainFifo (fifoJoin a b) k) :=
  Clotho.CFG.fifoJoin_drain_sound_left a b k r ha hb hr

theorem binFifoJoin_drain_sound_right (a b : List (List Nat)) (k r : Nat)
    (ha : a.length ≤ 64) (hb : b.length ≤ 64)
    (hr : r ∈ fifoRegs (drainFifo b k)) :
    r ∈ fifoRegs (drainFifo (fifoJoin a b) k) :=
  Clotho.CFG.fifoJoin_drain_sound_right a b k r ha hb hr

/-! ### 1b. Binary `EXEC`-Mask Must-Uniformity Lattice & Zero-`sorry` Barrier-Deadlock-Freedom Proofs -/

/--
  Must-Uniformity abstract domain for AMD RDNA 3.5 / RDNA 4 Wave32 `exec_lo` mask:
  - `uniform = true` guarantees `exec_lo = E₀` (full kernel entry mask) on EVERY path reaching this PC.
  - `s ∈ savedUnif` guarantees SGPR `s` holds `E₀` on EVERY path reaching this PC.
  Because RDNA lane-control only narrows `exec_lo` (`exec_lo ⊆ E₀`), restoring via `s_or_b32 exec_lo, ...`
  or `s_mov_b32 exec_lo, s` from any `s ∈ savedUnif` provably restores `exec_lo = E₀` (`uniform = true`).
-/
structure ExecAbs where
  reachable : Bool := false
  uniform   : Bool := true
  savedUnif : List Nat := []
  deriving Repr, BEq, Inhabited

/-- Structured `EXEC`-mask / SGPR uniformity transfer effect decoded from raw machine code. -/
inductive ExecEffect where
  | none
  | saveExecOnly (sdst : Nat)
  | saveAndNarrowExec (sdst : Nat)
  | copySgpr (sdst ssrc : Nat)
  | restoreExecFrom (src : Nat)
  | restoreExecOr (s0 s1 : Nat)
  | divExec
  | killSgprs (dsts : List Nat)
  deriving Repr, BEq, Inhabited

def eraseSgpr (r : Nat) (l : List Nat) : List Nat :=
  l.filter (fun x => x != r)

def eraseSgprs (rs : List Nat) (l : List Nat) : List Nat :=
  l.filter (fun x => !rs.contains x)

/-- Conservative must-analysis lattice join for `ExecAbs` at binary CFG merge points. -/
def execJoin (a b : ExecAbs) : ExecAbs :=
  if !a.reachable then b
  else if !b.reachable then a
  else
    { reachable := true
      uniform   := a.uniform && b.uniform
      savedUnif := a.savedUnif.filter (fun s => b.savedUnif.contains s) }

/-- Abstract transfer function for Wave32 `exec_lo` uniformity and saved-mask SGPR tracking. -/
def execStep (eff : ExecEffect) (st : ExecAbs) : ExecAbs :=
  if !st.reachable then st
  else
    match eff with
    | .none => st
    | .saveExecOnly s =>
      let su := if st.uniform then regInsert s st.savedUnif else eraseSgpr s st.savedUnif
      { st with savedUnif := su }
    | .saveAndNarrowExec s =>
      let su := if st.uniform then regInsert s st.savedUnif else eraseSgpr s st.savedUnif
      { st with uniform := false, savedUnif := su }
    | .copySgpr dst src =>
      let su :=
        if st.savedUnif.contains src then regInsert dst st.savedUnif
        else eraseSgpr dst st.savedUnif
      { st with savedUnif := su }
    | .restoreExecFrom src =>
      { st with uniform := st.savedUnif.contains src }
    | .restoreExecOr s0 s1 =>
      let u := st.savedUnif.contains s0 || st.savedUnif.contains s1
      { st with uniform := u }
    | .divExec =>
      { st with uniform := false }
    | .killSgprs ds =>
      { st with savedUnif := eraseSgprs ds st.savedUnif }

theorem execJoin_uniform_left (a b : ExecAbs)
    (ha : a.reachable = true) (hb : b.reachable = true)
    (hu : (execJoin a b).uniform = true) :
    a.uniform = true := by
  unfold execJoin at hu
  simp [ha, hb] at hu
  exact hu.1

theorem execJoin_uniform_right (a b : ExecAbs)
    (ha : a.reachable = true) (hb : b.reachable = true)
    (hu : (execJoin a b).uniform = true) :
    b.uniform = true := by
  unfold execJoin at hu
  simp [ha, hb] at hu
  exact hu.2

theorem execJoin_savedUnif_left (a b : ExecAbs) (s : Nat)
    (ha : a.reachable = true) (hb : b.reachable = true)
    (hs : s ∈ (execJoin a b).savedUnif) :
    s ∈ a.savedUnif := by
  unfold execJoin at hs
  simp [ha, hb] at hs
  exact hs.1

theorem execJoin_savedUnif_right (a b : ExecAbs) (s : Nat)
    (ha : a.reachable = true) (hb : b.reachable = true)
    (hs : s ∈ (execJoin a b).savedUnif) :
    s ∈ b.savedUnif := by
  unfold execJoin at hs
  simp [ha, hb] at hs
  exact hs.2

/-- Soundness of standard LLVM RDNA `s_and_saveexec_b32 sN, cond` → `s_or_b32 exec_lo, exec_lo, sN`:
    starting from any uniform reachable state, saving+narrowing then restoring `sN` yields `uniform = true`. -/
theorem execStep_saveAndNarrow_restore_uniform (st : ExecAbs) (s : Nat)
    (hr : st.reachable = true) (hu : st.uniform = true) :
    (execStep (.restoreExecFrom s) (execStep (.saveAndNarrowExec s) st)).uniform = true := by
  unfold execStep
  simp [hr, hu, List.contains_iff_mem, mem_regInsert_self]

/-- Soundness of 2-level nested divergence: inner `s_and_saveexec_b32 s2` saves an ALREADY-diverged mask,
    so restoring `s2` alone (`s2 ≠ s1`) STILL leaves `uniform = false` (catching inner-scope barrier deadlocks!). -/
theorem execStep_nested_inner_still_diverged (s1 s2 : Nat) (hne : s2 ≠ s1) :
    let st0 : ExecAbs := { reachable := true, uniform := true, savedUnif := [] }
    let st1 := execStep (.saveAndNarrowExec s1) st0
    let st2 := execStep (.saveAndNarrowExec s2) st1
    let st3 := execStep (.restoreExecFrom s2) st2
    st3.uniform = false := by
  dsimp only [execStep, eraseSgpr, regInsert]
  have h1 : (s1 == s2) = false := beq_false_of_ne (Ne.symm hne)
  have h2 : (s1 != s2) = true := by simp [bne, h1]
  simp [h2, hne]

/-- Soundness of 2-level nested divergence restoration: after inner `s2` is restored,
    restoring the outer saved mask `s1` (`s1 ≠ s2`) restores full uniformity (`uniform = true`)! -/
theorem execStep_nested_outer_restores_uniform (s1 s2 : Nat) (hne : s1 ≠ s2) :
    let st0 : ExecAbs := { reachable := true, uniform := true, savedUnif := [] }
    let st1 := execStep (.saveAndNarrowExec s1) st0
    let st2 := execStep (.saveAndNarrowExec s2) st1
    let st3 := execStep (.restoreExecFrom s2) st2
    let st4 := execStep (.restoreExecFrom s1) st3
    st4.uniform = true := by
  dsimp only [execStep, eraseSgpr, regInsert]
  have h1 : (s1 == s2) = false := beq_false_of_ne hne
  have h2 : (s1 != s2) = true := by simp [bne, h1]
  simp [h2]

/-- Overwriting a saved SGPR `s` kills it from `savedUnif`, preventing a stale `restoreExecFrom s`
    from falsely marking a diverged wave as uniform! -/
theorem execStep_kill_blocks_restore (st : ExecAbs) (s : Nat)
    (hr : st.reachable = true) :
    (execStep (.restoreExecFrom s) (execStep (.killSgprs [s]) st)).uniform = false := by
  unfold execStep eraseSgprs
  simp [hr, List.contains_iff_mem]

/-! ### 1c. RDNA 4 (`gfx1201`) Split-Barrier Protocol Lattice & Zero-`sorry` Proofs -/

/--
  RDNA 4 (`gfx1201`) hardware split-barrier protocol state machine (`s_barrier_signal` / `s_barrier_wait`):
  - `idle`: no outstanding barrier signal in flight.
  - `signaled`: `s_barrier_signal -1` issued; must reach matching `s_barrier_wait 0xffff` with no
    intervening double signal, LDS store inside the barrier window, or kernel exit (`s_endpgm`).
  - `conflict`: protocol error or unbalanced CFG merge (`idle ⊔ signaled = conflict`).
-/
inductive SplitBarAbs where
  | unreachable
  | idle
  | signaled
  | conflict
  deriving Repr, BEq, Inhabited

def splitBarJoin : SplitBarAbs → SplitBarAbs → SplitBarAbs
  | .unreachable, b => b
  | a, .unreachable => a
  | .idle, .idle => .idle
  | .signaled, .signaled => .signaled
  | _, _ => .conflict

def splitBarExitSafe : SplitBarAbs → Bool
  | .idle => true
  | _ => false

theorem splitBarJoin_comm (a b : SplitBarAbs) :
    splitBarJoin a b = splitBarJoin b a := by
  cases a <;> cases b <;> rfl

theorem splitBarJoin_idem (a : SplitBarAbs) :
    splitBarJoin a a = a := by
  cases a <;> rfl

theorem splitBarJoin_mismatch_conflict :
    splitBarJoin .idle .signaled = .conflict := rfl

theorem splitBarExitSafe_iff_idle (st : SplitBarAbs) :
    splitBarExitSafe st = true ↔ st = .idle := by
  cases st <;> simp [splitBarExitSafe]

/-! ### 2. Structured Decoded Binary Instruction & Exact CFG Builder -/

inductive BinFlow where
  | fall
  | uncondBranch (targetPC : Nat)
  | condBranch (targetPC : Nat)
  | badBranch    -- underflowed PC-relative branch target (< 0)
  | term
  deriving Repr, BEq, Inhabited

/-- Pure CFI step-validity predicate for instruction index `i` in a kernel of `n` instructions. -/
def cfiStepSafe (n i : Nat) (flow : BinFlow) (tgtResolved : Option Nat) : Bool :=
  match flow with
  | .term => true
  | .badBranch => false
  | .fall => i + 1 < n
  | .uncondBranch _ => tgtResolved.isSome
  | .condBranch _ => tgtResolved.isSome && (i + 1 < n)

theorem cfiStepSafe_term_last (n : Nat) :
    cfiStepSafe n (n - 1) .term none = true := rfl

theorem cfiStepSafe_fall_last_unsafe (n : Nat) (hn : 0 < n) :
    cfiStepSafe n (n - 1) .fall none = false := by
  unfold cfiStepSafe
  have : ¬ (n - 1 + 1 < n) := by omega
  simp [this]

theorem cfiStepSafe_badBranch_unsafe (n i : Nat) (r : Option Nat) :
    cfiStepSafe n i .badBranch r = false := rfl

theorem cfiStepSafe_unresolved_branch_unsafe (n i tgt : Nat) :
    cfiStepSafe n i (.uncondBranch tgt) none = false ∧
    cfiStepSafe n i (.condBranch tgt) none = false := ⟨rfl, rfl⟩

/-! ### 1d. RDNA 3.5 & RDNA 4 `VOPD` Dual-Issue Hardware Legality & Zero-`sorry` Proofs -/

/-- Hardware `vdstY` decoder for `VOPD` (`0xC8..0xCB`): bit 0 of `vdstY` is hardware-inverted from `vdstX`! -/
def vopdDecodeVdstY (vdstX vdstYHi : Nat) : Nat :=
  2 * vdstYHi + (1 - vdstX % 2)

/-- Zero-axiom proof: `VOPD` hardware encoding guarantees `vdstX` and `vdstY` have opposite parity. -/
theorem vopdDecodeVdstY_opposite_parity (vdstX vdstYHi : Nat) :
    vopdDecodeVdstY vdstX vdstYHi % 2 ≠ vdstX % 2 := by
  unfold vopdDecodeVdstY
  omega

/-- Zero-axiom proof: `VOPD` hardware encoding guarantees `vdstX ≠ vdstY` (zero intra-bundle WAW!). -/
theorem vopdDecodeVdstY_disjoint (vdstX vdstYHi : Nat) :
    vopdDecodeVdstY vdstX vdstYHi ≠ vdstX := by
  intro h
  have hp := vopdDecodeVdstY_opposite_parity vdstX vdstYHi
  rw [h] at hp
  exact hp rfl

/-- RDNA 3.5 / RDNA 4 `VOPD` scalar/literal bus legality check:
    - Up to 2 SGPRs (`< 106`) are allowed (`s_a`, `s_b`) on the dual scalar bus
    - Cannot combine a 32-bit inline literal (`255`) with an SGPR (`< 106`) -/
def vopdScalarBusValid (srcx0 srcy0 : Nat) : Bool :=
  let xSgpr := srcx0 < 106
  let ySgpr := srcy0 < 106
  let xLit  := srcx0 == 255
  let yLit  := srcy0 == 255
  if (xLit && ySgpr) || (yLit && xSgpr) then false
  else true

/-- RDNA 3.5 (`gfx1151`) `VOPD` VGPR 4-bank port-0 check (`srcx0` vs `srcy0`).
    RDNA 4 (`gfx1201`) upgraded VGPR port-0 to lift this restriction! -/
def vopdSrc0BankValid (srcx0 srcy0 : Nat) : Bool :=
  if srcx0 >= 256 && srcy0 >= 256 then
    (srcx0 - 256) % 4 != (srcy0 - 256) % 4
  else true

/-- RDNA 3.5 & RDNA 4 `VOPD` VGPR 4-bank port-1 check (`vsrcx1` vs `vsrcy1` for binary ops). -/
def vopdSrc1BankValid (opx opy vsrcx1 vsrcy1 : Nat) : Bool :=
  let xUses1 := opx != 8 && opx != 9
  let yUses1 := opy != 8 && opy != 9
  if xUses1 && yUses1 then vsrcx1 % 4 != vsrcy1 % 4
  else true

/-- Architecture-aware RDNA 3.5 (`gfx1151`) & RDNA 4 (`gfx1201`) `VOPD` hardware legality predicate. -/
def vopdLegal (isGfx11 : Bool) (opx opy srcx0 vsrcx1 srcy0 vsrcy1 : Nat) : Bool :=
  vopdScalarBusValid srcx0 srcy0 &&
  (!isGfx11 || vopdSrc0BankValid srcx0 srcy0) &&
  vopdSrc1BankValid opx opy vsrcx1 vsrcy1

theorem vopdScalarBusValid_lit_sgpr_unsafe (s : Nat) (hs : s < 106) :
    vopdScalarBusValid 255 s = false ∧ vopdScalarBusValid s 255 = false := by
  unfold vopdScalarBusValid
  have h255 : ¬ (255 < 106) := by omega
  have hne : (s == 255) = false := beq_false_of_ne (by omega)
  simp [hs, h255, hne]

theorem vopdBankConflict_same_bank_unsafe (v0 v1 : Nat) (hb : v0 % 4 = v1 % 4) :
    vopdSrc0BankValid (256 + v0) (256 + v1) = false := by
  unfold vopdSrc0BankValid
  have hge0 : 256 + v0 ≥ 256 := by omega
  have hge1 : 256 + v1 ≥ 256 := by omega
  have hsub0 : 256 + v0 - 256 = v0 := by omega
  have hsub1 : 256 + v1 - 256 = v1 := by omega
  simp [hge0, hge1, hsub0, hsub1, hb]

theorem vopdSrc1BankConflict_same_bank_unsafe (v0 v1 : Nat) (hb : v0 % 4 = v1 % 4) :
    vopdSrc1BankValid 0 0 v0 v1 = false := by
  unfold vopdSrc1BankValid
  simp [hb]

inductive BinEffect where
  | none
  | sLoad (dstSgprs : List Nat)
  | vLoad (dstVgprs : List Nat) (isD16Hi : Bool)
  | dsLoad (dstVgprs : List Nat)
  | dsStore
  | waitKm (cnt : Nat)
  | waitLd (cnt : Nat)
  | waitDs (cnt : Nat)
  | waitLdDs (ldCnt dsCnt : Nat)
  | waitGfx11 (vmcnt lgkmcnt : Nat)
  | barrierSignal
  | barrierWait
  | barrierGfx11
  | saveExec (s : Nat)
  | divExec
  | restoreExec (s : Nat)
  deriving Repr, BEq, Inhabited

def splitBarStep (eff : BinEffect) (st : SplitBarAbs) : SplitBarAbs :=
  match st with
  | .unreachable => .unreachable
  | .conflict => .conflict
  | .idle =>
    match eff with
    | .barrierSignal => .signaled
    | .barrierWait => .conflict
    | _ => .idle
  | .signaled =>
    match eff with
    | .barrierWait => .idle
    | .barrierSignal => .conflict
    | .dsStore => .conflict
    | _ => .signaled

theorem splitBarStep_signal_wait_roundtrip :
    splitBarStep .barrierWait (splitBarStep .barrierSignal .idle) = .idle := rfl

theorem splitBarStep_double_signal_conflict :
    splitBarStep .barrierSignal .signaled = .conflict := rfl

theorem splitBarStep_orphan_wait_conflict :
    splitBarStep .barrierWait .idle = .conflict := rfl

theorem splitBarStep_dsStore_in_window_conflict :
    splitBarStep .dsStore .signaled = .conflict := rfl

structure BinInst where
  pc       : Nat
  byteLen  : Nat
  flow     : BinFlow := .fall
  effect   : BinEffect := .none
  execEff  : ExecEffect := .none
  isVopd   : Bool := false
  vopdOk   : Bool := true
  srcSgprs : List Nat := []
  srcVgprs : List Nat := []
  deriving Repr, Inhabited

def regRange (base width : Nat) : List Nat :=
  (List.range width).map (fun i => base + i)

def pushOp9 (code : Nat) (ss vs : List Nat) : List Nat × List Nat :=
  match decodeBinOp9 code with
  | .sgpr s => (s :: ss, vs)
  | .vgpr v => (ss, v :: vs)
  | .none   => (ss, vs)

def pushSgpr8 (code : Nat) (ss : List Nat) : List Nat :=
  let c := code % 256
  if c < 106 then c :: ss else ss

/-- Binary search for an exact byte PC in a sorted array of decoded instruction PCs. -/
def findPcIdx (pcs : Array Nat) (target : Nat) : Option Nat := Id.run do
  let mut lo : Nat := 0
  let mut hi : Nat := pcs.size
  while lo < hi do
    let mid := (lo + hi) / 2
    let v := pcs[mid]!
    if v == target then return some mid
    else if v < target then lo := mid + 1
    else hi := mid
  return none

/-- Decode raw `.text` machine code of a compiled `gfx1151` or `gfx1201` kernel
    into an ordered array of structured `BinInst` nodes! -/
def decodeBinaryInsts (kb : ElfKernelBin) : Array BinInst := Id.run do
  let b := kb.bytes
  let isGfx11 := kb.arch == .gfx1151
  let mut pc : Nat := 0
  let mut out : Array BinInst := #[]

  while pc + 4 <= b.size do
    let w0 := u32le b pc
    let top8 := (w0 >>> 24).toNat
    let top6 := (w0 >>> 26).toNat
    let top9 := (w0 >>> 23).toNat
    let top7 := (w0 >>> 25).toNat
    let top2 := (w0 >>> 30).toNat

    -- 1a. RDNA 4 (`gfx1201`) 96-bit VFLAT / VGLOBAL / VSCRATCH (`0xEC`, `0xED`, `0xEE`)
    if !isGfx11 && (top8 == 0xEC || top8 == 0xED || top8 == 0xEE) && pc + 12 <= b.size then
      let w1 := u32le b (pc + 4)
      let w2 := u32le b (pc + 8)
      let op := ((w0 >>> 14) &&& 0xFF).toNat
      let saddr := (w0 &&& 0x7F).toNat
      let vdst := (w1 &&& 0xFF).toNat
      let vdata := ((w1 >>> 23) &&& 0xFF).toNat
      let vaddr := (w2 &&& 0xFF).toNat
      let mut srcS : List Nat := []
      let mut srcV : List Nat := []
      if top8 == 0xED then
        -- VSCRATCH (`0xED`): 32-bit `saddr` (`[saddr]` only!), 32-bit `vaddr` only when `sve` (w1 bit 20) set
        if saddr < 106 then srcS := [saddr]
        if ((w1 >>> 20) &&& 1) == 1 then srcV := [vaddr]
      else if saddr < 106 then
        srcS := [saddr, saddr + 1]
        srcV := [vaddr]
      else
        srcV := [vaddr, vaddr + 1]
      let mut eff : BinEffect := .none
      if op < 0x18 || (op >= 0x20 && op <= 0x25) then
        -- Load into `vdst` (incl. `d16` loads `0x20..0x25`)
        let width :=
          if op == 0x15 then 2
          else if op == 0x16 then 3
          else if op == 0x17 then 4
          else 1
        let isD16Hi := (op == 0x22 || op == 0x23 || op == 0x24 || op == 0x25)
        eff := .vLoad (regRange vdst width) isD16Hi
      else if op < 0x20 || (op >= 0x26 && op < 0x2A) then
        -- Store reads `vdata`
        let width :=
          if op == 0x1D then 2
          else if op == 0x1E then 3
          else if op == 0x1F then 4
          else 1
        srcV := srcV ++ regRange vdata width
      else
        -- Atomic reads `vdata`; if `glc`/`return` (`bit 21` of w1) also writes `vdst`
        srcV := vdata :: srcV
        if ((w1 >>> 21) &&& 1) == 1 then
          eff := .vLoad [vdst] false
      out := out.push { pc, byteLen := 12, flow := .fall, effect := eff, srcSgprs := srcS, srcVgprs := srcV }
      pc := pc + 12

    -- 1b. RDNA 3.5 (`gfx1151`) 64-bit FLAT / GLOBAL / SCRATCH (`0xDC`, `0xDD`)
    else if isGfx11 && (top8 == 0xDC || top8 == 0xDD) && pc + 8 <= b.size then
      let w1 := u32le b (pc + 4)
      let seg := ((w0 >>> 16) &&& 0x3).toNat  -- 0=FLAT, 1=SCRATCH (32-bit vaddr!), 2=GLOBAL
      let op := ((w0 >>> 18) &&& 0x7F).toNat
      let vdst := ((w1 >>> 24) &&& 0xFF).toNat
      let saddr := ((w1 >>> 16) &&& 0x7F).toNat
      let vdata := ((w1 >>> 8) &&& 0xFF).toNat
      let vaddr := (w1 &&& 0xFF).toNat
      let sve := ((w0 >>> 13) &&& 1) == 1     -- SCRATCH vaddr enable bit (`0` => `off`, no VGPR read!)
      let mut srcS : List Nat := []
      let mut srcV : List Nat := []
      if seg == 1 then
        if saddr < 106 then srcS := [saddr]
        if sve then srcV := [vaddr]
      else if saddr < 106 then
        srcS := [saddr, saddr + 1]
        srcV := [vaddr]
      else
        srcV := [vaddr, vaddr + 1]
      let mut eff : BinEffect := .none
      if op < 0x18 || (op >= 0x20 && op <= 0x23) then
        let width :=
          if op == 0x15 then 2
          else if op == 0x16 then 3
          else if op == 0x17 then 4
          else 1
        eff := .vLoad (regRange vdst width) false
      else if op < 0x20 || (op >= 0x24 && op < 0x2A) then
        let width :=
          if op == 0x1D then 2
          else if op == 0x1E then 3
          else if op == 0x1F then 4
          else 1
        srcV := srcV ++ regRange vdata width
      else
        srcV := vdata :: srcV
        if ((w0 >>> 14) &&& 1) == 1 then
          eff := .vLoad [vdst] false
      out := out.push { pc, byteLen := 8, flow := .fall, effect := eff, srcSgprs := srcS, srcVgprs := srcV }
      pc := pc + 8

    -- 2. 64-bit SMEM (`0xF4` on BOTH gfx1151 & gfx1201)
    else if top8 == 0xF4 && pc + 8 <= b.size then
      let op := if isGfx11 then ((w0 >>> 18) &&& 0xFF).toNat else ((w0 >>> 13) &&& 0xFF).toNat
      let sdata := ((w0 >>> 6) &&& 0x7F).toNat
      let sbase := (w0 &&& 0x3F).toNat * 2
      let srcS := if sbase + 1 < 106 then [sbase, sbase + 1] else []
      let (eff, exEff) :=
        if op <= 4 && sdata < 106 then
          let width := match op with | 0 => 1 | 1 => 2 | 2 => 4 | 3 => 8 | _ => 16
          let dsts := regRange sdata width
          (.sLoad dsts, ExecEffect.killSgprs dsts)
        else (.none, ExecEffect.none)
      out := out.push { pc, byteLen := 8, flow := .fall, effect := eff, execEff := exEff, srcSgprs := srcS }
      pc := pc + 8

    -- 3. 64-bit LDS / DS (`top6 == 0x36`, i.e. `0xD8..0xDB` on BOTH gfx1151 & gfx1201)
    else if top6 == 0x36 && pc + 8 <= b.size then
      let w1 := u32le b (pc + 4)
      let op := ((w0 >>> 18) &&& 0xFF).toNat
      let vdst := ((w1 >>> 24) &&& 0xFF).toNat
      let vdata0 := ((w1 >>> 8) &&& 0xFF).toNat
      let vaddr := (w1 &&& 0xFF).toNat
      let isStore :=
        op == 0x0D || op == 0x0E || op == 0x0F || op == 0x1E || op == 0x1F ||
        op == 0x3E || op == 0x3F || op == 0x4D || op == 0x4E || op == 0x4F ||
        op == 0x70 || op == 0x71 || op == 0xDE || op == 0xDF
      let isLoad :=
        op == 0x36 || op == 0x37 || op == 0x38 || op == 0x39 || op == 0x3A || op == 0x3B ||
        op == 0x3C || op == 0x3D || op == 0x76 || op == 0x77 || op == 0x78 || op == 0x7E || op == 0x7F ||
        op == 0xFE || op == 0xFF
      let isPerm := op == 0x35 || op == 0xB5 || op == 0xB6 || op == 0xB7
      let (eff, srcV) :=
        if isStore then
          (.dsStore, [vaddr, vdata0])
        else if isLoad then
          let width :=
            if op == 0x77 || op == 0x78 || op == 0xFF then 4
            else if op == 0xFE then 3
            else if op == 0x76 || op == 0x37 || op == 0x38 then 2
            else 1
          (.dsLoad (regRange vdst width), [vaddr])
        else if isPerm then
          (.dsLoad [vdst], [vaddr, vdata0])
        else
          (.none, [vaddr])
      out := out.push { pc, byteLen := 8, flow := .fall, effect := eff, srcVgprs := srcV }
      pc := pc + 8

    -- 4. 64-bit VOPD Dual-Issue (`0xC8..0xCB` on BOTH gfx1151 & gfx1201)
    else if top6 == 0x32 && pc + 8 <= b.size then
      let w1 := u32le b (pc + 4)
      let srcx0 := (w0 &&& 0x1FF).toNat
      let vsrcx1 := ((w0 >>> 9) &&& 0xFF).toNat
      let srcy0 := (w1 &&& 0x1FF).toNat
      let vsrcy1 := ((w1 >>> 9) &&& 0xFF).toNat
      let opx := ((w0 >>> 22) &&& 0xF).toNat
      let opy := ((w0 >>> 17) &&& 0x1F).toNat
      let hasLit := srcx0 == 255 || srcy0 == 255
      let (ss1, vs1) := pushOp9 srcx0 [] []
      let (ss2, vs2) := pushOp9 srcy0 ss1 vs1
      -- Only add vsrc1 when op is binary (not v_dual_mov_b32 = op 8 / v_dual_fmac? keep op 8,9 unary)
      let vs3 := if opx == 8 || opx == 9 then vs2 else vsrcx1 :: vs2
      let vs4 := if opy == 8 || opy == 9 then vs3 else vsrcy1 :: vs3
      let vOk := vopdLegal isGfx11 opx opy srcx0 vsrcx1 srcy0 vsrcy1
      let blen := if hasLit && pc + 12 <= b.size then 12 else 8
      out := out.push { pc, byteLen := blen, flow := .fall, isVopd := true, vopdOk := vOk, srcSgprs := ss2, srcVgprs := vs4 }
      pc := pc + blen

    -- 5. 64-bit VOP3P / WMMA (`0xCC`), VOP3 (`0xD4..0xD7`), VINTERP (`0xCD`)
    else if (top8 == 0xCC || top8 == 0xCD || top6 == 0x35) && pc + 8 <= b.size then
      let w1 := u32le b (pc + 4)
      let s0 := (w1 &&& 0x1FF).toNat
      let s1 := ((w1 >>> 9) &&& 0x1FF).toNat
      let s2 := ((w1 >>> 18) &&& 0x1FF).toNat
      let hasLit := s0 == 255 || s1 == 255 || s2 == 255
      let (ss1, vs1) := pushOp9 s0 [] []
      let (ss2, vs2) := pushOp9 s1 ss1 vs1
      -- Note: 2-operand VOP3 ops leave unused `s2 == 0`; only decode `s2` when VGPR (`≥256`) or non-zero SGPR!
      let (ss3, vs3) :=
        if s2 >= 256 || (s2 > 0 && s2 < 106) then pushOp9 s2 ss2 vs2
        else (ss2, vs2)
      -- Detect VOP3 `v_cmpx_*_e64` (`op ∈ 0x80..0xFF`) + Wave32 `v_cmp_*` writing SGPR `sdst` (`op < 0x80`)
      let vop3Op := ((w0 >>> 16) &&& 0x3FF).toNat
      let vop3Sdst := (w0 &&& 0x7F).toNat
      let (eff, exEff) :=
        if top6 == 0x35 && vop3Op >= 0x80 && vop3Op <= 0xFF then
          (.divExec, ExecEffect.divExec)
        else if top6 == 0x35 && vop3Op < 0x80 && vop3Sdst < 106 then
          (.none, ExecEffect.killSgprs [vop3Sdst])
        else (.none, ExecEffect.none)
      let blen := if hasLit && pc + 12 <= b.size then 12 else 8
      out := out.push { pc, byteLen := blen, flow := .fall, effect := eff, execEff := exEff, srcSgprs := ss3, srcVgprs := vs3 }
      pc := pc + blen

    -- 6. 32-bit SOPP (`0xBF`) — waits, barriers, PC-relative branches, `s_endpgm`!
    else if top8 == 0xBF then
      let op := ((w0 >>> 16) &&& 0xFF).toNat
      let imm := (w0 &&& 0xFFFF).toNat
      if op == 0xB0 then
        -- `s_endpgm`
        out := out.push { pc, byteLen := 4, flow := .term }
        pc := pc + 4
      else if op == 0xA0 then
        -- `s_branch` (unconditional)
        let fl := match branchTargetPC pc imm with | some t => .uncondBranch t | none => .badBranch
        out := out.push { pc, byteLen := 4, flow := fl }
        pc := pc + 4
      else if op >= 0xA1 && op <= 0xA6 then
        -- `s_cbranch_scc0/scc1/vccz/vccnz/execz/execnz`
        let fl := match branchTargetPC pc imm with | some t => .condBranch t | none => .badBranch
        out := out.push { pc, byteLen := 4, flow := fl }
        pc := pc + 4
      else if isGfx11 && op == 0x89 then
        -- RDNA 3.5 `s_waitcnt`
        out := out.push { pc, byteLen := 4, flow := .fall,
                          effect := .waitGfx11 (decodeGfx11Vmcnt imm) (decodeGfx11Lgkmcnt imm) }
        pc := pc + 4
      else if isGfx11 && op == 0xBD then
        out := out.push { pc, byteLen := 4, flow := .fall, effect := .barrierGfx11 }
        pc := pc + 4
      else if !isGfx11 && op == 0xC0 then
        out := out.push { pc, byteLen := 4, flow := .fall, effect := .waitLd (imm % 64) }
        pc := pc + 4
      else if !isGfx11 && op == 0xC6 then
        out := out.push { pc, byteLen := 4, flow := .fall, effect := .waitDs (imm % 64) }
        pc := pc + 4
      else if !isGfx11 && op == 0xC7 then
        out := out.push { pc, byteLen := 4, flow := .fall, effect := .waitKm (imm % 64) }
        pc := pc + 4
      else if !isGfx11 && op == 0xC8 then
        out := out.push { pc, byteLen := 4, flow := .fall,
                          effect := .waitLdDs (decodeGfx12WaitLd imm) (decodeGfx12WaitDs imm) }
        pc := pc + 4
      else if !isGfx11 && op == 0xC9 then
        out := out.push { pc, byteLen := 4, flow := .fall, effect := .waitDs (decodeGfx12WaitDs imm) }
        pc := pc + 4
      else if !isGfx11 && op == 0x94 then
        out := out.push { pc, byteLen := 4, flow := .fall, effect := .barrierWait }
        pc := pc + 4
      else
        out := out.push { pc, byteLen := 4, flow := .fall }
        pc := pc + 4

    -- 7. SOP1 (`top9 == 0x17D`) — `s_barrier_signal`, `s_setpc_b64`, `s_*_saveexec_*`, `s_mov_b32`
    else if top9 == 0x17D then
      let sop1Op := ((w0 >>> 8) &&& 0xFF).toNat
      let sdst := ((w0 >>> 16) &&& 0x7F).toNat
      let ssrc0 := (w0 &&& 0xFF).toNat
      let hasLit := ssrc0 == 255
      let blen := if hasLit && pc + 8 <= b.size then 8 else 4
      let srcS := pushSgpr8 ssrc0 []
      if !isGfx11 && sop1Op == 0x4E then
        out := out.push { pc, byteLen := blen, flow := .fall, effect := .barrierSignal }
      else if sop1Op == 0x48 then
        -- `s_setpc_b64` ABI callee return
        out := out.push { pc, byteLen := blen, flow := .term, srcSgprs := srcS }
      else if sop1Op == 0x00 && sdst == 0x7E then
        -- `s_mov_b32 exec_lo, src`: restores uniformity iff `src` is in `savedUnif`!
        let exEff := if ssrc0 < 106 then ExecEffect.restoreExecFrom ssrc0 else ExecEffect.divExec
        out := out.push { pc, byteLen := blen, flow := .fall, execEff := exEff, srcSgprs := srcS }
      else if sop1Op == 0x00 && ssrc0 == 0x7E && sdst < 106 then
        -- `s_mov_b32 sN, exec_lo`
        out := out.push { pc, byteLen := blen, flow := .fall, effect := .saveExec sdst,
                          execEff := .saveExecOnly sdst }
      else if sop1Op == 0x00 && sdst < 106 && ssrc0 < 106 then
        -- `s_mov_b32 sdst, ssrc`: propagate saved uniformity if `ssrc` holds entry `exec_lo`!
        out := out.push { pc, byteLen := blen, flow := .fall, execEff := .copySgpr sdst ssrc0, srcSgprs := srcS }
      else if sop1Op >= 0x20 && sop1Op <= 0x33 && sdst < 106 then
        -- `s_*_saveexec_b32/b64 sN, src` (saves exec into sN and narrows/mutates exec!)
        out := out.push { pc, byteLen := blen, flow := .fall, effect := .saveExec sdst,
                          execEff := .saveAndNarrowExec sdst, srcSgprs := srcS }
      else if sdst == 0x7E then
        out := out.push { pc, byteLen := blen, flow := .fall, effect := .divExec, execEff := .divExec, srcSgprs := srcS }
      else if sdst < 106 then
        let kills := if sop1Op % 2 == 1 && sop1Op <= 0x3F then [sdst, sdst + 1] else [sdst]
        out := out.push { pc, byteLen := blen, flow := .fall, execEff := .killSgprs kills, srcSgprs := srcS }
      else
        out := out.push { pc, byteLen := blen, flow := .fall, srcSgprs := srcS }
      pc := pc + blen

    -- 8. SOPC (`top9 == 0x17E`)
    else if top9 == 0x17E then
      let s0 := (w0 &&& 0xFF).toNat
      let s1 := ((w0 >>> 8) &&& 0xFF).toNat
      let hasLit := s0 == 255 || s1 == 255
      let blen := if hasLit && pc + 8 <= b.size then 8 else 4
      let srcS := pushSgpr8 s1 (pushSgpr8 s0 [])
      out := out.push { pc, byteLen := blen, flow := .fall, srcSgprs := srcS }
      pc := pc + blen

    -- 9. SOP2 (`top2 == 2 && top4 != 0xB`, i.e. `0x80..0xAF` — excludes SOPK `0xB0..0xBD`, SOP1/C `0xBE`, SOPP `0xBF`!)
    else if top2 == 2 && (w0 >>> 28).toNat != 0xB then
      let sop2Op := ((w0 >>> 23) &&& 0x7F).toNat
      let sdst := ((w0 >>> 16) &&& 0x7F).toNat
      let s0 := (w0 &&& 0xFF).toNat
      let s1 := ((w0 >>> 8) &&& 0xFF).toNat
      let hasLit := s0 == 255 || s1 == 255
      let blen := if hasLit && pc + 8 <= b.size then 8 else 4
      let srcS := pushSgpr8 s1 (pushSgpr8 s0 [])
      let (eff, exEff) :=
        if sop2Op == 0x18 && sdst == 0x7E then
          -- `s_or_b32 exec_lo, s0, s1`: restores uniformity if either operand is a saved uniform SGPR!
          if s0 == 0x7E && s1 < 106 then (.restoreExec s1, ExecEffect.restoreExecFrom s1)
          else if s1 == 0x7E && s0 < 106 then (.restoreExec s0, ExecEffect.restoreExecFrom s0)
          else if s0 < 106 && s1 < 106 then (.none, ExecEffect.restoreExecOr s0 s1)
          else (.divExec, ExecEffect.divExec)
        else if sdst == 0x7E then
          -- Any other SOP2 write to `exec_lo` (`s_and_b32`, `s_xor_b32`, `s_and_not1_b32`, ...)
          (.divExec, ExecEffect.divExec)
        else if sdst < 106 then
          let is64 := sop2Op == 0x17 || sop2Op == 0x19 || sop2Op == 0x1B || sop2Op == 0x1D ||
                      sop2Op == 0x1F || sop2Op == 0x21 || sop2Op == 0x23
          (.none, ExecEffect.killSgprs (if is64 then [sdst, sdst + 1] else [sdst]))
        else (.none, ExecEffect.none)
      out := out.push { pc, byteLen := blen, flow := .fall, effect := eff, execEff := exEff, srcSgprs := srcS }
      pc := pc + blen

    -- 10. VOP1 (`top7 == 0x3F`)
    else if top7 == 0x3F then
      let s0 := (w0 &&& 0x1FF).toNat
      let hasLit := s0 == 255
      let blen := if hasLit && pc + 8 <= b.size then 8 else 4
      let (srcS, srcV) := pushOp9 s0 [] []
      out := out.push { pc, byteLen := blen, flow := .fall, srcSgprs := srcS, srcVgprs := srcV }
      pc := pc + blen

    -- 11. VOPC (`top7 == 0x3E`) — including `v_cmpx_*_e32` (`top8 == 0x7D`!)
    else if top7 == 0x3E then
      let s0 := (w0 &&& 0x1FF).toNat
      let v1 := ((w0 >>> 9) &&& 0xFF).toNat
      let hasLit := s0 == 255
      let blen := if hasLit && pc + 8 <= b.size then 8 else 4
      let (srcS, srcV0) := pushOp9 s0 [] []
      let (eff, exEff) := if top8 == 0x7D then (.divExec, ExecEffect.divExec) else (.none, ExecEffect.none)
      out := out.push { pc, byteLen := blen, flow := .fall, effect := eff, execEff := exEff,
                        srcSgprs := srcS, srcVgprs := v1 :: srcV0 }
      pc := pc + blen

    -- 12. VOP2 (`top1 == 0`, i.e. `0x00..0x7B` after VOPC/VOP1 `0x7C..0x7F`)
    else if (w0 >>> 31).toNat == 0 then
      let op := ((w0 >>> 25) &&& 0x3F).toNat
      let s0 := (w0 &&& 0x1FF).toNat
      let v1 := ((w0 >>> 9) &&& 0xFF).toNat
      let hasLit := s0 == 255 || op == 0x2C || op == 0x2D || op == 0x37 || op == 0x38
      let blen := if hasLit && pc + 8 <= b.size then 8 else 4
      let (srcS, srcV0) := pushOp9 s0 [] []
      out := out.push { pc, byteLen := blen, flow := .fall,
                        srcSgprs := srcS, srcVgprs := v1 :: srcV0 }
      pc := pc + blen

    -- 12b. 64-bit MUBUF / MTBUF (`top6 == 0x38`, i.e. `0xE0..0xE3` — e.g. `buffer_gl0_inv`)
    else if top6 == 0x38 && pc + 8 <= b.size then
      out := out.push { pc, byteLen := 8, flow := .fall }
      pc := pc + 8

    -- 13. Fallback 32-bit SOPK (`0xB0..0xBD`) / misc (+ inline literal if applicable)
    else
      let blen := if hasInlineLiteral32 w0 && pc + 8 <= b.size then 8 else 4
      let sdst := ((w0 >>> 16) &&& 0x7F).toNat
      let exEff :=
        if (w0 >>> 28).toNat == 0xB && top8 != 0xBE && top8 != 0xBF then
          if sdst == 0x7E then ExecEffect.divExec
          else if sdst < 106 then ExecEffect.killSgprs [sdst]
          else ExecEffect.none
        else ExecEffect.none
      out := out.push { pc, byteLen := blen, flow := .fall, execEff := exEff }
      pc := pc + blen

  return out

/-! ### 3. Binary CFG Fixpoint Abstract Interpreter (`Clotho.CFG` Lattice on Raw `.hsaco`) -/

def transferBinInst (inst : BinInst) (st : AbsState) : AbsState :=
  if !st.reachable then st
  else
    match inst.effect with
    | .sLoad dst => { st with kmFifo := st.kmFifo ++ [dst] }
    | .vLoad dst _ => { st with ldFifo := st.ldFifo ++ [dst] }
    | .dsLoad dst => { st with dsFifo := st.dsFifo ++ [dst] }
    | .dsStore => { st with dsFifo := st.dsFifo ++ [[]], dsStore := true }
    | .waitKm cnt => { st with kmFifo := drainFifo st.kmFifo cnt }
    | .waitLd cnt => { st with ldFifo := drainFifo st.ldFifo cnt }
    | .waitDs cnt =>
      { st with dsFifo := drainFifo st.dsFifo cnt,
                dsStore := if cnt == 0 then false else st.dsStore }
    | .waitLdDs ldCnt dsCnt =>
      { st with ldFifo := drainFifo st.ldFifo ldCnt,
                dsFifo := drainFifo st.dsFifo dsCnt,
                dsStore := if dsCnt == 0 then false else st.dsStore }
    | .waitGfx11 vm lgkm =>
      let ldF := if vm < 63 then drainFifo st.ldFifo vm else st.ldFifo
      let (kmF, dsF, dsSt) :=
        if lgkm < 63 then
          (drainFifo st.kmFifo lgkm, drainFifo st.dsFifo lgkm, if lgkm == 0 then false else st.dsStore)
        else
          (st.kmFifo, st.dsFifo, st.dsStore)
      { st with ldFifo := ldF, kmFifo := kmF, dsFifo := dsF, dsStore := dsSt }
    | .barrierGfx11 => { st with dsStore := false }
    | .saveExec s => { st with execSaved := some s }
    | .divExec => { st with execDiv := true }
    | .restoreExec s =>
      if st.execSaved == some s then { st with execDiv := false } else st
    | _ => st

/-- Complete Binary CFG Fixpoint Verification Report for a raw compiled `.hsaco` kernel. -/
structure BinCFGReport where
  kernelName     : String
  arch           : Arch
  byteLen        : Nat
  instCount      : Nat
  basicBlocks    : Nat
  backEdges      : Nat
  fixpointIters  : Nat
  hasTerminator  : Bool
  kmHazards      : List (Nat × Nat) := []  -- (bytePC, sgpr)
  loadHazards    : List (Nat × Nat) := []  -- (bytePC, vgpr)
  dsHazards      : List (Nat × Nat) := []  -- (bytePC, vgpr)
  wawHazards     : List (Nat × Nat) := []  -- (bytePC, vgpr)
  barrierDsErrs   : List Nat := []          -- bytePC
  barrierDivErrs  : List Nat := []          -- bytePC (barrier executed under non-uniform EXEC!)
  splitBarErrs    : List Nat := []          -- bytePC (RDNA 4 split-barrier protocol fault!)
  cfiErrs         : List (Nat × Nat) := []  -- (bytePC, badTargetPC) (OOB/mid-inst jump or fall-off-end!)
  vopdErrs        : List Nat := []          -- bytePC (illegal RDNA 3.5/4 VOPD scalar/bank dual-issue bundle!)
  barriersProofd  : Nat := 0                -- count of barriers proved uniform (deadlock-free!)
  splitBarsProofd : Nat := 0                -- count of RDNA 4 signal->wait pairs proved balanced!
  branchesProofd  : Nat := 0                -- count of reachable branches proved CFI-aligned to valid insts!
  vopdProofd      : Nat := 0                -- count of reachable VOPD dual-issue bundles proved hardware-legal!
  ok              : Bool
  deriving Repr

/--
  Run Clotho v5.0 Binary CFG Chaotic Worklist Fixpoint Verification directly on raw `.hsaco`
  ELF `.text` bytes — ZERO disassembler, ZERO assembler trust!
-/
def verifyBinaryCFG (kb : ElfKernelBin) (maxIters : Nat := 256) : BinCFGReport := Id.run do
  let insts := decodeBinaryInsts kb
  let n := insts.size
  if n == 0 then
    return {
      kernelName := kb.name, arch := kb.arch, byteLen := kb.bytes.size,
      instCount := 0, basicBlocks := 0, backEdges := 0, fixpointIters := 0,
      hasTerminator := false, ok := false
    }

  let pcs : Array Nat := insts.map (fun ins => ins.pc)

  -- Build exact binary CFG successor table + count basic block leaders & loop back-edges
  let mut succs : Array (List Nat) := Array.replicate n []
  let mut isLeader : Array Bool := Array.replicate n false
  isLeader := isLeader.set! 0 true
  let mut backEdges := 0
  let mut hasTerm := false

  for i in [:n] do
    let ins := insts[i]!
    let fall := if i + 1 < n then [i + 1] else []
    match ins.flow with
    | .term =>
      hasTerm := true
      succs := succs.set! i []
      if i + 1 < n then isLeader := isLeader.set! (i + 1) true
    | .badBranch =>
      succs := succs.set! i []
      if i + 1 < n then isLeader := isLeader.set! (i + 1) true
    | .fall =>
      succs := succs.set! i fall
    | .uncondBranch tgtPC =>
      if i + 1 < n then isLeader := isLeader.set! (i + 1) true
      match findPcIdx pcs tgtPC with
      | some j =>
        succs := succs.set! i [j]
        isLeader := isLeader.set! j true
        if j ≤ i then backEdges := backEdges + 1
      | none =>
        succs := succs.set! i []
    | .condBranch tgtPC =>
      if i + 1 < n then isLeader := isLeader.set! (i + 1) true
      match findPcIdx pcs tgtPC with
      | some j =>
        let sc := if fall.contains j then fall else fall ++ [j]
        succs := succs.set! i sc
        isLeader := isLeader.set! j true
        if j ≤ i then backEdges := backEdges + 1
      | none =>
        succs := succs.set! i fall

  let mut bblocks := 0
  for flg in isLeader do
    if flg then bblocks := bblocks + 1

  -- Run chaotic worklist fixpoint over the binary CFG using proved `absJoin`, `execJoin` & `splitBarJoin`!
  let mut inStates : Array AbsState := Array.replicate n {}
  inStates := inStates.set! 0 { reachable := true }
  let mut execStates : Array ExecAbs := Array.replicate n {}
  execStates := execStates.set! 0 { reachable := true, uniform := true, savedUnif := [] }
  let mut sbStates : Array SplitBarAbs := Array.replicate n .unreachable
  sbStates := sbStates.set! 0 .idle

  let mut iters := 0
  let mut changed := true
  while changed && iters < maxIters do
    changed := false
    iters := iters + 1
    for i in [:n] do
      let cur := inStates[i]!
      let curEx := execStates[i]!
      let curSb := sbStates[i]!
      if cur.reachable then
        let outSt := transferBinInst insts[i]! cur
        let outEx := execStep insts[i]!.execEff curEx
        let outSb := splitBarStep insts[i]!.effect curSb
        for nxt in succs[i]! do
          if nxt < n then
            let prev := inStates[nxt]!
            let joined := absJoin prev outSt
            if joined != prev then
              inStates := inStates.set! nxt joined
              changed := true
            let prevEx := execStates[nxt]!
            let joinedEx := execJoin prevEx outEx
            if joinedEx != prevEx then
              execStates := execStates.set! nxt joinedEx
              changed := true
            let prevSb := sbStates[nxt]!
            let joinedSb := splitBarJoin prevSb outSb
            if joinedSb != prevSb then
              sbStates := sbStates.set! nxt joinedSb
              changed := true

  -- Audit EVERY reachable raw binary instruction against its stabilized fixpoint state!
  let mut kmHaz : List (Nat × Nat) := []
  let mut ldHaz : List (Nat × Nat) := []
  let mut dsHaz : List (Nat × Nat) := []
  let mut wawHaz : List (Nat × Nat) := []
  let mut barDs : List Nat := []
  let mut barDiv : List Nat := []
  let mut sbErrs : List Nat := []
  let mut cfiE : List (Nat × Nat) := []
  let mut vopdE : List Nat := []
  let mut barProved : Nat := 0
  let mut sbProved : Nat := 0
  let mut brProved : Nat := 0
  let mut vopdProved : Nat := 0

  for i in [:n] do
    let st := inStates[i]!
    let exSt := execStates[i]!
    let sbSt := sbStates[i]!
    if st.reachable then
      let ins := insts[i]!
      if ins.isVopd then
        if ins.vopdOk then vopdProved := vopdProved + 1
        else vopdE := ins.pc :: vopdE
      -- Binary Control-Flow Integrity (CFI): every reachable branch must target a valid decoded
      -- instruction boundary inside `.text`, and no reachable instruction may fall off the end!
      match ins.flow with
      | .uncondBranch tgtPC =>
        match findPcIdx pcs tgtPC with
        | some _ => brProved := brProved + 1
        | none   => cfiE := (ins.pc, tgtPC) :: cfiE
      | .condBranch tgtPC =>
        match findPcIdx pcs tgtPC with
        | some _ =>
          if i + 1 < n then brProved := brProved + 1
          else cfiE := (ins.pc, 0xFFFFFFFF) :: cfiE
        | none => cfiE := (ins.pc, tgtPC) :: cfiE
      | .badBranch =>
        cfiE := (ins.pc, 0xFFFFFFFE) :: cfiE
      | .fall =>
        if !(i + 1 < n) then cfiE := (ins.pc, 0xFFFFFFFF) :: cfiE
      | .term => pure ()
      let pendKm := st.allKm
      let pendLd := st.allLd
      let pendDs := st.allDs
      for s in ins.srcSgprs do
        if pendKm.contains s then kmHaz := (ins.pc, s) :: kmHaz
      for v in ins.srcVgprs do
        if pendLd.contains v then ldHaz := (ins.pc, v) :: ldHaz
        if pendDs.contains v then dsHaz := (ins.pc, v) :: dsHaz
      match ins.effect with
      | .vLoad dsts true =>
        for v in dsts do
          if pendLd.contains v then wawHaz := (ins.pc, v) :: wawHaz
      | .barrierSignal =>
        if st.dsStore then barDs := ins.pc :: barDs
        if !exSt.uniform then barDiv := ins.pc :: barDiv
        else barProved := barProved + 1
        if sbSt != .idle then sbErrs := ins.pc :: sbErrs
      | .barrierWait =>
        if !exSt.uniform then barDiv := ins.pc :: barDiv
        else barProved := barProved + 1
        if sbSt != .signaled then sbErrs := ins.pc :: sbErrs
        else sbProved := sbProved + 1
      | .barrierGfx11 =>
        if !exSt.uniform then barDiv := ins.pc :: barDiv
        else barProved := barProved + 1
      | .dsStore =>
        if sbSt == .signaled || sbSt == .conflict then sbErrs := ins.pc :: sbErrs
      | _ => pure ()
      if ins.flow == .term && !splitBarExitSafe sbSt then
        sbErrs := ins.pc :: sbErrs

  let ok := hasTerm && kmHaz.isEmpty && ldHaz.isEmpty && dsHaz.isEmpty &&
            wawHaz.isEmpty && barDs.isEmpty && barDiv.isEmpty && sbErrs.isEmpty && cfiE.isEmpty && vopdE.isEmpty
  return {
    kernelName      := kb.name
    arch            := kb.arch
    byteLen         := kb.bytes.size
    instCount       := n
    basicBlocks     := bblocks
    backEdges       := backEdges
    fixpointIters   := iters
    hasTerminator   := hasTerm
    kmHazards       := kmHaz.reverse
    loadHazards     := ldHaz.reverse
    dsHazards       := dsHaz.reverse
    wawHazards      := wawHaz.reverse
    barrierDsErrs   := barDs.reverse
    barrierDivErrs  := barDiv.reverse
    splitBarErrs    := sbErrs.reverse
    cfiErrs         := cfiE.reverse
    vopdErrs        := vopdE.reverse
    barriersProofd  := barProved
    splitBarsProofd := sbProved
    branchesProofd  := brProved
    vopdProofd      := vopdProved
    ok              := ok
  }

end Clotho.BinaryCFG
