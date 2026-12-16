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

  Includes zero-`sorry` Lean 4 binary CFG soundness proofs (`[propext, Quot.sound]`):
    - `sext16_branch_target_forward`
    - `sext16_branch_target_backedge`
    - `decodeBinOp9_sgpr_roundtrip`
    - `decodeBinOp9_vgpr_roundtrip`
    - `binFifoJoin_drain_sound_left`
    - `binFifoJoin_drain_sound_right`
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

/-! ### 2. Structured Decoded Binary Instruction & Exact CFG Builder -/

inductive BinFlow where
  | fall
  | uncondBranch (targetPC : Nat)
  | condBranch (targetPC : Nat)
  | term
  deriving Repr, BEq, Inhabited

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

structure BinInst where
  pc       : Nat
  byteLen  : Nat
  flow     : BinFlow := .fall
  effect   : BinEffect := .none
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
      if op < 0x18 || (op >= 0x20 && op <= 0x25) then
        let width :=
          if op == 0x15 then 2
          else if op == 0x16 then 3
          else if op == 0x17 then 4
          else 1
        eff := .vLoad (regRange vdst width) false
      else if op < 0x20 || (op >= 0x26 && op < 0x2A) then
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
      let eff :=
        if op <= 4 && sdata < 106 then
          let width := match op with | 0 => 1 | 1 => 2 | 2 => 4 | 3 => 8 | _ => 16
          .sLoad (regRange sdata width)
        else .none
      out := out.push { pc, byteLen := 8, flow := .fall, effect := eff, srcSgprs := srcS }
      pc := pc + 8

    -- 3. 64-bit LDS / DS (`0xD8` on BOTH gfx1151 & gfx1201)
    else if top8 == 0xD8 && pc + 8 <= b.size then
      let w1 := u32le b (pc + 4)
      let op := ((w0 >>> 18) &&& 0xFF).toNat
      let vdst := ((w1 >>> 24) &&& 0xFF).toNat
      let vdata0 := ((w1 >>> 8) &&& 0xFF).toNat
      let vaddr := (w1 &&& 0xFF).toNat
      let isStore :=
        op == 0x0D || op == 0x0E || op == 0x0F || op == 0x1E || op == 0x1F ||
        op == 0x3E || op == 0x3F || op == 0x70 || op == 0x71
      let isLoad :=
        op == 0x36 || op == 0x37 || op == 0x38 || op == 0x39 || op == 0x3A || op == 0x3B ||
        op == 0x3C || op == 0x3D || op == 0x76 || op == 0x77 || op == 0x7E || op == 0x7F ||
        op == 0xFE || op == 0xFF
      let isPerm := op == 0x35 || op == 0xB5 || op == 0xB6 || op == 0xB7
      let (eff, srcV) :=
        if isStore then
          (.dsStore, [vaddr, vdata0])
        else if isLoad then
          let width :=
            if op == 0x76 || op == 0x77 || op == 0x37 || op == 0x38 then 2
            else if op == 0xFE || op == 0xFF then 4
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
      -- Only add vsrc1 when op is binary (not v_dual_mov_b32 = op 8)
      let vs3 := if opx == 8 then vs2 else vsrcx1 :: vs2
      let vs4 := if opy == 8 then vs3 else vsrcy1 :: vs3
      let blen := if hasLit && pc + 12 <= b.size then 12 else 8
      out := out.push { pc, byteLen := blen, flow := .fall, srcSgprs := ss2, srcVgprs := vs4 }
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
      -- Detect VOP3 `v_cmpx_*_e64` (`top8 == 0xD4` and bit 7..0 of w0 = `0x7E` or `op ∈ 0x80..0xFF`)
      let vop3Op := ((w0 >>> 16) &&& 0x3FF).toNat
      let eff :=
        if top6 == 0x35 && vop3Op >= 0x80 && vop3Op <= 0xFF then .divExec
        else .none
      let blen := if hasLit && pc + 12 <= b.size then 12 else 8
      out := out.push { pc, byteLen := blen, flow := .fall, effect := eff, srcSgprs := ss3, srcVgprs := vs3 }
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
        let fl := match branchTargetPC pc imm with | some t => .uncondBranch t | none => .term
        out := out.push { pc, byteLen := 4, flow := fl }
        pc := pc + 4
      else if op >= 0xA1 && op <= 0xA6 then
        -- `s_cbranch_scc0/scc1/vccz/vccnz/execz/execnz`
        let fl := match branchTargetPC pc imm with | some t => .condBranch t | none => .fall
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

    -- 7. SOP1 (`top9 == 0x17D`) — `s_barrier_signal`, `s_setpc_b64`, `s_and_saveexec_b32`, `s_mov_b32`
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
      else if sop1Op == 0x00 && ssrc0 == 0x7E && sdst < 106 then
        -- `s_mov_b32 sN, exec_lo`
        out := out.push { pc, byteLen := blen, flow := .fall, effect := .saveExec sdst }
      else if sop1Op == 0x20 && sdst < 106 then
        -- `s_and_saveexec_b32 sN, src` (saves exec into sN and narrows exec!)
        out := out.push { pc, byteLen := blen, flow := .fall, effect := .saveExec sdst, srcSgprs := srcS }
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
      let eff :=
        if sop2Op == 0x18 && sdst == 0x7E then
          -- `s_or_b32 exec_lo, ...`
          if s0 == 0x7E && s1 < 106 then .restoreExec s1
          else if s1 == 0x7E && s0 < 106 then .restoreExec s0
          else .none
        else .none
      out := out.push { pc, byteLen := blen, flow := .fall, effect := eff, srcSgprs := srcS }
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
      let eff := if top8 == 0x7D then .divExec else .none
      out := out.push { pc, byteLen := blen, flow := .fall, effect := eff,
                        srcSgprs := srcS, srcVgprs := v1 :: srcV0 }
      pc := pc + blen

    -- 12. VOP2 (`top2 == 0`)
    else if top2 == 0 then
      let op := ((w0 >>> 25) &&& 0x3F).toNat
      let s0 := (w0 &&& 0x1FF).toNat
      let v1 := ((w0 >>> 9) &&& 0xFF).toNat
      let hasLit := s0 == 255 || op == 0x2C || op == 0x2D || op == 0x37 || op == 0x38
      let blen := if hasLit && pc + 8 <= b.size then 8 else 4
      let (srcS, srcV0) := pushOp9 s0 [] []
      out := out.push { pc, byteLen := blen, flow := .fall,
                        srcSgprs := srcS, srcVgprs := v1 :: srcV0 }
      pc := pc + blen

    -- 13. Fallback 32-bit SOPK / misc (+ inline literal if applicable)
    else
      let blen := if hasInlineLiteral32 w0 && pc + 8 <= b.size then 8 else 4
      out := out.push { pc, byteLen := blen, flow := .fall }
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
  barrierDsErrs  : List Nat := []          -- bytePC
  ok             : Bool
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

  -- Run chaotic worklist fixpoint over the binary CFG using proved `absJoin`!
  let mut inStates : Array AbsState := Array.replicate n {}
  inStates := inStates.set! 0 { reachable := true }

  let mut iters := 0
  let mut changed := true
  while changed && iters < maxIters do
    changed := false
    iters := iters + 1
    for i in [:n] do
      let cur := inStates[i]!
      if cur.reachable then
        let outSt := transferBinInst insts[i]! cur
        for nxt in succs[i]! do
          if nxt < n then
            let prev := inStates[nxt]!
            let joined := absJoin prev outSt
            if joined != prev then
              inStates := inStates.set! nxt joined
              changed := true

  -- Audit EVERY reachable raw binary instruction against its stabilized fixpoint state!
  let mut kmHaz : List (Nat × Nat) := []
  let mut ldHaz : List (Nat × Nat) := []
  let mut dsHaz : List (Nat × Nat) := []
  let mut wawHaz : List (Nat × Nat) := []
  let mut barDs : List Nat := []

  for i in [:n] do
    let st := inStates[i]!
    if st.reachable then
      let ins := insts[i]!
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
      | _ => pure ()

  let ok := hasTerm && kmHaz.isEmpty && ldHaz.isEmpty && dsHaz.isEmpty &&
            wawHaz.isEmpty && barDs.isEmpty
  return {
    kernelName    := kb.name
    arch          := kb.arch
    byteLen       := kb.bytes.size
    instCount     := n
    basicBlocks   := bblocks
    backEdges     := backEdges
    fixpointIters := iters
    hasTerminator := hasTerm
    kmHazards     := kmHaz.reverse
    loadHazards   := ldHaz.reverse
    dsHazards     := dsHaz.reverse
    wawHazards    := wawHaz.reverse
    barrierDsErrs := barDs.reverse
    ok            := ok
  }

end Clotho.BinaryCFG
