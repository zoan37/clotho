import Clotho

open Clotho.ISA
open Clotho.Parser
open Clotho.MemModel
open Clotho.Search
open Clotho.LitmusParser
open Clotho.WaveSem
open Clotho.CFG
open Clotho.MemSafety
open Clotho.ElfDecode
open Clotho.BinaryCFG
open Clotho.Litmus
open Clotho.Proofs

#print axioms Clotho.Search.searchLitmus_forbidden_sound
#print axioms Clotho.Search.searchLitmus_faulty_sound
#print axioms Clotho.FloatBound.wmma_16x16x16_error_bound
#print axioms Clotho.FloatBound.quantized_wmma_16x16x16_error_bound
#print axioms Clotho.FloatBound.fused_adam_ema_error_bound
#print axioms Clotho.FlashAttnBound.flash_attn_16x16_error_bound
#print axioms Clotho.NormBound.rope_exact_norm_identity
#print axioms Clotho.NormBound.rope_coord_error_bound
#print axioms Clotho.NormBound.rmsnorm_scale_error_bound
#print axioms Clotho.CFG.fifoJoin_drain_sound_left
#print axioms Clotho.CFG.fifoJoin_drain_sound_right
#print axioms Clotho.CFG.absJoin_preserves_execDiv_left
#print axioms Clotho.MemSafety.lds_bank_conflict_free_of_odd_stride
#print axioms Clotho.MemSafety.lds_bank_conflict_of_even_stride
#print axioms Clotho.MemSafety.lds_xor_swizzle_conflict_free
#print axioms Clotho.MemSafety.global_linear_bounds_safe
#print axioms Clotho.MemSafety.global_2d_tile_bounds_safe
#print axioms Clotho.ElfDecode.gfx12Scope_roundtrip
#print axioms Clotho.ElfDecode.gfx12WaitLoadcntDscnt_roundtrip
#print axioms Clotho.ElfDecode.gfx11Waitcnt_roundtrip
#print axioms Clotho.BinaryCFG.sext16_branch_target_forward
#print axioms Clotho.BinaryCFG.sext16_branch_target_backedge
#print axioms Clotho.BinaryCFG.decodeBinOp9_sgpr_roundtrip
#print axioms Clotho.BinaryCFG.decodeBinOp9_vgpr_roundtrip
#print axioms Clotho.BinaryCFG.binFifoJoin_drain_sound_left
#print axioms Clotho.BinaryCFG.binFifoJoin_drain_sound_right
#print axioms Clotho.BinaryCFG.execJoin_uniform_left
#print axioms Clotho.BinaryCFG.execJoin_uniform_right
#print axioms Clotho.BinaryCFG.execJoin_savedUnif_left
#print axioms Clotho.BinaryCFG.execJoin_savedUnif_right
#print axioms Clotho.BinaryCFG.execStep_saveAndNarrow_restore_uniform
#print axioms Clotho.BinaryCFG.execStep_nested_inner_still_diverged
#print axioms Clotho.BinaryCFG.execStep_nested_outer_restores_uniform
#print axioms Clotho.BinaryCFG.execStep_kill_blocks_restore
#print axioms Clotho.BinaryCFG.splitBarJoin_comm
#print axioms Clotho.BinaryCFG.splitBarJoin_idem
#print axioms Clotho.BinaryCFG.splitBarJoin_mismatch_conflict
#print axioms Clotho.BinaryCFG.splitBarExitSafe_iff_idle
#print axioms Clotho.BinaryCFG.splitBarStep_signal_wait_roundtrip
#print axioms Clotho.BinaryCFG.splitBarStep_double_signal_conflict
#print axioms Clotho.BinaryCFG.splitBarStep_orphan_wait_conflict
#print axioms Clotho.BinaryCFG.splitBarStep_dsStore_in_window_conflict
#print axioms Clotho.BinaryCFG.branchTargetPC_aligned4
#print axioms Clotho.BinaryCFG.branchTargetPC_self_loop
#print axioms Clotho.BinaryCFG.cfiStepSafe_term_last
#print axioms Clotho.BinaryCFG.cfiStepSafe_fall_last_unsafe
#print axioms Clotho.BinaryCFG.cfiStepSafe_badBranch_unsafe
#print axioms Clotho.BinaryCFG.cfiStepSafe_unresolved_branch_unsafe
#print axioms Clotho.BinaryCFG.vopdDecodeVdstY_opposite_parity
#print axioms Clotho.BinaryCFG.vopdDecodeVdstY_disjoint
#print axioms Clotho.BinaryCFG.vopdScalarBusValid_dual_lit_unsafe
#print axioms Clotho.BinaryCFG.vopdScalarBusValid_lit_sgpr_safe
#print axioms Clotho.BinaryCFG.vopdBankConflict_same_bank_unsafe
#print axioms Clotho.BinaryCFG.vopdSrc1BankConflict_same_bank_unsafe
#print axioms Clotho.Proofs.disjoint_linear_stores

def runLitmusFiles (paths : List String) : IO UInt32 := do
  let mut passed := 0
  let mut failed := 0
  for path in paths do
    let text ← IO.FS.readFile path
    match parseLitmus text with
    | .error e =>
      IO.println s!"  [PARSE ERR] {path}: {e}"
      failed := failed + 1
    | .ok parsed =>
      let (ok, detail) := judgeLitmus parsed
      if ok then
        IO.println s!"  PASS  {path}  | {parsed.name} -> {detail}"
        passed := passed + 1
      else
        IO.println s!"  FAIL  {path}  | {parsed.name} -> {detail}"
        failed := failed + 1
  IO.println s!"\nLitmus Corpus Summary: {passed}/{passed + failed} PASS (failed={failed})"
  return if failed == 0 then 0 else 1

def main (args : List String) : IO UInt32 := do
  -- Mode 1: `clotho-chk --litmus <file1.litmus> ...`
  -- Mode 2: `clotho-chk --elf <file.hsaco|file.elf> ...` (Zero-Assembler-Trust RDNA 4 Binary Machine-Code Audit!)
  match args with
  | "--litmus" :: litmusFiles =>
    IO.println "========================================================================="
    IO.println "  Clotho v4.0 — Certified Plain-Text .litmus Corpus Checker (Lean 4)"
    IO.println "========================================================================="
    return (← runLitmusFiles litmusFiles)
  | "--elf" :: elfFiles =>
    IO.println "========================================================================="
    IO.println "  Clotho v5.4 — Dual-Arch RDNA 3.5/4 Binary CFG+EXEC+SplitBar+CFI+VOPD"
    IO.println "========================================================================="
    let mut fails := 0
    let mut total := 0
    let mut totalBarUnif := 0
    let mut totalSplitBars := 0
    let mut totalBrCfi := 0
    let mut totalVopd := 0
    for path in elfFiles do
      let bytes ← IO.FS.readBinFile path
      match extractElfKernels bytes with
      | .error e =>
        IO.println s!"  [ELF ERR] {path}: {e}"
        fails := fails + 1
      | .ok ks =>
        let archStr := match ks.head? with | some k => k.arch.display | none => "unknown"
        IO.println s!"\n>>> Binary ELF64: {path} [{archStr}] ({ks.length} compiled kernels):"
        for kb in ks do
          total := total + 1
          let rep := auditAmdgpuBinary kb
          let cfg := verifyBinaryCFG kb
          let okAll := rep.ok && cfg.ok
          let tag := if okAll then "BIN-CFG-SAFE ✓" else "BIN-CFG-FAULT ✗"
          if !okAll then fails := fails + 1
          totalBarUnif := totalBarUnif + cfg.barriersProofd
          totalSplitBars := totalSplitBars + cfg.splitBarsProofd
          totalBrCfi := totalBrCfi + cfg.branchesProofd
          totalVopd := totalVopd + cfg.vopdProofd
          IO.println s!"  [{tag}] {rep.kernelName}: {rep.byteLen}B, {cfg.instCount} ops, BBs={cfg.basicBlocks}, loops={cfg.backEdges}, iters={cfg.fixpointIters} | sLd={rep.sLoads} vLd={rep.vmemLoads} vSt={rep.vmemStores} ds={rep.dsOps} wait={rep.waitOps} bar={rep.barriers} (unif={cfg.barriersProofd}, splitPairs={cfg.splitBarsProofd}, brCfi={cfg.branchesProofd}, vopd={cfg.vopdProofd})"
          if !cfg.ok then
            IO.println s!"            term={cfg.hasTerminator} kmHaz={cfg.kmHazards.take 5} ldHaz={cfg.loadHazards.take 5} dsHaz={cfg.dsHazards.take 5} wawHaz={cfg.wawHazards.take 5} barDs={cfg.barrierDsErrs.take 5} barDiv={cfg.barrierDivErrs.take 5} splitBar={cfg.splitBarErrs.take 5} cfi={cfg.cfiErrs.take 5} vopdErr={cfg.vopdErrs.take 5}"
    IO.println s!"\nDual-Arch Binary CFG+EXEC+SplitBar+CFI+VOPD Summary: {total - fails}/{total} BIN-CFG-SAFE ✓ ({totalBarUnif} barriers deadlock-free, {totalSplitBars} RDNA4 split-bar pairs balanced, {totalBrCfi} branches CFI-verified, {totalVopd} VOPD bundles legal, fails={fails})"
    return if fails == 0 then 0 else 1
  | _ => pure ()

  IO.println "========================================================================="
  IO.println "  Clotho v4.0 — Dual-Arch CFG + Binary ELF64 Formal GPU Verifier (Lean 4)"
  IO.println "  Targets: AMD RDNA 3.5 (gfx1151 Strix Halo) & RDNA 4 (gfx1201 R9700)"
  IO.println "========================================================================="
  IO.println ""
  IO.println "[1] Exhaustive Certified Litmus Search (Clotho.Search — all (rf,co) searched):"
  for spec in allSearchSpecs do
    match searchLitmus spec with
    | .forbidden n =>
      IO.println s!"  [FORBIDDEN ✓] {spec.name} (searched {n} execs, 0 admitted)"
    | .allowedSafe _ n =>
      IO.println s!"  [ALLOWED+SAFE] {spec.name} (searched {n} execs, witness certified)"
    | .allowedFaulty _ r wh n =>
      IO.println s!"  [FAULT CAUGHT ✗] {spec.name} (searched {n} execs, dataRace={r}, waitCntHaz={wh})"

  IO.println ""
  IO.println "[2] Built-in ROCm hipcc -O2 Kernels (Strix Halo gfx1151 + R9700 gfx1201):"
  let kernels : List (String × String) := [
    ("drc_min_spacing       [R9700 gfx1201]", drcMinSpacingAsm),
    ("lds_reduce_sum        [R9700 gfx1201]", ldsReduceSumGfx1201Asm),
    ("lds_reduce_sum        [Strix gfx1151]", ldsReduceSumGfx1151Asm),
    ("antenna_3d::k_uf_init [R9700 gfx1201]", antennaUfInitAsm),
    ("antenna_3d::compress  [R9700 gfx1201]", antennaUfCompressAsm),
    ("fused_adam_step FP32  [Strix gfx1151]", fusedAdamGfx1151Asm),
    ("fused_adam_step FP32  [R9700 gfx1201]", fusedAdamGfx1201Asm),
    ("wmma_gemm_16x16 F16   [Strix gfx1151]", wmmaGfx1151Asm),
    ("wmma_gemm_16x16 F16   [R9700 gfx1201]", wmmaGfx1201Asm),
    ("BROKEN: Adam FIFO off-by-1 [R9700 gfx1201]", brokenAdamGfx1201FifoAsm),
    ("BROKEN: Adam FIFO off-by-1 [Strix gfx1151]", brokenAdamGfx1151FifoAsm),
    ("BROKEN: WMMA d16_hi WAW    [R9700 gfx1201]", brokenWmmaGfx1201WawAsm),
    ("BROKEN: LDS no lgkmcnt(0)  [Strix gfx1151]", brokenLdsGfx1151NoWaitAsm),
    ("BROKEN: LDS no wait_dscnt  [R9700 gfx1201]", brokenLdsGfx1201NoWaitAsm),
    ("BROKEN: Divergent barrier  [Strix gfx1151]", brokenLdsGfx1151DivBarAsm)
  ]
  for (label, asm) in kernels do
    match parseKernel asm with
    | .error e => IO.println s!"  [PARSE ERR] {label}: {e}"
    | .ok k =>
      let r := verifyKernelSafety k
      let tag := if r.ok then "SAFE ✓" else "FAULT  ✗"
      IO.println s!"  [{tag}] {label} ({k.insts.size} insts, arch={r.arch.display}, bar={r.barriersChecked}, wmma={r.wmmaOpsChecked}, vopd={r.dualOpsChecked})"

  let mut extFails := 0
  for path in args do
    IO.println ""
    IO.println s!"[3] External AMDGPU Assembly File CFG Fixpoint Check: {path}"
    let content ← IO.FS.readFile path
    match parseKernel content with
    | .error e =>
      IO.println s!"  [PARSE ERR] {e}"
      extFails := extFails + 1
    | .ok k =>
      let r := verifyKernelSafety k
      let c := verifyKernelCFG k
      let tag := if c.ok then "CFG-SAFE ✓" else "CFG-FAULT ✗"
      IO.println s!"  [{tag}] {k.name}: {k.insts.size} insts, arch={c.arch.display}, iters={c.fixpointIters}, loops={c.backEdgesFound}, bar={r.barriersChecked}, wmma={r.wmmaOpsChecked}, vopd={r.dualOpsChecked}"
      if !c.ok then
        IO.println s!"            kmHaz={c.kmHazards} loadHaz={c.loadHazards} dsHaz={c.dsHazards} wawHaz={c.wawHazards} wmmaErr={c.wmmaWidthErrs} barDs={c.barrierDscntErrs} barDiv={c.barrierDivErrs}"
        extFails := extFails + 1
  return if extFails == 0 then 0 else 1
