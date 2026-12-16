# Clotho Modeling Surface & Trusted Computing Base (`SURFACE.md`)

This document states exactly what Clotho models, what is inside the trusted computing base (TCB), and every intentional abstraction or departure relative to the AMD RDNA 3.5 (`gfx1151`, Strix Halo) and AMD RDNA 4 (`gfx1201`, Radeon AI PRO R9700) ISA manuals.

## 1. Trusted Computing Base (TCB)

To trust a theorem proved in Clotho, a reader trusts:
1. **Lean 4's kernel** (`leanprover/lean4:v4.20.0`) — and for theorems proved via `native_decide`, Lean 4's compiler (`Lean.ofReduceBool`). Note that Clotho's core meta-theorems (`checkSafeExecs_iff`, `searchLitmus_forbidden_sound`, `searchLitmus_faulty_sound`, `searchLitmus_safe_sound`, `wmma_16x16x16_error_bound`, `fused_adam_ema_error_bound`, `absJoin_preserves_execDiv_left`, `disjoint_linear_stores`) depend **only on `[propext, Quot.sound]`** (zero `sorry`, zero `Lean.ofReduceBool`).
2. **Clotho's ISA & Parser** ([Clotho/ISA.lean](Clotho/ISA.lean), [Clotho/Parser.lean](Clotho/Parser.lean)) mapping ROCm `hipcc -S -O2` assembly text to `Clotho.ISA.Kernel`.
3. **Clotho's Memory Model & Abstract Semantics** ([Clotho/MemModel.lean](Clotho/MemModel.lean), [Clotho/WaveSem.lean](Clotho/WaveSem.lean), [Clotho/CFG.lean](Clotho/CFG.lean)).

**Explicitly NOT trusted:**
- **`Clotho-GPU`** ([gpu_search/clotho_gpu_search.hip](gpu_search/clotho_gpu_search.hip)) — GPU search runs at `194M execs/s` as an *untrusted oracle*; any witness it discovers can be emitted via `--emit-lean` and independently certified by Lean 4's kernel!
- **Hardware stress runners** ([hardware/](hardware/)) — used purely to empirically validate Clotho's model against physical `gfx1151` and `gfx1201` silicon.

## 2. Architecture-Specific Modeling (`gfx1151` vs `gfx1201`)

| Hardware Feature | RDNA 3.5 (`gfx1151` Strix Halo) | RDNA 4 (`gfx1201` R9700) | Clotho Treatment |
|---|---|---|---|
| Wavefront width | Wave32 (`exec_lo`, `vcc_lo`) | Wave32 (`exec_lo`, `vcc_lo`) | Exact 32-lane mask semantics |
| Wait counters | Unified `s_waitcnt vmcnt(k) lgkmcnt(k)` + `s_waitcnt_vscnt` | Split `s_wait_loadcnt`, `s_wait_storecnt`, `s_wait_dscnt`, `s_wait_kmcnt`, `s_wait_loadcnt_dscnt` | **Exact FIFO queues** (`drainFifo q k`) + **right-aligned slot-by-slot CFG join** (`fifoJoin`) |
| Workgroup barriers | Unified `s_barrier` + `buffer_gl0_inv` | Split `s_barrier_signal -1` + `s_barrier_wait -1` + `global_inv scope:SCOPE_SE` | Checked for both LDS drainage & convergent `exec_lo` |
| Memory scopes | `glc`/`slc`/`dlc` + HSA scopes | Explicit `scope:SCOPE_CU/SE/DEV/SYS` + `th:TH_*` | Mutually-inclusive scoped `sw` (`mutuallyInScope`) |
| Dual-issue VALU | VOPD `opX :: opY` | VOPD `opX :: opY` | Simultaneous source reads before either destination writes |
| WMMA 16×16×16 | `v_wmma_f32_16x16x16_f16` (8 VGPRs/operand) | `v_wmma_f32_16x16x16_f16` (4 VGPRs/operand + `s_wait_loadcnt 0x4` WAW guards) | Arch-specific VGPR width check + `gfx1201` `d16_hi_b16` WAW check |

## 3. Intentional Abstractions & Known Limits

- **D-FIFO-CAP (Soundness note):** `fifoJoin` caps FIFO tracking depth at 64 entries (matching AMD's 6-bit hardware wait-counter width `0..63`).
- **D-PURE-ALU (Scope note):** Exotic pure-register ALU mnemonics without memory, branch, wait, barrier, or WMMA effects parse into `vAlu`/`sAlu` while still preserving 100% of source & destination register dependencies (including implicit accumulator reads on `*fmac*` and `*mixhi*`).
- **D-FLOAT-SCALED (Numerical proofs):** `Clotho/FloatBound.lean` and `Clotho/FlashAttnBound.lean` prove exact scaled-integer IEEE-754 rounding bounds assuming finite, non-subnormal inputs within stated magnitude bounds `M` (ruling out overflow/NaN).
- **D-FAIR-BARRIER (Liveness):** Barrier safety checks convergence of `exec_lo` and LDS drainage; forward progress assumes all workgroups of a barrier-synchronizing launch fit concurrently (matching `.amdhsa_forward_progress 1`).
