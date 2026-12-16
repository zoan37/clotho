# Clotho

**Formal ISA, CFG-Fixpoint Abstract Interpreter, Scoped Memory Model, GPU-Accelerated Axiomatic Search, and IEEE-754 Error-Bound Verifier for AMD RDNA 3.5 (`gfx1151`, Strix Halo) & RDNA 4 (`gfx1201`, Radeon AI PRO R9700) in Lean 4**

[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

> Inspired by [Lachesis](https://github.com/builtin-pb/Lachesis) (NVIDIA PTX in Lean 4). In Greek mythology, **Clotho** (*the Spinner*) spins the thread of life, while Lachesis measures it — Clotho formalizes and verifies **AMD Wave32 GPU threads** on **Strix Halo (`gfx1151`)** and **Radeon AI PRO R9700 (`gfx1201`)** with **zero `sorry`**, **zero Mathlib dependency** (`lake build` in `<5 s`), and **real physical dual-GPU silicon validation**.

---

## Headline Results

- **`98 / 98 (100.0%)` Real Compiled AMD Kernels `CFG-SAFE ✓`** across **both Strix Halo (`gfx1151`) and R9700 (`gfx1201`)** (`0` parse errors, `0` CFG faults) — including:
  - **Multi-Tile Online FlashAttention-2 (`flash_attn2_online_64`, `N_kv=64`, real KV-tile loop + `2× WMMA` + `4× barriers`)**
  - **FlashAttention-1 (`flash_attn_tile_16x16`, `400`/`413` insts, `2× WMMA` + Softmax + `33`/`28` VOPD dual-issue ops)**
  - **RMSNorm (`160`/`186` insts, `6× barriers`, exact RDNA 4 `s_wait_loadcnt_dscnt 0x100` bitfield decoding!)**, **RoPE**, **SwiGLU**, **FusedAdam FP32**, **WMMA 16×16×16**
  - **Self-Hosting Bootstrap**: Clotho formally CFG-verifies **`Clotho-GPU`'s own `5,571`-instruction (`77`-loop, `82`-VOPD) axiomatic search kernel** on both GPUs!
  - **Full `IronGPU-EDA` Silicon Signoff Suite**: `irongpu_antenna_3d`, `irongpu_buffer` (`1,946` insts, `67` loops), `irongpu_cts`, `irongpu_sizer` (`2,288` insts), `irongpu_holdfix` (`2,121` insts, `145` VOPD ops), `irongpu_maskverify` (`2,019` insts).
- **`15 / 15` Standalone `.litmus` Corpus `PASS`** (`clotho-chk --litmus litmus/*.litmus`), backed by zero-`sorry` soundness proofs (`searchLitmus_forbidden_sound`, `searchLitmus_faulty_sound`, `searchLitmus_safe_sound`, axioms `[propext, Quot.sound]` only!).
- **End-to-End GPU-to-Lean Certificate Bridge (`Clotho-GPU` → `lean` kernel)**:
  - `Clotho-GPU` ([gpu_search/clotho_gpu_search.hip](gpu_search/clotho_gpu_search.hip)) searches **18,662,400** 16-event 7-workgroup axiomatic `(rf, co)` executions in **`96.1 ms`** on **R9700 (`194.2M execs/s`)** and **`227.4 ms`** on **Strix Halo (`82.1M execs/s`)**, emits a standalone Lean 4 witness file (`--emit-lean`), and **`lean` independently kernel-checks the witness with zero trust in the GPU!**
- **Constructive IEEE-754 Numerical Error Bounds (Zero `sorry`, `[propext, Quot.sound]`):**
  - `wmma_16x16x16_error_bound`, `fused_adam_ema_error_bound`, `flash_attn_16x16_error_bound`, `rope_exact_norm_identity`, `rope_coord_error_bound`, `rmsnorm_scale_error_bound`.

---

## Real-Silicon Dual-GPU Validation (Physical Strix Halo `gfx1151` + Physical R9700 `gfx1201`)

| Test / Kernel | GPU #0: **Strix Halo (`gfx1151`, RDNA 3.5)** | GPU #1: **R9700 (`gfx1201`, RDNA 4)** | Clotho Lean 4 Model / Bound |
|---|---|---|---|
| `MP_ScopeDev` & `MP_FenceDev` (16K tight pairs) | `0` weak | `0` weak | `FORBIDDEN ✓` |
| `MP_LDS_WaveBarrier` (16K WGs) | `0` weak (`s_barrier`) | `0` weak (`s_barrier_signal/wait`) | `FORBIDDEN ✓` |
| `SB_SeqCst`, `LB_NoThinAir`, `WRC_3WG`, `CoRR` | `0` weak / `0` inv | `0` weak / `0` inv | `FORBIDDEN ✓` |
| `RMW_Add_Dev` (16,384 threads) & `RMW_CAS_Spinlock` (128 WGs) | `16384/16384`, `128/128` | `16384/16384`, `128/128` | `ATOMICITY / HB ✓` |
| `FusedAdam_FP32` (4,096 elems) | `max_err = 5.627e-08` | `max_err = 5.627e-08` | `≤ 1.788e-07 ✓` |
| `WMMA_16x16x16_F16` (`v_wmma_f32_16x16x16_f16`) | `max_err = 2.086e-07` (8-VGPR) | `max_err = 1.788e-07` (4-VGPR) | `≤ 1.621e-05 ✓` |
| `FlashAttn_16x16x16` (`2× WMMA + Softmax`) | `max_err = 8.522e-05` | `max_err = 8.522e-05` | `≤ 5.045e-04 ✓` |
| `FlashAttn-2 Online` (`N_kv=64`, `4×2` WMMA loop) | `max_err = 3.078e-05` | `max_err = 3.079e-05` | `CFG-SAFE ✓` |
| `RMSNorm_F32` (`dim=128`, 6 barriers) | `max_err = 2.749e-07` | `max_err = 2.749e-07` | `CFG-SAFE ✓` |
| `RoPE_F32` (1,024 pairs) | `coord=8.92e-8`, `norm=3.04e-7` | `coord=8.92e-8`, `norm=3.04e-7` | `Norm identity proved ✓` |
| `Clotho-GPU` 18.66M-Exec 7-WG Search | `227.4 ms` (`82.1M/s`) | `96.1 ms` (`194.2M/s`) | **Lean 4 kernel certified ✓** |

---

## Repository Layout

- [Clotho/ISA.lean](Clotho/ISA.lean) & [Clotho/Parser.lean](Clotho/Parser.lean): Dual-arch RDNA 3.5 (`gfx1151`) & RDNA 4 (`gfx1201`) AST + verbatim `hipcc -S -O2` assembly parser (auto-detects architecture).
- [Clotho/CFG.lean](Clotho/CFG.lean): Worklist CFG fixpoint abstract interpreter with **right-aligned slot-by-slot hardware FIFO join** (`fifoJoin`), exact RDNA 4 `s_wait_loadcnt_dscnt` bitfield decoding (`bits[13:8]=loadcnt, bits[5:0]=dscnt`), and loop-carried back-edge hazard detection.
- [Clotho/MemModel.lean](Clotho/MemModel.lean), [Clotho/Search.lean](Clotho/Search.lean), [Clotho/LitmusParser.lean](Clotho/LitmusParser.lean): AMD HSA scoped axiomatic memory model (`Wave < CU < SE < Dev < Sys`), exhaustive `(rf, co)` search with soundness proofs, and standalone `.litmus` file frontend.
- [Clotho/FloatBound.lean](Clotho/FloatBound.lean), [Clotho/FlashAttnBound.lean](Clotho/FlashAttnBound.lean), [Clotho/NormBound.lean](Clotho/NormBound.lean): Constructive IEEE-754 FP32/FP16/WMMA/FlashAttention/RoPE/RMSNorm error-bound theorems.
- [Clotho/Proofs.lean](Clotho/Proofs.lean): Zero-`sorry` proofs over 9 verbatim dual-arch kernels + CFG fixpoint proofs + 7 adversarial negative proofs.
- [litmus/](litmus/): 15 standalone plain-text RDNA 3.5/4 concurrency & wait-counter `.litmus` tests.
- [gpu_search/clotho_gpu_search.hip](gpu_search/clotho_gpu_search.hip): 194M-exec/s GPU axiomatic search engine with Lean 4 witness emitter.
- [hardware/](hardware/): Real physical-GPU validation harnesses (`amd_dual_litmus.hip`, `amd_litmus_stress.hip`, `flash_attn_tile.hip`, `llm_kernels.hip`).
- [SURFACE.md](SURFACE.md): Explicit modeling surface, hardware departures, and Trusted Computing Base (TCB).

## Quick Start

```bash
# Requires elan / Lean 4 (v4.20.0) — builds in ~5 seconds with ZERO Mathlib overhead!
lake build

# Run built-in dual-arch kernel proofs, adversarial bug suite, and axiom audit:
lake exe clotho-chk

# Run the 15-test standalone .litmus concurrency corpus:
lake exe clotho-chk --litmus litmus/*.litmus

# CFG-verify any external ROCm `hipcc -S -O2 --cuda-device-only --offload-arch={gfx1151,gfx1201}` kernel:
lake exe clotho-chk /path/to/kernel.s

# Batch-verify all 98 dual-arch LLM + concurrency + IronGPU-EDA kernels (requires ROCm hipcc):
python3 scripts/verify_corpus.py
```

## License

Apache-2.0 — see [LICENSE](LICENSE).
