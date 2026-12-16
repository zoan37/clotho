# Clotho

**Formal ISA, CFG-Fixpoint Abstract Interpreter, Scoped Memory Model, GPU-Accelerated Axiomatic Search, and IEEE-754 Error-Bound Verifier for AMD RDNA 3.5 (`gfx1151`, Strix Halo) & RDNA 4 (`gfx1201`, Radeon AI PRO R9700) in Lean 4**

[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

> Inspired by [Lachesis](https://github.com/builtin-pb/Lachesis) (NVIDIA PTX in Lean 4). In Greek mythology, **Clotho** (*the Spinner*) spins the thread of life, while Lachesis measures it — Clotho formalizes and verifies **AMD Wave32 GPU threads** on **Strix Halo (`gfx1151`)** and **Radeon AI PRO R9700 (`gfx1201`)** with **zero `sorry`**, **zero Mathlib dependency** (`lake build` in `<5 s`), and **real physical dual-GPU silicon validation**.

---

## Headline Results (Clotho v5.4)

- **Zero-Assembler-Trust Dual-Arch RDNA 3.5 (`gfx1151`) & RDNA 4 (`gfx1201`) Binary CFG, Hardware FIFO, `EXEC`-Mask Uniformity, RDNA 4 Split-Barrier Protocol, CFI & `VOPD` Dual-Issue Legality Verifier ([Clotho/BinaryCFG.lean](Clotho/BinaryCFG.lean) & [Clotho/ElfDecode.lean](Clotho/ElfDecode.lean)):**
  - Goes beyond assembly-text verifiers (like Lachesis) and beyond linear ELF scanners: directly parses raw `hipcc --genco --offload-arch={gfx1151,gfx1201}` `.hsaco` / ELF64 GPU machine code (auto-detecting `gfx1151` `e_flags=0x4A` vs `gfx1201` `e_flags=0x4E`, slicing `.text` via `.symtab`), decodes exact 32/64/96-bit opcodes + hardware register operands (`sdata`, `vdst`, `vaddr`, `vdata`, `ssrc`, `vsrc`) + exact PC-relative branch targets (`pc + 4 + 4 * sext16(imm16)`), constructs the complete binary Basic-Block Control-Flow Graph, and runs our machine-checked `Clotho.CFG` chaotic worklist fixpoint over hardware FIFOs (`kmFifo`, `ldFifo`, `dsFifo`), LDS store drainage (`dsStore`), RDNA 4 `d16_hi` WAW hazards, **Wave32 `EXEC`-mask must-uniformity (`ExecAbs`)**, **RDNA 4 split-barrier protocol balance (`SplitBarAbs`)**, **Binary Control-Flow Integrity (CFI)**, **AND architecture-aware RDNA 3.5 / RDNA 4 `VOPD` dual-issue legality** (opposite `vdstX`/`vdstY` parity proving zero intra-bundle WAW, literal+SGPR bus collision rejection, 4-bank `src0` check on `gfx1151` / lifted on `gfx1201`, and 4-bank `vsrc1` check on both!) — **with ZERO trust in `llvm-mc` or any disassembler!**
  - Backed by **36 zero-`sorry` binary, bitfield, `EXEC`-mask, split-barrier, CFI & `VOPD` Lean 4 proofs** (`sext16_branch_target_*`, `branchTargetPC_aligned4`, `branchTargetPC_self_loop`, `cfiStepSafe_*`, `vopdDecodeVdstY_*`, `vopdScalarBusValid_lit_sgpr_unsafe`, `vopdBankConflict_same_bank_unsafe`, `vopdSrc1BankConflict_same_bank_unsafe`, `decodeBinOp9_*`, `binFifoJoin_drain_sound_*`, `execJoin_*`, `execStep_*`, `splitBarJoin_*`, `splitBarStep_*`, `splitBarExitSafe_iff_idle`, `gfx12Scope_roundtrip`, `gfx12WaitLoadcntDscnt_roundtrip`, `gfx11Waitcnt_roundtrip` — **10 theorems depend on ZERO axioms**!).
  - Verified **`105 / 105` (`100.0%`)** real compiled dual-arch `IronGPU-EDA` + `FlashAttention-2` + `WMMA` + `MaskVerify` `.hsaco` functions **`BIN-CFG-SAFE ✓`**, PLUS an automated **GitHub Actions CI binary regression suite** ([scripts/test_elf_adversarial.py](scripts/test_elf_adversarial.py)) verifying `30 / 30` committed dual-arch `.hsaco` kernels (`538` CFI branches, `100 / 100` `VOPD` bundles legal) + catching **7 / 7 live adversarial tampered-binary attacks** (`missing s_wait_loadcnt`, `gfx1151/gfx1201 divergent s_barrier`, `unwaited s_barrier_signal`, `orphan s_barrier_wait`, `OOB CFI branch target`, and `illegal VOPD literal+SGPR bus collision`, all `EXIT=1`) on every push!
- **Formal Memory-Safety & Zero LDS Bank-Conflict Proofs ([Clotho/MemSafety.lean](Clotho/MemSafety.lean), zero `sorry`, `[propext, Quot.sound]`):**
  - `lds_bank_conflict_free_of_odd_stride`: proves ANY odd LDS stride (`1`, padded `16+1=17`, `32+1=33`) is 100% conflict-free across all 32 Wave32 lanes!
  - `lds_bank_conflict_of_even_stride`: proves ANY even stride (`16`, `32`) guarantees a lane `0` vs lane `16` bank collision!
  - `lds_xor_swizzle_conflict_free` (`[propext]` only!): proves FlashAttention XOR-swizzled LDS addressing `(lane ^^^ row) % 32` is 100% bank-conflict-free!
  - `global_linear_bounds_safe` & `global_2d_tile_bounds_safe`: proves guarded linear and 2D-tile Wave32 accesses never read/write out of bounds!
- **`106 / 106 (100.0%)` Real Compiled AMD Kernels `CFG-SAFE ✓`** across **both Strix Halo (`gfx1151`) and R9700 (`gfx1201`)** (`0` parse errors, `0` CFG faults) — including:
  - **Multi-Tile Online FlashAttention-2 (`flash_attn2_online_64`, `N_kv=64`, real KV-tile loop + `2× WMMA` + `4× barriers`)**
  - **BF16 & Native RDNA 4 FP8 (E4M3) Matrix Cores (`v_wmma_f32_16x16x16_bf16` on both GPUs + `v_wmma_f32_16x16x16_fp8_fp8` on R9700 with `0.000e+00` FP32 acc error; formally rejected on `gfx1151`!)**
  - **FlashAttention-1 (`flash_attn_tile_16x16`, `400`/`413` insts, `2× WMMA` + Softmax + `33`/`28` VOPD dual-issue ops)**
  - **RMSNorm (`160`/`186` insts, `6× barriers`, exact RDNA 4 `s_wait_loadcnt_dscnt 0x100` bitfield decoding!)**, **RoPE**, **SwiGLU**, **FusedAdam FP32**, **WMMA 16×16×16**
  - **Self-Hosting Bootstrap**: Clotho formally CFG-verifies **`Clotho-GPU`'s own 18-event axiomatic search kernel** on both GPUs!
  - **Full `IronGPU-EDA` Silicon Signoff & `IronSE-03` Side-Channel Security Suite**: `irongpu_antenna_3d`, `irongpu_buffer` (`1,946` insts, `67` loops), `irongpu_cts`, `irongpu_sizer` (`2,288` insts), `irongpu_holdfix` (`2,121` insts, `145` VOPD ops), `irongpu_maskverify` (4 kernels including `IronSE-03` SHA-256 `Maj` + 2-Stage DOM Kogge-Stone `SecAdd`!).
- **Machine-Checked Hardware FIFO Lattice Soundness (`[propext, Quot.sound]` only, zero `sorry`):**
  - `Clotho.CFG.fifoJoin_drain_sound_left` & `Clotho.CFG.fifoJoin_drain_sound_right` prove that our right-aligned slot-by-slot `fifoJoin` **never drops any pending register** under **arbitrary partial hardware wait-counter drains** (`s_wait_loadcnt k`, `s_wait_kmcnt k`, `s_wait_dscnt k`, `s_waitcnt vmcnt(k)`)!
- **`15 / 15` Standalone `.litmus` Corpus `PASS`** (`clotho-chk --litmus litmus/*.litmus`), backed by zero-`sorry` soundness proofs (`searchLitmus_forbidden_sound`, `searchLitmus_faulty_sound`, `searchLitmus_safe_sound`, axioms `[propext, Quot.sound]` only!).
- **413.3M Execs/Sec Dual-GPU Parallel Search + Independent Lean 4 Kernel Certification:**
  - `Clotho-GPU` ([gpu_search/clotho_gpu_search.hip](gpu_search/clotho_gpu_search.hip)) searches **152,409,600 (152.4M)** 17-event 8-workgroup axiomatic `(rf, co)` executions in **`368.80 ms` wall time (`413.3M execs/s` combined!)** load-balanced simultaneously across **Strix Halo (`101.3M/s`) + R9700 (`315.5M/s`, `336.8M/s` on 18.66M)**, emits a standalone Lean 4 witness file, and **`lean` independently kernel-checks the witness with zero trust in either GPU!**
- **Constructive IEEE-754 FP32 / FP16 / BF16 / FP8 Numerical Error Bounds (Zero `sorry`, `[propext, Quot.sound]`):**
  - `wmma_16x16x16_error_bound`, `quantized_wmma_16x16x16_error_bound` (BF16 & FP8 E4M3!), `fused_adam_ema_error_bound`, `flash_attn_16x16_error_bound`, `rope_exact_norm_identity`, `rope_coord_error_bound`, `rmsnorm_scale_error_bound`.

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
| `WMMA_16x16x16_BF16` (`v_wmma_f32_16x16x16_bf16`) | `acc=3.28e-7`, `e2e=1.04e-2` | `acc=3.28e-7`, `e2e=1.04e-2` | `≤ 1.62e-5` / `≤ 0.125 ✓` |
| `WMMA_16x16x16_FP8` (`v_wmma_f32_16x16x16_fp8_fp8`) | Formally rejected (`gfx1151`) | `acc=0.000e+00`, `e2e=1.64e-1` (2-VGPR) | `≤ 1.62e-5` / `≤ 2.000 ✓` |
| `FlashAttn_16x16x16` (`2× WMMA + Softmax`) | `max_err = 8.522e-05` | `max_err = 8.522e-05` | `≤ 5.045e-04 ✓` |
| `FlashAttn-2 Online` (`N_kv=64`, `4×2` WMMA loop) | `max_err = 3.078e-05` | `max_err = 3.079e-05` | `CFG-SAFE ✓` |
| `RMSNorm_F32` (`dim=128`, 6 barriers) | `max_err = 2.749e-07` | `max_err = 2.749e-07` | `CFG-SAFE ✓` |
| `RoPE_F32` (1,024 pairs) | `coord=8.92e-8`, `norm=3.04e-7` | `coord=8.92e-8`, `norm=3.04e-7` | `Norm identity proved ✓` |
| `Clotho-GPU` 18.66M-Exec 7-WG Search | `162.8 ms` (`114.7M/s`) | `55.4 ms` (`336.8M/s`) | **Lean 4 kernel certified ✓** |
| `Clotho-GPU` **152.4M-Exec Dual-GPU Parallel** | **Combined wall: `368.80 ms` (`413.3M execs/s`, `0` races!)** | (`101.3M/s` + `315.5M/s`) | **Lean 4 kernel certified ✓** |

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

# Verify raw compiled RDNA 4 `.hsaco` / ELF64 GPU executables (zero assembler trust!):
lake exe clotho-chk --elf /path/to/kernel_gfx1201.hsaco

# Batch-verify all 106 dual-arch LLM + concurrency + IronGPU-EDA kernels (requires ROCm hipcc):
python3 scripts/verify_corpus.py
```

## License

Apache-2.0 — see [LICENSE](LICENSE).
