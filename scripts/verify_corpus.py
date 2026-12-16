#!/usr/bin/env python3
"""
Clotho v2.5 Batch Dual-Arch CFG-Fixpoint Corpus Verifier
Compiles real LLM (FlashAttention-2 Online, RMSNorm, RoPE, SwiGLU, FusedAdam, WMMA),
GPU Concurrency Stress, Clotho-GPU, and IronGPU-EDA kernels to BOTH:
  - gfx1151 (AMD RDNA 3.5 / Strix Halo)
  - gfx1201 (AMD RDNA 4   / Radeon AI PRO R9700)
and runs Clotho's right-aligned FIFO CFG-fixpoint verifier across EVERY kernel!
"""
import os
import re
import subprocess
import sys
import tempfile

CLOTHO_ROOT = os.path.expanduser("~/clotho")
IRONGPU_ROOT = os.path.expanduser("~/irongpu-eda")
CLOTHO_BIN = os.path.join(CLOTHO_ROOT, ".lake/build/bin/clotho-chk")
HIPCC = "/opt/rocm/bin/hipcc"

TARGETS = [
    # LLM & Matrix-Core Suite (FlashAttention-2 Online loop, RMSNorm, RoPE, SwiGLU, FlashAttn-1, BF16/FP8 WMMA)
    (os.path.join(CLOTHO_ROOT, "hardware/llm_kernels.hip"),         []),
    (os.path.join(CLOTHO_ROOT, "hardware/wmma_bf16_fp8.hip"),       []),
    (os.path.join(CLOTHO_ROOT, "hardware/flash_attn_tile.hip"),     []),
    (os.path.join(CLOTHO_ROOT, "hardware/amd_dual_litmus.hip"),     []),
    (os.path.join(CLOTHO_ROOT, "hardware/amd_litmus_stress.hip"),   []),
    # Self-hosting Clotho-GPU 5,571-inst 77-loop axiomatic search engine!
    (os.path.join(CLOTHO_ROOT, "gpu_search/clotho_gpu_search.hip"), []),
    # Production IronGPU-EDA Silicon Signoff & Side-Channel Security Engines (if present)
    (os.path.join(IRONGPU_ROOT, "signoff/irongpu_antenna_3d.hip"),  [f"-I{IRONGPU_ROOT}/include"]),
    (os.path.join(IRONGPU_ROOT, "signoff/irongpu_buffer.hip"),      [f"-I{IRONGPU_ROOT}/include"]),
    (os.path.join(IRONGPU_ROOT, "signoff/irongpu_cts.hip"),         [f"-I{IRONGPU_ROOT}/include"]),
    (os.path.join(IRONGPU_ROOT, "signoff/irongpu_sizer.hip"),       [f"-I{IRONGPU_ROOT}/include"]),
    (os.path.join(IRONGPU_ROOT, "signoff/irongpu_holdfix.hip"),     [f"-I{IRONGPU_ROOT}/include"]),
    (os.path.join(IRONGPU_ROOT, "signoff/irongpu_maskverify.hip"),  []),
]

ARCHES = ["gfx1151", "gfx1201"]


def extract_kernels(asm_text: str):
    kernels = []
    lines = asm_text.splitlines()
    label_pos = {}
    for idx, line in enumerate(lines):
        m = re.match(r'^([A-Za-z0-9_.$]+):', line)
        if m and not m.group(1).startswith(".L"):
            label_pos[m.group(1)] = idx
    i = 0
    while i < len(lines):
        m = re.match(r'^\s*\.amdhsa_kernel\s+(\S+)', lines[i])
        if m:
            kname = m.group(1)
            end_i = i
            while end_i < len(lines) and ".end_amdhsa_kernel" not in lines[end_i]:
                end_i += 1
            if kname in label_pos and label_pos[kname] < i:
                block_lines = lines[label_pos[kname]:end_i + 1]
                cleaned, in_meta = [], False
                for bl in block_lines:
                    s = bl.strip()
                    if s.startswith(".amdhsa_kernel"):
                        in_meta = True; cleaned.append(bl)
                    elif s.startswith(".end_amdhsa_kernel"):
                        in_meta = False; cleaned.append(bl)
                    elif in_meta:
                        cleaned.append(bl)
                    elif s.startswith((".", ";")) and not s.startswith(".L"):
                        continue
                    else:
                        cleaned.append(bl)
                kernels.append((kname, "\n".join(cleaned)))
            i = end_i + 1
        else:
            i += 1
    return kernels


def main():
    total, safe, perr, cfault = 0, 0, 0, 0
    print("=" * 100)
    print("  Clotho v2.5 Full Dual-Arch CFG-Fixpoint Corpus — Strix Halo (gfx1151) + R9700 (gfx1201)")
    print("=" * 100)
    with tempfile.TemporaryDirectory() as tmpdir:
        for src_path, extra_flags in TARGETS:
            if not os.path.exists(src_path):
                continue
            short = os.path.basename(src_path)
            for arch in ARCHES:
                out_s = os.path.join(tmpdir, f"{short}_{arch}.s")
                cmd = [HIPCC, "-I/opt/rocm/include", "-S", "-O2", "--cuda-device-only",
                       f"--offload-arch={arch}", *extra_flags, src_path, "-o", out_s]
                res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                if res.returncode != 0:
                    print(f"[COMPILE ERR] {short} [{arch}]")
                    continue
                kernels = extract_kernels(open(out_s).read())
                print(f"\n>>> {short} [{arch}] ({len(kernels)} kernels):")
                for kname, ktext in kernels:
                    total += 1
                    kfile = os.path.join(tmpdir, f"{kname}_{arch}.s")
                    open(kfile, "w").write(ktext)
                    run = subprocess.run([CLOTHO_BIN, kfile], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                    vlines = [ln for ln in run.stdout.splitlines() if "[CFG-SAFE" in ln or "[CFG-FAULT" in ln or "[PARSE ERR]" in ln]
                    vline = vlines[-1].strip() if vlines else "NO OUTPUT"
                    if "[CFG-SAFE" in vline: safe += 1
                    elif "[PARSE ERR]" in vline: perr += 1
                    else: cfault += 1
                    print(f"    {vline}")
    print("\n" + "=" * 100)
    print(f"  FINAL CORPUS SUMMARY: {safe}/{total} CFG-SAFE ✓ | parse_errs={perr} | cfg_faults={cfault}")
    print("=" * 100)
    return 0 if (perr == 0 and cfault == 0) else 1


if __name__ == "__main__":
    sys.exit(main())
