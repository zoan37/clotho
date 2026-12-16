#!/usr/bin/env python3
"""
Clotho v5.3 Zero-Assembler-Trust Adversarial Binary Tamper Regression Suite.
Verifies all 30 real compiled dual-arch RDNA 3.5 (gfx1151) & RDNA 4 (gfx1201) .hsaco kernels
pass BIN-CFG-SAFE, then synthesizes 5 distinct binary tamper attacks and asserts Clotho
catches EVERY attack fail-closed (EXIT=1) with the exact expected diagnostic!
"""
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHK = os.path.join(ROOT, ".lake", "build", "bin", "clotho-chk")
ELF_DIR = os.path.join(ROOT, "tests", "elf")

CLEAN_FILES = [
    os.path.join(ELF_DIR, fn)
    for fn in [
        "dual_1151.hsaco",
        "dual_1201.hsaco",
        "maskverify_1151.hsaco",
        "maskverify_1201.hsaco",
        "wmma_1151.hsaco",
        "wmma_1201.hsaco",
    ]
]


def run_chk(paths):
    return subprocess.run([CHK, "--elf", *paths], capture_output=True, text=True)


def patch_first(src_path, pat_hex, repl_hex, out_path):
    data = bytearray(open(src_path, "rb").read())
    pat = bytes.fromhex(pat_hex)
    repl = bytes.fromhex(repl_hex)
    assert len(pat) == len(repl)
    pos = data.find(pat)
    assert pos > 0, f"Pattern {pat_hex} not found in {src_path}"
    data[pos : pos + len(pat)] = repl
    with open(out_path, "wb") as f:
        f.write(data)
    return pos


def main():
    # 1. Verify all 30 real compiled dual-arch kernels PASS cleanly
    p = run_chk(CLEAN_FILES)
    print(p.stdout.splitlines()[-1] if p.stdout else "(empty)")
    if p.returncode != 0:
        print(p.stdout)
        print(p.stderr, file=sys.stderr)
        sys.exit(1)
    assert "30/30 BIN-CFG-SAFE" in p.stdout, "Expected 30/30 BIN-CFG-SAFE!"

    with tempfile.TemporaryDirectory(prefix="clotho_tamper_") as td:
        cases = [
            # 1. Missing s_wait_loadcnt 0x0 -> s_nop 0 on RDNA 4 (RAW load hazard in fused_adam / maskverify!)
            (
                "Missing s_wait_loadcnt (gfx1201 RAW)",
                os.path.join(ELF_DIR, "maskverify_1201.hsaco"),
                "0000C0BF",  # s_wait_loadcnt 0x0
                "000080BF",  # s_nop 0
                "ldHaz=[(",
            ),
            # 2. Divergent barrier on RDNA 3.5: delete s_or_b32 exec_lo, exec_lo, s2
            (
                "Divergent s_barrier (gfx1151 EXEC)",
                os.path.join(ELF_DIR, "dual_1151.hsaco"),
                "7E027E8C",  # s_or_b32 exec_lo, exec_lo, s2
                "000080BF",  # s_nop 0
                "barDiv=[48, 96]",
            ),
            # 3. Divergent barrier on RDNA 4: delete s_or_b32 exec_lo, exec_lo, s2
            (
                "Divergent s_barrier (gfx1201 EXEC)",
                os.path.join(ELF_DIR, "dual_1201.hsaco"),
                "7E027E8C",  # s_or_b32 exec_lo, exec_lo, s2
                "000080BF",  # s_nop 0
                "barDiv=[48, 52, 104, 108]",
            ),
            # 4. RDNA 4 Split-Barrier unwaited signal: delete s_barrier_wait 0xffff
            (
                "Unwaited s_barrier_signal (gfx1201 SplitBar)",
                os.path.join(ELF_DIR, "dual_1201.hsaco"),
                "FFFF94BF",  # s_barrier_wait 0xffff
                "000080BF",  # s_nop 0
                "splitBar=[84, 104, 108, 248]",
            ),
            # 5. RDNA 4 Split-Barrier orphan wait: delete s_barrier_signal -1
            (
                "Orphan s_barrier_wait (gfx1201 SplitBar)",
                os.path.join(ELF_DIR, "dual_1201.hsaco"),
                "C14E80BE",  # s_barrier_signal -1
                "000080BF",  # s_nop 0
                "splitBar=[52,",
            ),
            # 6. Binary CFI violation: corrupt s_cbranch_scc1 target to jump OOB past .text!
            (
                "Out-of-Bounds Branch Target (gfx1201 CFI)",
                os.path.join(ELF_DIR, "dual_1201.hsaco"),
                "3900A2BF",  # s_cbranch_scc1 +57
                "FF1FA2BF",  # s_cbranch_scc1 +8191 -> way outside .text!
                "cfi=[(16,",
            ),
            # 7. Illegal VOPD dual-issue bundle: patch srcx0 to inline literal 255 alongside SGPR srcy0=s15!
            (
                "Illegal VOPD Literal+SGPR Bus Collision (gfx1201 VOPD)",
                os.path.join(ELF_DIR, "dual_1201.hsaco"),
                "0E0010CA0F000000",  # v_dual_mov_b32 v0, s14 :: v_dual_mov_b32 v1, s15
                "FF0010CA0F000000",  # v_dual_mov_b32 v0, lit32 :: v_dual_mov_b32 v1, s15 (illegal!)
                "vopdErr=[104]",
            ),
        ]

        for idx, (label, src, pat, repl, expect) in enumerate(cases, 1):
            out_bin = os.path.join(td, f"tamper_{idx}.hsaco")
            off = patch_first(src, pat, repl, out_bin)
            r = run_chk([out_bin])
            if r.returncode == 0 or expect not in r.stdout:
                print(f"FAIL [{label}]: rc={r.returncode}, expected '{expect}' in output!")
                print(r.stdout)
                sys.exit(1)
            print(f"  [CAUGHT ✓] #{idx} {label} (patched@{off}, EXIT={r.returncode}, matched '{expect}')")

    print("\nALL 30/30 CLEAN DUAL-ARCH .HSACO KERNELS + 7/7 ADVERSARIAL BINARY TAMPER ATTACKS PASSED ✓")


if __name__ == "__main__":
    main()
