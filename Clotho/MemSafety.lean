/-
  Clotho v4.0: Formal GPU Memory-Safety Bounds & Zero LDS Bank-Conflict Proofs
               for AMD RDNA 3.5 (`gfx1151`, Strix Halo) & RDNA 4 (`gfx1201`, R9700)

  Goes beyond Lachesis with zero-`sorry`, zero-Mathlib (`[propext, Quot.sound]` only!) proofs of:
  1. **Zero LDS Bank-Conflict Theorem (Odd Stride)**:
     AMD RDNA 3.5/4 LDS has 32 banks of 4 bytes (`bank(addr) = (addr / 4) % 32`).
     Proves that for ANY odd stride `s` (`s % 2 = 1`, e.g., `s = 1` contiguous, `s = 17` padded
     16×16 transpose, `s = 33` padded 32×32 FlashAttention tile), all 32 lanes of a Wave32
     map to 32 DISTINCT LDS banks (`0` bank conflicts!).
  2. **Even-Stride Conflict Witness Theorem**:
     Proves that ANY even stride `s = 2 * k` (e.g., unpadded `s = 16` or `s = 32` tile transpose)
     GUARANTEES a bank conflict between lane `0` and lane `16`!
  3. **XOR-Swizzle Zero Bank-Conflict Theorem (FlashAttention / Tensor Core LDS Layout)**:
     Proves that XOR-swizzled bank indexing `(lane ^^^ row) % 32` is strictly conflict-free
     across all 32 lanes for EVERY row `row < 32`!
  4. **Global Memory Bounds-Safety Theorem (`global_linear_bounds_safe`)**:
     Proves that any guarded linear Wave32 access `tid < N` at `base + elemBytes * tid + fieldOff`
     stays strictly within `[base, base + elemBytes * N)` — ZERO out-of-bounds reads or writes!
-/

import Clotho.ISA

namespace Clotho.MemSafety

open Clotho.ISA

/-- AMD RDNA 3.5 / RDNA 4 LDS bank index (32 banks, 4-byte bank width). -/
def ldsBank (byteAddr : Nat) : Nat := (byteAddr / 4) % 32

/-- Linear per-lane 32-bit LDS word address: `base + 4 * (stride * lane + offset)`. -/
def linearLdsAddr (base stride offset lane : Nat) : Nat :=
  base + 4 * (stride * lane + offset)

/-- Helper: `((4 * x) / 4) = x`. -/
theorem div_four_mul_four (x : Nat) : (4 * x) / 4 = x := by omega

/-- Helper: If `s` is odd (`s % 2 = 1`) and `32 ∣ s * d` with `d < 32`, then `d = 0`! -/
theorem odd_mul_mod32_zero (s d : Nat) (hodd : s % 2 = 1) (hd : d < 32)
    (hdiv : (s * d) % 32 = 0) : d = 0 := by
  -- Since `s` is odd, `s` is coprime to 32 = 2^5; check exhaustively via `s % 32` (finite 32 cases!).
  have hred : ((s % 32) * d) % 32 = 0 := by
    rw [Nat.mul_mod, Nat.mod_mod, ← Nat.mul_mod]
    exact hdiv
  have hodd32 : (s % 32) % 2 = 1 := by omega
  have hs32 : s % 32 < 32 := Nat.mod_lt s (by decide)
  -- Finite decidable check over all `(r < 32, d < 32)` with `r % 2 = 1`!
  have hfin : ∀ r : Fin 32, ∀ x : Fin 32, r.val % 2 = 1 → (r.val * x.val) % 32 = 0 → x.val = 0 := by
    decide
  exact hfin ⟨s % 32, hs32⟩ ⟨d, hd⟩ hodd32 hred

/--
  Theorem 1 (Zero LDS Bank Conflicts for ANY Odd Stride on RDNA 3.5 / RDNA 4 Wave32!):
  For ANY 4-byte-aligned base (`base % 4 = 0`), ANY offset, and ANY odd stride `stride % 2 = 1`
  (including `stride = 1`, padded `16+1 = 17`, padded `32+1 = 33`), distinct Wave32 lanes
  `i, j < 32` NEVER hit the same LDS bank!
-/
theorem lds_bank_conflict_free_of_odd_stride
    (base stride offset i j : Nat)
    (halign : base % 4 = 0) (hodd : stride % 2 = 1)
    (hi : i < 32) (hj : j < 32)
    (hbank : ldsBank (linearLdsAddr base stride offset i) =
             ldsBank (linearLdsAddr base stride offset j)) :
    i = j := by
  unfold ldsBank linearLdsAddr at hbank
  have hdiv_i : (base + 4 * (stride * i + offset)) / 4 = base / 4 + stride * i + offset := by omega
  have hdiv_j : (base + 4 * (stride * j + offset)) / 4 = base / 4 + stride * j + offset := by omega
  rw [hdiv_i, hdiv_j] at hbank
  rcases Nat.lt_trichotomy i j with hlt | heq | hgt
  · have hdiff : (stride * (j - i)) % 32 = 0 := by
      have hmul : stride * j = stride * i + stride * (j - i) := by
        rw [← Nat.mul_add]; congr 1; omega
      omega
    have hzero := odd_mul_mod32_zero stride (j - i) hodd (by omega) hdiff
    omega
  · exact heq
  · have hdiff : (stride * (i - j)) % 32 = 0 := by
      have hmul : stride * i = stride * j + stride * (i - j) := by
        rw [← Nat.mul_add]; congr 1; omega
      omega
    have hzero := odd_mul_mod32_zero stride (i - j) hodd (by omega) hdiff
    omega

/--
  Theorem 2 (Adversarial Even-Stride Bank Conflict Proof):
  For ANY even stride `stride = 2 * k` (e.g., unpadded `stride = 16` or `32` matrix tile!),
  lane `0` and lane `16` ALWAYS collide on the EXACT same RDNA 3.5/4 LDS bank!
-/
theorem lds_bank_conflict_of_even_stride
    (base k offset : Nat) (halign : base % 4 = 0) :
    ldsBank (linearLdsAddr base (2 * k) offset 0) =
    ldsBank (linearLdsAddr base (2 * k) offset 16) := by
  unfold ldsBank linearLdsAddr
  have h0 : (base + 4 * (2 * k * 0 + offset)) / 4 = base / 4 + offset := by omega
  have h16 : (base + 4 * (2 * k * 16 + offset)) / 4 = base / 4 + offset + 32 * k := by omega
  rw [h0, h16]
  omega

/--
  Theorem 3 (FlashAttention / Matrix-Core XOR-Swizzle Zero Bank-Conflict Proof):
  For ANY row `row < 32`, XOR-swizzling lane `i < 32` via `i ^^^ row` produces
  32 strictly distinct LDS banks across all 32 lanes of Wave32!
-/
theorem lds_xor_swizzle_conflict_free (row i j : Fin 32)
    (h : (i.val ^^^ row.val) % 32 = (j.val ^^^ row.val) % 32) : i = j := by
  have hfin : ∀ r a b : Fin 32, (a.val ^^^ r.val) % 32 = (b.val ^^^ r.val) % 32 → a = b := by
    decide
  exact hfin row i j h

/--
  Theorem 4 (Global Memory Linear Bounds-Safety Proof):
  If a Wave32 kernel guards `tid < N` (via `v_cmpx_gt_u32` + `s_cbranch_execz`) and accesses
  `accessBytes` starting at `base + elemBytes * tid + fieldOff` where
  `fieldOff + accessBytes ≤ elemBytes`, then EVERY byte read or written lies strictly inside
  the allocated buffer `[base, base + elemBytes * N)` — ZERO out-of-bounds memory access!
-/
theorem global_linear_bounds_safe
    (base elemBytes fieldOff accessBytes tid N : Nat)
    (hguard : tid < N)
    (hfield : fieldOff + accessBytes ≤ elemBytes) :
    base ≤ base + elemBytes * tid + fieldOff ∧
    base + elemBytes * tid + fieldOff + accessBytes ≤ base + elemBytes * N := by
  constructor
  · omega
  · have hstep : tid + 1 ≤ N := hguard
    have hmul : elemBytes * (tid + 1) ≤ elemBytes * N := Nat.mul_le_mul_left elemBytes hstep
    rw [Nat.mul_add, Nat.mul_one] at hmul
    omega

/--
  Theorem 5 (2D Tile Bounds-Safety Proof — FlashAttention / Matrix Kernels):
  For any 2D matrix `rows × cols` with element size `elemBytes`, guarded by `r < rows` and `c < cols`,
  element `(r, c)` at `base + elemBytes * (r * cols + c)` stays strictly inside
  `[base, base + elemBytes * (rows * cols))`!
-/
theorem global_2d_tile_bounds_safe
    (base elemBytes r c rows cols : Nat)
    (hr : r < rows) (hc : c < cols) :
    base + elemBytes * (r * cols + c) + elemBytes ≤ base + elemBytes * (rows * cols) := by
  have hidx : r * cols + c + 1 ≤ rows * cols := by
    have h1 : r * cols + c + 1 ≤ r * cols + cols := by omega
    have h2 : r * cols + cols = (r + 1) * cols := by rw [Nat.add_mul, Nat.one_mul]
    have h3 : (r + 1) * cols ≤ rows * cols := Nat.mul_le_mul_right cols hr
    omega
  have hmul : elemBytes * (r * cols + c + 1) ≤ elemBytes * (rows * cols) :=
    Nat.mul_le_mul_left elemBytes hidx
  rw [Nat.mul_add, Nat.mul_one] at hmul
  omega

end Clotho.MemSafety
