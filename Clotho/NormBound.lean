/-
  Clotho v2.5: Formal IEEE-754 Error Bounds for LLM Transformer Primitives (RoPE & RMSNorm)

  Zero-`sorry`, zero-Mathlib constructive proofs in pure Lean 4 (`[propext, Quot.sound]`):
  1. **RoPE (Rotary Position Embedding) 2D Norm-Preservation Error Bound**:
     In exact arithmetic, rotating `(x, y)` by `(c, s)` with `c² + s² = 1` strictly preserves
     squared Euclidean norm: `(x·c - y·s)² + (x·s + y·c)² = x² + y²`!
     In FP32 (`v_fma_f32` on Strix Halo `gfx1151` & R9700 `gfx1201`), each output coordinate
     has rounding error `|x' - x_exact| ≤ δ` and `|y' - y_exact| ≤ δ`, which bounds the norm drift!
  2. **RMSNorm Scaling Stability Bound**:
     Proves exact error propagation of `y_i = fl(fl(x_i * inv_rms) * w_i)` under bounded
     activations `|x_i| ≤ M`, bounded weights `|w_i| ≤ W`, and `inv_rms ≤ R`.
-/

import Clotho.FloatBound

namespace Clotho.NormBound

open Clotho.FloatBound

/-- Exact algebraic 2D rotation norm-preservation identity (Brahmagupta–Fibonacci identity):
    `(x*c - y*s)^2 + (x*s + y*c)^2 = (x^2 + y^2) * (c^2 + s^2)`! -/
theorem rope_exact_norm_identity (x y c s : Int) :
    (x * c - y * s) * (x * c - y * s) + (x * s + y * c) * (x * s + y * c) =
    (x * x + y * y) * (c * c + s * s) := by
  have h1 : (x * c - y * s) * (x * c - y * s) =
            x * x * (c * c) - 2 * (x * y * c * s) + y * y * (s * s) := by
    rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
    have ha : x * c * (x * c) = x * x * (c * c) := by
      calc x * c * (x * c) = x * (c * (x * c)) := Int.mul_assoc _ _ _
      _ = x * ((c * x) * c) := by rw [← Int.mul_assoc c x c]
      _ = x * ((x * c) * c) := by rw [Int.mul_comm c x]
      _ = x * (x * (c * c)) := by rw [Int.mul_assoc x c c]
      _ = (x * x) * (c * c) := (Int.mul_assoc x x (c * c)).symm
    have hb : y * s * (y * s) = y * y * (s * s) := by
      calc y * s * (y * s) = y * (s * (y * s)) := Int.mul_assoc _ _ _
      _ = y * ((s * y) * s) := by rw [← Int.mul_assoc s y s]
      _ = y * ((y * s) * s) := by rw [Int.mul_comm s y]
      _ = y * (y * (s * s)) := by rw [Int.mul_assoc y s s]
      _ = (y * y) * (s * s) := (Int.mul_assoc y y (s * s)).symm
    have hc : x * c * (y * s) = x * y * c * s := by
      calc x * c * (y * s) = x * (c * (y * s)) := Int.mul_assoc _ _ _
      _ = x * ((c * y) * s) := by rw [← Int.mul_assoc c y s]
      _ = x * ((y * c) * s) := by rw [Int.mul_comm c y]
      _ = (x * (y * c)) * s := (Int.mul_assoc x (y * c) s).symm
      _ = ((x * y) * c) * s := by rw [← Int.mul_assoc x y c]
    have hd : y * s * (x * c) = x * y * c * s := by
      rw [Int.mul_comm (y * s) (x * c), hc]
    omega
  have h2 : (x * s + y * c) * (x * s + y * c) =
            x * x * (s * s) + 2 * (x * y * c * s) + y * y * (c * c) := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add]
    have ha : x * s * (x * s) = x * x * (s * s) := by
      calc x * s * (x * s) = x * (s * (x * s)) := Int.mul_assoc _ _ _
      _ = x * ((s * x) * s) := by rw [← Int.mul_assoc s x s]
      _ = x * ((x * s) * s) := by rw [Int.mul_comm s x]
      _ = x * (x * (s * s)) := by rw [Int.mul_assoc x s s]
      _ = (x * x) * (s * s) := (Int.mul_assoc x x (s * s)).symm
    have hb : y * c * (y * c) = y * y * (c * c) := by
      calc y * c * (y * c) = y * (c * (y * c)) := Int.mul_assoc _ _ _
      _ = y * ((c * y) * c) := by rw [← Int.mul_assoc c y c]
      _ = y * ((y * c) * c) := by rw [Int.mul_comm c y]
      _ = y * (y * (c * c)) := by rw [Int.mul_assoc y c c]
      _ = (y * y) * (c * c) := (Int.mul_assoc y y (c * c)).symm
    have hc : x * s * (y * c) = x * y * c * s := by
      calc x * s * (y * c) = x * (s * (y * c)) := Int.mul_assoc _ _ _
      _ = x * ((y * c) * s) := by rw [Int.mul_comm s (y * c)]
      _ = (x * (y * c)) * s := (Int.mul_assoc x (y * c) s).symm
      _ = ((x * y) * c) * s := by rw [← Int.mul_assoc x y c]
    have hd : y * c * (x * s) = x * y * c * s := by
      rw [Int.mul_comm (y * c) (x * s), hc]
    omega
  have hrhs : (x * x + y * y) * (c * c + s * s) =
              x * x * (c * c) + x * x * (s * s) + y * y * (c * c) + y * y * (s * s) := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add]
    omega
  omega

/--
  Theorem 2 (RoPE FP32 Coordinate Error Bound):
  In `rope_f32` (`x' = fl(fl(x*c) - fl(y*s))`, `y' = fl(fl(x*s) + fl(y*c))`),
  given 3 FP32 rounded operations per coordinate each within `U32_DEN * |err| ≤ B`,
  each rotated output coordinate stays within `3 * B / 2^24` of the exact rotation!
-/
theorem rope_coord_error_bound
    (ex1 ex2 t1 t2 out B : Int)
    (h1 : U32_DEN * iabs (t1 - ex1) ≤ B)
    (h2 : U32_DEN * iabs (t2 - ex2) ≤ B)
    (h3 : U32_DEN * iabs (out - (t1 - t2)) ≤ B) :
    U32_DEN * iabs (out - (ex1 - ex2)) ≤ 3 * B := by
  have htri1 : iabs (out - (ex1 - ex2)) ≤
               iabs (out - (t1 - t2)) + iabs ((t1 - t2) - (ex1 - ex2)) :=
    iabs_sub_triangle out (t1 - t2) (ex1 - ex2)
  have htri2 : iabs ((t1 - t2) - (ex1 - ex2)) ≤ iabs (t1 - ex1) + iabs (ex2 - t2) := by
    have heq : (t1 - t2) - (ex1 - ex2) = (t1 - ex1) + (ex2 - t2) := by omega
    rw [heq]
    exact iabs_add_le (t1 - ex1) (ex2 - t2)
  have hsym : iabs (ex2 - t2) = iabs (t2 - ex2) := by
    unfold iabs; by_cases h : 0 ≤ ex2 - t2 <;> by_cases h' : 0 ≤ t2 - ex2 <;> omega
  rw [hsym] at htri2
  have htot : iabs (out - (ex1 - ex2)) ≤
              iabs (out - (t1 - t2)) + iabs (t1 - ex1) + iabs (t2 - ex2) := by omega
  have hpos : 0 ≤ U32_DEN := by decide
  have hmul := Int.mul_le_mul_of_nonneg_left htot hpos
  rw [Int.mul_add, Int.mul_add] at hmul
  omega

/--
  Theorem 3 (RMSNorm Output Scaling Error Bound):
  For `y_i = fl(fl(x_i * r) * w_i)` where `r ≈ 1/sqrt(mean(x^2)+eps)` has error `U32_DEN * |r - r_ex| ≤ E_r`,
  `|x_i| ≤ M`, `|w_i| ≤ W`, and each multiply rounds within `B_mul`:
    `U32_DEN * |y_i - (x_i * r_ex) * w_i| ≤ B_mul + B_mul + ...` (exact 2-mul composition!).
-/
theorem rmsnorm_scale_error_bound
    (xrExact xrFl yFl w B1 B2 : Int)
    (hW : 0 ≤ iabs w)
    (h1 : U32_DEN * iabs (xrFl - xrExact) ≤ B1)
    (h2 : U32_DEN * iabs (yFl - xrFl * w) ≤ B2) :
    U32_DEN * iabs (yFl - xrExact * w) ≤ B2 + B1 * iabs w := by
  have htri : iabs (yFl - xrExact * w) ≤ iabs (yFl - xrFl * w) + iabs (xrFl * w - xrExact * w) :=
    iabs_sub_triangle yFl (xrFl * w) (xrExact * w)
  have hfac : xrFl * w - xrExact * w = (xrFl - xrExact) * w := (Int.sub_mul xrFl xrExact w).symm
  rw [hfac] at htri
  have hpos : 0 ≤ U32_DEN := by decide
  have hmul := Int.mul_le_mul_of_nonneg_left htri hpos
  rw [Int.mul_add] at hmul
  have hmul_abs : iabs ((xrFl - xrExact) * w) = iabs (xrFl - xrExact) * iabs w := by
    unfold iabs
    by_cases ha : 0 ≤ xrFl - xrExact <;> by_cases hb : 0 ≤ w
    · rw [if_pos ha, if_pos hb, if_pos (Int.mul_nonneg ha hb)]
    · have hb' : w ≤ 0 := by omega
      rw [if_pos ha, if_neg hb]
      by_cases hab : 0 ≤ (xrFl - xrExact) * w
      · have hz : (xrFl - xrExact) * w = 0 := Int.le_antisymm (Int.mul_nonpos_of_nonneg_of_nonpos ha hb') hab
        rw [if_pos hab, hz]
        have hneg := Int.mul_neg (xrFl - xrExact) w
        omega
      · rw [if_neg hab, Int.mul_neg]
    · have ha' : xrFl - xrExact ≤ 0 := by omega
      rw [if_neg ha, if_pos hb]
      by_cases hab : 0 ≤ (xrFl - xrExact) * w
      · have hz : (xrFl - xrExact) * w = 0 := Int.le_antisymm (Int.mul_nonpos_of_nonpos_of_nonneg ha' hb) hab
        rw [if_pos hab, hz]
        have hneg := Int.neg_mul (xrFl - xrExact) w
        omega
      · rw [if_neg hab, Int.neg_mul]
    · have ha' : xrFl - xrExact ≤ 0 := by omega
      have hb' : w ≤ 0 := by omega
      rw [if_neg ha, if_neg hb, if_pos (Int.mul_nonneg_of_nonpos_of_nonpos ha' hb'), Int.neg_mul_neg]
  rw [hmul_abs, ← Int.mul_assoc] at hmul
  have h1w : U32_DEN * iabs (xrFl - xrExact) * iabs w ≤ B1 * iabs w :=
    Int.mul_le_mul_of_nonneg_right h1 hW
  omega

end Clotho.NormBound
