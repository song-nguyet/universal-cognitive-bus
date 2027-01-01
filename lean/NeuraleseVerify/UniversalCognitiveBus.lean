import NeuraleseVerify.CategoryTopos
import NeuraleseVerify.HoloNeuralese
import NeuraleseVerify.YangMillsRG

/-!
# Universal-Cognitive-Bus — formal fragments of the 13th repository

The core repository combines a Lawvere–Tierney sheafified truth gate, an
SO(3)-gauge-invariant Casimir norm, and orthogonal latent transport.  This
module checks the algebraic fragments used in those claims:
* double-negation sheafification is idempotent on every one of the 32 masks
  of the five-world causal site, and fixes `⊤`;
* the rational SO(2)⊂SO(3) rotation preserves the Euclidean three-vector
  norm (the two-coordinate block used by the Casimir descriptor);
* an orthogonal two-dimensional transport preserves inner products.

The repository's 64-D MERA implementation, learned multi-slot benchmark, and
cloud-inversion experiment are outside this algebraic model.
-/

namespace Neuralese.UCB

open Neuralese.Topos

/-- `Sh_{¬¬}` sheafification from `sheafify_truth_sieve`. -/
def sheafify (s : Nat) : Nat := Topos.neg (Topos.neg s)

/-- Sheafification is idempotent on all masks of the 5-world site. -/
theorem sheafify_idempotent_all :
    (List.range 32).all (fun s => sheafify (sheafify s) == sheafify s) = true := by
  decide +kernel

/-- The top sieve is fixed by sheafification. -/
theorem sheafify_top : sheafify 31 = 31 := by decide +kernel

/-- Rational `SO(3)` rotation `rot3 c s` applied to a 3-vector. -/
def rotVec (c s x y z : Rat) : Rat × Rat × Rat :=
  (c * x - s * y, s * x + c * y, z)

theorem casimir_norm_invariant (c s x y z : Rat) (h : c^2 + s^2 = 1) :
    let r := rotVec c s x y z
    r.1^2 + r.2.1^2 + r.2.2^2 = x^2 + y^2 + z^2 := by
  simp only [rotVec]
  grind

/-- Inner product of two transported 2-D latent vectors is preserved by an
orthogonal rotation (`Q_ephem ∈ O(d)` in `split_inference_privacy.rs`). -/
theorem orthogonal_inner_product_invariant (c s x1 y1 x2 y2 : Rat)
    (h : c^2 + s^2 = 1) :
    (c*x1 - s*y1) * (c*x2 - s*y2) + (s*x1 + c*y1) * (s*x2 + c*y2) =
      x1*x2 + y1*y2 := by
  grind

/-- The 64 → 4 bulk compression ratio is `16×`. -/
theorem bulk_compression_ratio : 64 / 4 = 16 := by decide

def rotSO3 (ca sa cb sb x y z : Rat) : Rat × Rat × Rat :=
  let (y1, z1) := Holo.rot cb sb y z
  let (x2, y2) := Holo.rot ca sa x y1
  (x2, y2, z1)

theorem so3_two_angle_norm_invariant (ca sa cb sb x y z : Rat)
    (ha : ca^2 + sa^2 = 1) (hb : cb^2 + sb^2 = 1) :
    let r := rotSO3 ca sa cb sb x y z
    r.1^2 + r.2.1^2 + r.2.2^2 = x^2 + y^2 + z^2 := by
  simp only [rotSO3]
  have h1 := Holo.rot_norm cb sb y z hb
  have h2 := Holo.rot_norm ca sa x (Holo.rot cb sb y z).1 ha
  grind


/-- Inner product of two transported 3-vectors is preserved by the two-angle
`SO(3)` rotation. -/
theorem so3_two_angle_inner_product_invariant
    (ca sa cb sb x1 y1 z1 x2 y2 z2 : Rat)
    (ha : ca^2 + sa^2 = 1) (hb : cb^2 + sb^2 = 1) :
    let r1 := rotSO3 ca sa cb sb x1 y1 z1
    let r2 := rotSO3 ca sa cb sb x2 y2 z2
    r1.1 * r2.1 + r1.2.1 * r2.2.1 + r1.2.2 * r2.2.2 =
      x1*x2 + y1*y2 + z1*z2 := by
  simp only [rotSO3, Holo.rot]
  have hz := orthogonal_inner_product_invariant cb sb y1 z1 y2 z2 hb
  have hxy := orthogonal_inner_product_invariant ca sa x1
    (cb*y1 - sb*z1) x2 (cb*y2 - sb*z2) ha
  grind

/-- Therefore squared Euclidean distance between two 3-vectors is invariant
under the two-angle `SO(3)` rotation. -/
theorem so3_two_angle_distance_invariant
    (ca sa cb sb x1 y1 z1 x2 y2 z2 : Rat)
    (ha : ca^2 + sa^2 = 1) (hb : cb^2 + sb^2 = 1) :
    let r1 := rotSO3 ca sa cb sb x1 y1 z1
    let r2 := rotSO3 ca sa cb sb x2 y2 z2
    (r1.1 - r2.1)^2 + (r1.2.1 - r2.2.1)^2 + (r1.2.2 - r2.2.2)^2 =
      (x1 - x2)^2 + (y1 - y2)^2 + (z1 - z2)^2 := by
  have hi := so3_two_angle_inner_product_invariant ca sa cb sb x1 y1 z1 x2 y2 z2 ha hb
  have hn1 := so3_two_angle_norm_invariant ca sa cb sb x1 y1 z1 ha hb
  have hn2 := so3_two_angle_norm_invariant ca sa cb sb x2 y2 z2 ha hb
  simp only [rotSO3] at hi hn1 hn2 ⊢
  grind

theorem rotVec_identity (x y z : Rat) : rotVec 1 0 x y z = (x, y, z) := by
  simp [rotVec]; grind

theorem rotVec_scale (c s t x y z : Rat) :
    rotVec c s (t*x) (t*y) (t*z) =
      (t * (rotVec c s x y z).1, t * (rotVec c s x y z).2.1, t * z) := by
  simp [rotVec]; grind

theorem so3_two_angle_identity (x y z : Rat) :
    rotSO3 1 0 1 0 x y z = (x, y, z) := by
  simp [rotSO3, Holo.rot]; grind

theorem so3_two_angle_scale (ca sa cb sb t x y z : Rat) :
    rotSO3 ca sa cb sb (t*x) (t*y) (t*z) =
      (t * (rotSO3 ca sa cb sb x y z).1,
       t * (rotSO3 ca sa cb sb x y z).2.1,
       t * (rotSO3 ca sa cb sb x y z).2.2) := by
  simp [rotSO3, Holo.rot]; grind

end Neuralese.UCB
