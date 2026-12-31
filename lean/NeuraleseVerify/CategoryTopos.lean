import NeuraleseVerify.Basic

/-!
# Category-Topos-Neuralese — Grothendieck presheaf topos on a 5-world causal site

We mechanise `grothendieck_heyting_topos.rs`:
* 9 upward-closed truth sieves `Ω` on the 5-world causal fork-join site;
* exhaustive 729/729 Heyting exponential adjunction;
* 7 witnesses of excluded-middle failure;
* Glivenko double-negation `¬¬(S ∪ ¬S) = ⊤` and Lawvere–Tierney axioms;
plus a dimension-free proof of the Heyting adjunction for upward-closed
predicates on any preorder.
-/

namespace Neuralese.Topos

def leqB (u v : Nat) : Bool :=
  (u == v) ||
  (u == 0 && (v == 1 || v == 2 || v == 3 || v == 4)) ||
  (u == 1 && v == 3) ||
  (u == 2 && (v == 3 || v == 4))

def bit (m u : Nat) : Bool := ((m / 2^u) % 2) == 1

def isSieveB (m : Nat) : Bool :=
  (List.range 5).all (fun u =>
    (List.range 5).all (fun v => !(bit m u) || !(leqB u v) || bit m v))

def sieves : List Nat := (List.range 32).filter isSieveB

def impBit (a b u : Nat) : Bool :=
  (List.range 5).all (fun v => !(leqB u v) || !(bit a v) || bit b v)

def imp (a b : Nat) : Nat :=
  (List.range 5).foldl (fun acc u => if impBit a b u then acc + 2^u else acc) 0

def neg (a : Nat) : Nat := imp a 0
def j (a : Nat) : Nat := neg (neg a)
def top : Nat := 31
def subsetB (a b : Nat) : Bool := (a &&& b) == a

/-- `|Ω| = 9` truth sieves on the 5-world causal Kripke–Grothendieck site. -/
theorem omega_card : sieves.length = 9 := by decide +kernel

theorem sieves_eq : sieves = [0, 8, 10, 16, 24, 26, 28, 30, 31] := by decide +kernel

/-- All 729 triples of sieves satisfy the Heyting exponential adjunction
`(S₁ ∩ S₂ ⊆ S₃) ↔ (S₁ ⊆ (S₂ ⇒ S₃))`. -/
theorem heyting_adjunction_729 :
    (sieves.all (fun a => sieves.all (fun b => sieves.all (fun c =>
      subsetB (a &&& b) c == subsetB a (imp b c))))) = true := by
  decide +kernel

/-- Three sieves per dimension, so the exhaustive check covers 9³ = 729 triples. -/
theorem heyting_triples_checked : sieves.length ^ 3 = 729 := by decide +kernel

/-- Exactly 7 sieves witness failure of classical excluded middle. -/
theorem excluded_middle_failures :
    (sieves.filter (fun s => (s ||| neg s) != top)).length = 7 := by
  decide +kernel

/-- Glivenko's double-negation theorem holds for every sieve: `¬¬(S ∪ ¬S) = ⊤`. -/
theorem glivenko_double_negation :
    (sieves.all (fun s => j (s ||| neg s) == top)) = true := by
  decide +kernel

/-- Lawvere–Tierney closure axioms for `j = ¬¬` on every sieve:
top, idempotence, meet preservation, and monotonicity. -/
theorem lawvere_tierney_meet :
    (sieves.all (fun a => sieves.all (fun b =>
      j (a &&& b) == (j a &&& j b)))) = true := by
  decide +kernel

theorem lawvere_tierney_axioms :
    (j top == top) &&
    (sieves.all (fun a => j (j a) == j a)) &&
    (sieves.all (fun a => sieves.all (fun b =>
      j (a &&& b) == (j a &&& j b)))) &&
    (sieves.all (fun a => sieves.all (fun b =>
      (!subsetB a b) || subsetB (j a) (j b)))) = true := by
  decide +kernel

/-- Exactly two sieves (`⊥ = 0` and `⊤ = 31`) satisfy classical excluded middle;
the other 7 are genuine intuitionistic truth values. -/
theorem boolean_core_em :
    (sieves.filter (fun s => (s ||| neg s) == top)).length = 2 := by
  decide +kernel

/-- Dimension-free Heyting exponential adjunction for upward-closed predicates
on any preorder. -/
theorem heyting_adjunction_general {α : Type} (le : α → α → Prop)
    (refl : ∀ x, le x x)
    (S1 S2 S3 : α → Prop)
    (up1 : ∀ {u v}, le u v → S1 u → S1 v) :
    (∀ u, S1 u → S2 u → S3 u) ↔
      (∀ u, S1 u → ∀ v, le u v → S2 v → S3 v) := by
  constructor
  · intro h u hu v huv hv
    exact h v (up1 huv hu) hv
  · intro h u hu hu2
    exact h u hu u (refl u) hu2

/-- Dimension-free Sierpiński-style Glivenko for upward-closed predicates:
the double negation of `S ∪ ¬S` is the top sieve. -/
theorem glivenko_general {α : Type} (le : α → α → Prop) (refl : ∀ x, le x x)
    (S : α → Prop) (_upS : ∀ {u v}, le u v → S u → S v) :
    ∀ u, ¬ (∀ v, le u v → ¬ (S v ∨ (∀ w, le v w → ¬ S w))) := by
  intro u h
  have hnotS : ¬ S u := fun hu => h u (refl u) (Or.inl hu)
  have hneg : ∀ w, le u w → ¬ S w := by
    intro w huw hw
    exact h w huw (Or.inl hw)
  exact h u (refl u) (Or.inr hneg)

end Neuralese.Topos
