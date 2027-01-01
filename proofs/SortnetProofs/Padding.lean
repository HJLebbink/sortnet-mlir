import SortnetProofs.Sorts

/-!
A function for arrays of any length runs the network of the longest array. The wires without a key hold a
filler: the last value of the order in a sort, and the first value of the order in a selection. The answer
is then right for the keys alone.
-/

namespace Sortnet

/-- The first `n` positions and the next `p` positions. -/
theorem range_split (n p : Nat) (f : Nat → Nat) : (List.range (n + p)).map f = (List.range n).map f ++ (List.range p).map fun k => f (n + k) := by
  rw [List.range_add, List.map_append, List.map_map]; rfl

/-- The values without the fillers keep the promise of the network for the keys. `last` holds the values on
the wires after the network. -/
theorem without_filler {n p : Nat} {top : Option Nat} {rank : Nat → Int} {last : Nat → Nat} {keys : List Nat} {filler : Nat}
    (keep : ((List.range (n + p)).map last).Perm (keys ++ List.replicate p filler))
    (rise : ∀ i j, Leads top i j → i < n + p → j < n + p → rank (last i) ≤ rank (last j))
    (far : ∀ v ∈ keys, if top.isSome then rank filler ≤ rank v else rank v ≤ rank filler)
    (same : ∀ v ∈ keys, rank v = rank filler → v = filler) (few : top.getD n ≤ n) :
    ∃ out : Nat → Nat, (∀ k < top.getD n, out k = last k) ∧ (∀ i j, Leads top i j → i < n → j < n → rank (out i) ≤ rank (out j)) ∧
      ((List.range n).map out).Perm keys := by
  have enough : p ≤ ((List.range (n + p)).map last).count filler := by
    rw [keep.count_eq, List.count_append, List.count_replicate_self]; omega
  -- A value that is no filler is a key.
  have key : ∀ k < n + p, last k ≠ filler → last k ∈ keys := by
    intro k hk ne
    have := keep.mem_iff.mp (List.mem_map_of_mem (f := last) (List.mem_range.mpr hk))
    rcases List.mem_append.mp this with h | h
    · exact h
    · exact absurd (List.eq_of_mem_replicate h) ne
  match top with
  | none =>
    simp only [Option.isSome_none, Bool.false_eq_true, ite_false] at far
    -- The last `p` wires hold the fillers: a key there would leave too few places for the fillers.
    have all : ∀ i < p, last (n + i) = filler := by
      intro i hi
      apply Classical.byContradiction; intro ne
      have own := key (n + i) (by omega) ne
      have less : rank (last (n + i)) < rank filler := by
        have := far _ own
        have : rank (last (n + i)) ≠ rank filler := fun e => ne (same _ own e)
        omega
      have e : n + p = (n + i + 1) + (p - i - 1) := by omega
      rw [e, range_split, List.count_append] at enough
      have zero : ((List.range (n + i + 1)).map last).count filler = 0 := by
        apply List.count_eq_zero.mpr; intro h
        obtain ⟨j, hj, eq⟩ := List.mem_map.mp h
        have := rise j (n + i) (show j ≤ n + i by have := List.mem_range.mp hj; omega) (by have := List.mem_range.mp hj; omega) (by omega)
        rw [eq] at this; omega
      have most := List.count_le_length (a := filler) (l := (List.range (p - i - 1)).map fun k => last (n + i + 1 + k))
      rw [List.length_map, List.length_range] at most
      omega
    refine ⟨last, fun _ _ => rfl, fun i j leads hi hj => rise i j leads (by omega) (by omega), ?_⟩
    rw [range_split] at keep
    have fillers : ((List.range p).map fun k => last (n + k)) = List.replicate p filler := by
      apply List.eq_replicate_iff.mpr
      refine ⟨by simp, fun v hv => ?_⟩
      obtain ⟨i, hi, rfl⟩ := List.mem_map.mp hv
      exact all i (List.mem_range.mp hi)
    rw [fillers] at keep
    exact (List.perm_append_right_iff _).mp keep
  | some k =>
    simp only [Option.isSome_some, ite_true, Option.getD_some] at far few ⊢
    have e : n + p = k + (n + p - k) := by omega
    rw [e, range_split] at keep enough
    -- The wires that the answer leaves out hold all fillers.
    have rest : p ≤ ((List.range (n + p - k)).map fun i => last (k + i)).count filler := by
      by_cases some_ : ∃ i < n + p - k, last (k + i) ≠ filler
      · obtain ⟨i, hi, ne⟩ := some_
        have own := key (k + i) (by omega) ne
        have less : rank filler < rank (last (k + i)) := by
          have := far _ own
          have : rank (last (k + i)) ≠ rank filler := fun e => ne (same _ own e)
          omega
        have zero : ((List.range k).map last).count filler = 0 := by
          apply List.count_eq_zero.mpr; intro h
          obtain ⟨j, hj, eq⟩ := List.mem_map.mp h
          have hj := List.mem_range.mp hj
          have := rise (k + i) j ⟨hj, by omega⟩ (by omega) (by omega)
          rw [eq] at this; omega
        rw [List.count_append, zero] at enough
        omega
      · have all : ((List.range (n + p - k)).map fun i => last (k + i)) = List.replicate (n + p - k) filler := by
          apply List.eq_replicate_iff.mpr
          refine ⟨by simp, fun v hv => ?_⟩
          obtain ⟨i, hi, rfl⟩ := List.mem_map.mp hv
          exact Classical.byContradiction fun ne => some_ ⟨i, List.mem_range.mp hi, ne⟩
        rw [all, List.count_replicate_self]; omega
    obtain ⟨others, perm⟩ := (List.replicate_sublist_iff.mpr rest).exists_perm_append
    have size : others.length = n - k := by
      have := perm.length_eq
      simp only [List.length_map, List.length_range, List.length_append, List.length_replicate] at this
      omega
    have whole : (List.range n).map (fun i => if i < k then last i else others.getD (i - k) 0) = (List.range k).map last ++ others := by
      have e : n = k + (n - k) := by omega
      rw [e, range_split]
      congr 1
      · exact List.map_congr_left fun i hi => by simp [List.mem_range.mp hi]
      · apply List.ext_getElem?
        intro i
        by_cases hi : i < n - k
        · have : i < others.length := by omega
          have behind : ¬ k + i < k := by omega
          simp [hi, this, behind]
        · have h1 : others.length ≤ i := by omega
          simp [hi, h1]
    refine ⟨fun i => if i < k then last i else others.getD (i - k) 0, fun i hi => by simp [hi], fun i j leads hi hj => ?_, ?_⟩
    · obtain ⟨hj', hi'⟩ := leads
      have out : i - k < others.length := by omega
      have member : others.getD (i - k) 0 ∈ (List.range (n + p - k)).map fun i => last (k + i) :=
        perm.mem_iff.mpr (List.mem_append_right _ (getD_mem out))
      obtain ⟨x, hx, eq⟩ := List.mem_map.mp member
      have hx := List.mem_range.mp hx
      simp only [hj', Nat.not_lt.mpr hi', ite_true, ite_false]
      rw [← eq]
      exact rise (k + x) j ⟨hj', by omega⟩ (by omega) (by omega)
    · rw [whole]
      refine (List.perm_append_right_iff (List.replicate p filler)).mp ?_
      refine .trans ?_ keep
      rw [List.append_assoc]
      exact (List.perm_append_comm.trans perm.symm).append_left _

end Sortnet
#print axioms Sortnet.without_filler
