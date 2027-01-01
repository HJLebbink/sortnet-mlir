import SortnetProofs.Parts

/-!
From rows of zeros and ones to every input: a network that passes a check sorts, or merges, every
array of any type whose minimum and maximum follow a rank.
-/

namespace Sortnet

/-- The minimum and the maximum of a type follow a rank: each picks one of the two values, by the
rank. -/
structure Ranked {α : Type u} (mn mx : α → α → α) where
  rank : α → Int
  mn_rank : ∀ a b, rank (mn a b) = min (rank a) (rank b)
  mx_rank : ∀ a b, rank (mx a b) = max (rank a) (rank b)
  picks : ∀ a b, (mn a b = a ∧ mx a b = b) ∨ (mn a b = b ∧ mx a b = a)

/-! ### The checks -/

/-- A row in order holds ones at the wires alone. -/
theorem orderedRows_inside : ∀ {wires : List Nat} {row w : Nat}, row ∈ orderedRows wires → row.testBit w = true → w ∈ wires
  | [], row, w, h, one => by simp [orderedRows] at h; subst h; simp at one
  | v :: wires, row, w, h, one => by
    rcases List.mem_cons.mp h with rfl | h
    · have e : 2 ^ v ||| (orderedRows wires).headD 0 = ones (v :: wires) := by rw [headD_orderedRows]; rfl
      rw [e, testBit_ones] at one
      exact of_decide_eq_true one
    · exact List.mem_cons_of_mem _ (orderedRows_inside h one)

/-- In a row in order, every wire behind a one holds a one. -/
theorem orderedRows_rise : ∀ {wires : List Nat} {row : Nat}, wires.Nodup → row ∈ orderedRows wires →
    wires.Pairwise fun v w => row.testBit v = true → row.testBit w = true
  | [], _, _, _ => .nil
  | v :: wires, row, apart, h => by
    obtain ⟨out, apart⟩ := List.nodup_cons.mp apart
    rcases List.mem_cons.mp h with rfl | h
    · have e : 2 ^ v ||| (orderedRows wires).headD 0 = ones (v :: wires) := by rw [headD_orderedRows]; rfl
      rw [e, List.pairwise_iff_getElem]
      intro i j hi hj _ _
      rw [testBit_ones]
      exact decide_eq_true (List.getElem_mem hj)
    · exact .cons (fun w _ one => absurd (orderedRows_inside h one) out) (orderedRows_rise apart h)

/-- One group holds every wire below `n`, and each row of the group keeps the promise `Leads top`. A
selection of `k` wires has forgotten every wire behind the first `k`. -/
def keepsPromise (n : Nat) (top : Option Nat) (groups : List Group) : Bool :=
  match groups, top with
  | [g], none =>
    let places := (List.range n).map (g.wires.idxOf ·)
    let ordered : Rows := (orderedRows places).foldl (·.insert ·) ∅
    (List.range n).all (g.wires.contains ·) && decide places.Nodup && g.rows.toList.all (ordered.contains ·)
  | [g], some k =>
    -- The last bit of a row says that a forgotten wire holds a one. Then every wire needs a one.
    (List.range n).all (fun w => if w < k then g.wires.contains w else g.gone.contains w) &&
      g.rows.toList.all fun row => decide (row < 2 ^ g.wires.length) || row == 2 ^ (g.wires.length + 1) - 1
  | _, _ => false

theorem mem_of_insertAll {v : Nat} : ∀ (l : List Nat) (out : Rows), v ∈ l.foldl (·.insert ·) out → v ∈ out ∨ v ∈ l
  | [], _, h => .inl h
  | x :: l, out, h => by
    rcases mem_of_insertAll l _ h with h | h
    · rcases Std.HashSet.mem_insert.mp h with e | h
      · exact .inr (by simp [eq_of_beq e])
      · exact .inl h
    · exact .inr (List.mem_cons_of_mem _ h)

theorem keepsPromise_leads {n : Nat} {top : Option Nat} {groups : List Group} (h : keepsPromise n top groups = true) {row : Nat}
    (hs : ∀ g ∈ groups, g.Covers row) {i j : Nat} (leads : Leads top i j) (hi : i < n) (hj : j < n) (one : row.testBit i = true) :
    row.testBit j = true := by
  -- The number of a wire in the group.
  have at_ : ∀ {g : Group} {w : Nat}, w ∈ g.wires → (view g.wires g.gone row).testBit (g.wires.idxOf w) = row.testBit w := by
    intro g w hw
    have less := List.idxOf_lt_length_of_mem hw
    rw [testBit_view, ite_eq_left less, getD_at less, List.getElem_idxOf]
  match groups, top, h with
  | [g], none, h =>
    simp only [keepsPromise, Bool.and_eq_true, decide_eq_true_eq] at h
    obtain ⟨⟨all, apart⟩, rows⟩ := h
    have wire : ∀ w < n, w ∈ g.wires := fun w hw => by simpa using List.all_eq_true.mp all w (List.mem_range.mpr hw)
    have own := List.all_eq_true.mp rows _ (Std.HashSet.mem_toList.mpr (hs g (List.mem_singleton.mpr rfl)))
    have own := (mem_of_insertAll _ ∅ (Std.HashSet.mem_iff_contains.mpr own)).resolve_left (by simp)
    have rise := List.pairwise_iff_getElem.mp (orderedRows_rise apart own)
    rcases Nat.eq_or_lt_of_le (show i ≤ j from leads) with rfl | less
    · exact one
    · have := rise i j (by simpa using hi) (by simpa using hj) less
      simp only [List.getElem_map, List.getElem_range, at_ (wire i hi), at_ (wire j hj)] at this
      exact this one
  | [g], some k, h =>
    simp only [keepsPromise, Bool.and_eq_true] at h
    obtain ⟨all, rows⟩ := h
    obtain ⟨hj', hi'⟩ := leads
    have own := List.all_eq_true.mp rows _ (Std.HashSet.mem_toList.mpr (hs g (List.mem_singleton.mpr rfl)))
    have kept : j ∈ g.wires := by simpa [hj'] using List.all_eq_true.mp all j (List.mem_range.mpr hj)
    have gone : i ∈ g.gone := by simpa [Nat.not_lt.mpr hi'] using List.all_eq_true.mp all i (List.mem_range.mpr hi)
    have flag : (view g.wires g.gone row).testBit g.wires.length = true := by
      rw [testBit_view, ite_eq_right (Nat.lt_irrefl _)]
      simp only [decide_true, Bool.true_and]
      exact List.any_eq_true.mpr ⟨i, gone, one⟩
    simp only [Bool.or_eq_true, decide_eq_true_eq, beq_iff_eq] at own
    rcases own with small | full
    · rw [Nat.testBit_lt_two_pow small] at flag; cases flag
    · have less := List.idxOf_lt_length_of_mem kept
      rw [← at_ kept, full, Nat.testBit_two_pow_sub_one]
      exact decide_eq_true (by omega)

/-- A group for each wire below `n`, which holds a zero or a one. -/
def single (k : Nat) : Group := { wires := [k], rows := (∅ : Rows).insert 0 |>.insert 1 }

theorem single_covers (k row : Nat) : (single k).Covers row := by
  simp only [Group.Covers, single, Std.HashSet.mem_insert, beq_iff_eq]
  have : view [k] [] row = (row.testBit k).toNat := by
    apply Nat.eq_of_testBit_eq; intro p
    rw [testBit_view]
    cases p with
    | zero => cases h : row.testBit k <;> simp [h]
    | succ p => cases h : row.testBit k <;> simp [Nat.testBit_succ]
  rw [this]
  cases row.testBit k <;> simp

/-- A group for the wires of a part that arrive in order. -/
def inOrderGroup (part : List Nat) : Group := { wires := part, rows := (orderedRows (List.range part.length)).foldl (·.insert ·) ∅ }

/-- The groups before the first compare: a group for each part, and a group for each wire of no part. -/
def starts (n : Nat) (parts : List (List Nat)) : List Group :=
  parts.map inOrderGroup ++ ((List.range n).filter fun k => parts.all (!·.contains k)).map single

theorem starts_covers {n : Nat} {parts : List (List Nat)} (own : parts.all (·.all (· < n)) = true) {x : Nat → Bool}
    (h : Arrives parts x) : ∀ g ∈ starts n parts, g.Covers (rowOf x n) := by
  intro g hg
  rcases List.mem_append.mp hg with hg | hg
  · obtain ⟨part, hp, rfl⟩ := List.mem_map.mp hg
    simp only [Group.Covers, inOrderGroup]
    refine mem_insertAll _ _ (.inr (mem_orderedRows (fun w hw => ?_) ?_))
    · apply List.mem_range.mpr
      apply Classical.byContradiction; intro out
      rw [testBit_view, ite_eq_right out] at hw
      simp at hw
    · refine List.pairwise_lt_range.imp_of_mem fun {i j} hi hj less => ?_
      have hi := List.mem_range.mp hi
      have hj := List.mem_range.mp hj
      have below := of_decide_eq_true (List.all_eq_true.mp (List.all_eq_true.mp own part hp) _ (List.getElem_mem hj))
      rw [testBit_view, testBit_view, ite_eq_left hi, ite_eq_left hj, getD_at hi, getD_at hj, testBit_rowOf, testBit_rowOf]
      simp only [Bool.and_eq_true, decide_eq_true_eq]
      exact fun a => ⟨below, List.pairwise_iff_getElem.mp (h part hp) i j hi hj less a.2⟩
  · obtain ⟨k, _, rfl⟩ := List.mem_map.mp hg
    exact single_covers k _

/-- The check that the blocks keep the promise `Leads top` on `n` wires, where the wires of each part
arrive in order. -/
def sorts (n : Nat) (top : Option Nat) (parts : List (List Nat)) (blocks : List Block) : Bool :=
  parts.all (·.all (· < n)) && within n (comparesOf blocks) &&
  match runBlocks (starts n parts) blocks with
  | some groups => keepsPromise n top groups
  | none => false

/-! ### No value is lost -/

theorem step_perm {α : Type u} {mn mx : α → α → α} (o : Ranked mn mx) {n : Nat} {c : Compare}
    (hne : c.1 ≠ c.2) (h1 : c.1 < n) (h2 : c.2 < n) (x : Nat → α) :
    ((List.range n).map (step mn mx c x)).Perm ((List.range n).map x) := by
  -- Either the compare changes nothing, or the compare exchanges two wires.
  rcases o.picks (x c.1) (x c.2) with ⟨a, b⟩ | ⟨a, b⟩
  · have : step mn mx c x = x := by
      funext k; simp only [step, a, b]; split
      · rename_i e; rw [e]
      · split
        · rename_i e; rw [e]
        · rfl
    rw [this]
  · let swap : Nat → Nat := fun k => if k = c.1 then c.2 else if k = c.2 then c.1 else k
    have e : step mn mx c x = fun k => x (swap k) := by
      funext k; simp only [step, a, b, swap]; split
      · rfl
      · split <;> rfl
    have inv : ∀ k, swap (swap k) = k := by
      intro k; simp only [swap]; repeat' split
      all_goals first | rfl | omega
    have lt : ∀ k, k < n → swap k < n := by
      intro k hk; simp only [swap]; repeat' split
      all_goals omega
    have p : ((List.range n).map swap).Perm (List.range n) := by
      apply (List.perm_ext_iff_of_nodup ?_ List.nodup_range).mpr
      · intro k
        simp only [List.mem_map, List.mem_range]
        constructor
        · rintro ⟨i, hi, rfl⟩; exact lt i hi
        · intro hk; exact ⟨swap k, lt k hk, inv k⟩
      · rw [List.nodup_iff_pairwise_ne, List.pairwise_map]
        apply List.Pairwise.imp _ (List.nodup_iff_pairwise_ne.mp List.nodup_range)
        intro i j hij he
        apply hij
        rw [← inv i, ← inv j, he]
    rw [e, show (fun k => x (swap k)) = x ∘ swap from rfl, ← List.map_map]
    exact p.map x

theorem run_perm {α : Type u} {mn mx : α → α → α} (o : Ranked mn mx) {n : Nat} : ∀ {cs : List Compare},
    within n cs = true → ∀ x : Nat → α, ((List.range n).map (run mn mx cs x)).Perm ((List.range n).map x)
  | [], _, _ => List.Perm.refl _
  | c :: cs, h, x => by
    simp only [within, List.all_cons, Bool.and_eq_true, bne_iff_ne, decide_eq_true_eq] at h
    rw [run_cons]
    exact (run_perm o h.2 _).trans (step_perm o h.1.1.1 h.1.1.2 h.1.2 x)

/-! ### The theorems -/

/-- A network that passes `sorts` keeps the promise for zeros and ones. -/
theorem sorts_sorted {n : Nat} {top : Option Nat} {parts : List (List Nat)} {blocks : List Block} (h : sorts n top parts blocks = true) :
    Sorted n top parts (comparesOf blocks) := by
  simp only [sorts, Bool.and_eq_true] at h
  obtain ⟨⟨inside, own⟩, h⟩ := h
  split at h
  · rename_i groups hr
    intro x arrives i j leads hi hj one
    have differ : ∀ c ∈ comparesOf blocks, c.1 ≠ c.2 := by
      intro c hc
      have := List.all_eq_true.mp own c hc
      simp only [Bool.and_eq_true, bne_iff_ne] at this
      exact this.1.1
    have value : ∀ k < n, (exchanges (comparesOf blocks) (rowOf x n)).testBit k = run (· && ·) (· || ·) (comparesOf blocks) x k := by
      intro k hk
      rw [testBit_exchanges differ]
      exact run_agree own (fun k hk => by simp [testBit_rowOf, hk]) k hk
    rw [← value j hj]
    exact keepsPromise_leads h (runBlocks_covers hr (starts_covers inside arrives)) leads hi hj (by rw [value i hi]; exact one)
  · cases h

/-- The network behind blocks, with the proof that the network keeps the promise, or nothing where the
check says no. -/
def sorterOf (n : Nat) (top : Option Nat) (parts : List (List Nat)) (blocks : List Block) : Option Sorter :=
  if h : sorts n top parts blocks = true then
    some ⟨n, top, parts, comparesOf blocks, by simp only [sorts, Bool.and_eq_true] at h; exact h.1.2, sorts_sorted h⟩
  else none

/-- The values on the wires of each part rise. -/
def Rises {α : Type u} (rank : α → Int) (parts : List (List Nat)) (x : Nat → α) : Prop :=
  ∀ part ∈ parts, part.Pairwise fun v w => rank (x v) ≤ rank (x w)

/-- A network that keeps the promise for zeros and ones keeps the promise for every input. -/
theorem Sorted.rises {n : Nat} {top : Option Nat} {parts : List (List Nat)} {cs : List Compare} (h : Sorted n top parts cs) {α : Type u} {mn mx : α → α → α}
    (o : Ranked mn mx) (x : Nat → α) (arrives : Rises o.rank parts x) {i j : Nat} (leads : Leads top i j) (hi : i < n) (hj : j < n) :
    o.rank (run mn mx cs x i) ≤ o.rank (run mn mx cs x j) := by
  -- Every threshold turns the values into zeros and ones, and the network respects the threshold.
  generalize ht : o.rank (run mn mx cs x i) = t
  have hmn : ∀ a b, decide (t ≤ o.rank (mn a b)) = (decide (t ≤ o.rank a) && decide (t ≤ o.rank b)) := by
    intro a b; rw [o.mn_rank, ← Bool.decide_and]; congr 1; apply propext; omega
  have hmx : ∀ a b, decide (t ≤ o.rank (mx a b)) = (decide (t ≤ o.rank a) || decide (t ≤ o.rank b)) := by
    intro a b; rw [o.mx_rank, ← Bool.decide_or]; congr 1; apply propext; omega
  have row := congrFun (run_map mn mx (fun a => decide (t ≤ o.rank a)) hmn hmx cs x)
  have := h (fun k => decide (t ≤ o.rank (x k)))
    (fun part hp => (arrives part hp).imp fun {v w} le hv => by simp only [decide_eq_true_eq] at hv ⊢; omega)
    i j leads hi hj (by rw [← row i]; simp [ht])
  rw [← row j] at this
  simpa using this

/-- A network with a proof keeps the promise for every input, and keeps every value. -/
theorem Sorter.sound (sorter : Sorter) {α : Type u} {mn mx : α → α → α} (o : Ranked mn mx) (x : Nat → α)
    (arrives : Rises o.rank sorter.parts x) :
    (∀ i j, Leads sorter.top i j → i < sorter.count → j < sorter.count → o.rank (run mn mx sorter.compares x i) ≤ o.rank (run mn mx sorter.compares x j))
    ∧ ((List.range sorter.count).map (run mn mx sorter.compares x)).Perm ((List.range sorter.count).map x) :=
  ⟨fun _ _ leads hi hj => sorter.sorted.rises o x arrives leads hi hj, run_perm o sorter.own x⟩

end Sortnet
#print axioms Sortnet.Sorter.sound
