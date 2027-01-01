import SortnetProofs.Network

/-!
A network that sorts, as a part of a larger network. A sort of a matrix sorts every column with one
network, so the network needs one proof, and each column uses the proof with other names for the wires.
-/

namespace Sortnet

/-- Every compare names two different wires below `n`. -/
def within (n : Nat) (cs : List Compare) : Bool := cs.all fun c => c.1 != c.2 && c.1 < n && c.2 < n

/-- The bits of a row follow the network. -/
theorem testBit_exchanges : ∀ {cs : List Compare}, (∀ c ∈ cs, c.1 ≠ c.2) → ∀ row,
    (exchanges cs row).testBit = run (· && ·) (· || ·) cs row.testBit
  | [], _, _ => rfl
  | c :: cs, h, row => by
    show (exchanges cs (exchange c row)).testBit = _
    rw [testBit_exchanges (fun c hc => h c (by simp [hc])), run_cons]
    congr 1
    funext k
    exact testBit_exchange (h c (by simp)) row k

theorem step_agree {α : Type u} {mn mx : α → α → α} {n : Nat} {c : Compare} (h : within n [c] = true) {x y : Nat → α}
    (e : ∀ k < n, x k = y k) : ∀ k < n, step mn mx c x k = step mn mx c y k := by
  simp only [within, List.all_cons, List.all_nil, Bool.and_true, Bool.and_eq_true, bne_iff_ne, decide_eq_true_eq] at h
  intro k hk
  simp only [step, e k hk, e _ h.1.2, e _ h.2]

theorem run_agree {α : Type u} {mn mx : α → α → α} {n : Nat} : ∀ {cs : List Compare}, within n cs = true →
    ∀ {x y : Nat → α}, (∀ k < n, x k = y k) → ∀ k < n, run mn mx cs x k = run mn mx cs y k
  | [], _, _, _, e => e
  | c :: cs, h, x, y, e => by
    simp only [within, List.all_cons, Bool.and_eq_true] at h
    rw [run_cons, run_cons]
    exact run_agree h.2 (step_agree (by simpa [within] using h.1) e)

/-! ### A network with a proof -/

/-- The wires of each part arrive in order: where a wire holds a one, every later wire of the part does. -/
def Arrives (parts : List (List Nat)) (x : Nat → Bool) : Prop :=
  ∀ part ∈ parts, part.Pairwise fun v w => x v = true → x w = true

/-- Whether the wire `j` must end with a value that is not below the value of the wire `i`. With `none`,
the network puts all wires in order, so every later wire must. With `some k`, the network selects: each of
the first `k` wires must, for every wire `i` behind the first `k`. The first `k` wires then hold the `k`
highest values, in any order. -/
def Leads (top : Option Nat) (i j : Nat) : Prop :=
  match top with
  | none => i ≤ j
  | some k => j < k ∧ k ≤ i

/-- The network keeps the promise `Leads top` on `n` wires of zeros and ones, where the wires of each part
of `parts` arrive in order. A sort has no parts, and a merge has two. -/
def Sorted (n : Nat) (top : Option Nat) (parts : List (List Nat)) (cs : List Compare) : Prop :=
  ∀ (x : Nat → Bool), Arrives parts x → ∀ (i j : Nat), Leads top i j → i < n → j < n →
    run (· && ·) (· || ·) cs x i = true → run (· && ·) (· || ·) cs x j = true

/-- A network with the proof that the network keeps the promise. -/
structure Sorter where
  count : Nat
  /-- How many wires take the highest values, where the network selects. -/
  top : Option Nat
  /-- The wires that must arrive in order. -/
  parts : List (List Nat)
  compares : List Compare
  own : within count compares = true
  sorted : Sorted count top parts compares

/-- The compares, where the wire `k` has the name `places[k]`. -/
def renamed (places : List Nat) (cs : List Compare) : List Compare := cs.map fun c => (places.getD c.1 0, places.getD c.2 0)

theorem getD_at {places : List Nat} {k : Nat} (h : k < places.length) : places.getD k 0 = places[k] := by
  rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem h]; rfl

theorem getD_inj {places : List Nat} (apart : places.Nodup) {i j : Nat} (hi : i < places.length) (hj : j < places.length) :
    places.getD i 0 = places.getD j 0 ↔ i = j := by
  rw [getD_at hi, getD_at hj]
  exact apart.getElem_inj

/-- Other names for the wires change no value. -/
theorem run_renamed {α : Type u} {mn mx : α → α → α} {places : List Nat} (apart : places.Nodup) :
    ∀ {cs : List Compare}, within places.length cs = true → ∀ (x : Nat → α), ∀ k < places.length,
    run mn mx (renamed places cs) x (places.getD k 0) = run mn mx cs (fun k => x (places.getD k 0)) k
  | [], _, _, _, _ => rfl
  | c :: cs, h, x, k, hk => by
    simp only [within, List.all_cons, Bool.and_eq_true, bne_iff_ne, decide_eq_true_eq] at h
    show run mn mx (renamed places cs) (step mn mx (places.getD c.1 0, places.getD c.2 0) x) (places.getD k 0) = _
    rw [run_renamed apart h.2 _ k hk, run_cons]
    refine run_agree h.2 (fun i hi => ?_) k hk
    simp only [step, getD_inj apart hi h.1.1.2, getD_inj apart hi h.1.2]

/-- A wire that no compare names keeps the value. -/
theorem run_apart {α : Type u} {mn mx : α → α → α} {k : Nat} : ∀ {cs : List Compare}, (∀ c ∈ cs, c.1 ≠ k ∧ c.2 ≠ k) → ∀ x : Nat → α, run mn mx cs x k = x k
  | [], _, _ => rfl
  | c :: cs, h, x => by
    have own := h c List.mem_cons_self
    rw [run_cons, run_apart (fun c hc => h c (List.mem_cons_of_mem _ hc))]
    simp only [step, ite_eq_right (Ne.symm own.1), ite_eq_right (Ne.symm own.2)]

theorem getD_mem {places : List Nat} {k : Nat} (h : k < places.length) : places.getD k 0 ∈ places := by
  rw [getD_at h]; exact List.getElem_mem h

theorem within_apart {n : Nat} {cs : List Compare} (own : within n cs = true) : ∀ c ∈ cs, c.1 ≠ c.2 ∧ c.1 < n ∧ c.2 < n := by
  intro c hc
  have := List.all_eq_true.mp own c hc
  simp only [Bool.and_eq_true, bne_iff_ne, decide_eq_true_eq] at this
  exact ⟨this.1.1, this.1.2, this.2⟩

theorem renamed_apart {places : List Nat} (apart : places.Nodup) {cs : List Compare} (own : within places.length cs = true) :
    ∀ c ∈ renamed places cs, c.1 ≠ c.2 ∧ c.1 ∈ places ∧ c.2 ∈ places := by
  intro c hc
  obtain ⟨d, hd, rfl⟩ := List.mem_map.mp hc
  obtain ⟨h, h1, h2⟩ := within_apart own d hd
  exact ⟨fun e => h ((getD_inj apart h1 h2).mp e), getD_mem h1, getD_mem h2⟩

/-- A wire outside `places` keeps the value. -/
theorem testBit_outside {places : List Nat} (apart : places.Nodup) {cs : List Compare} (own : within places.length cs = true) {w : Nat}
    (out : w ∉ places) (row : Nat) : (exchanges (renamed places cs) row).testBit w = row.testBit w := by
  have names := renamed_apart apart own
  rw [testBit_exchanges fun c hc => (names c hc).1]
  exact run_apart (k := w) (fun c hc => ⟨fun e => out (e ▸ (names c hc).2.1), fun e => out (e ▸ (names c hc).2.2)⟩) _

theorem any_congr {l : List Nat} {p q : Nat → Bool} (h : ∀ w ∈ l, p w = q w) : l.any p = l.any q := by
  induction l with
  | nil => rfl
  | cons w l ih => rw [List.any_cons, List.any_cons, h w List.mem_cons_self, ih fun v hv => h v (List.mem_cons_of_mem _ hv)]

/-- The row of a group follows the compares under the numbers of the group. -/
theorem view_exchanges {wires gone : List Nat} (apart : wires.Nodup) {cs : List Compare} (own : within wires.length cs = true)
    (live : ∀ w ∈ gone, w ∉ wires) (row : Nat) : view wires gone (exchanges (renamed wires cs) row) = exchanges cs (view wires gone row) := by
  have differ := within_apart own
  apply Nat.eq_of_testBit_eq; intro p
  rw [testBit_exchanges fun c hc => (differ c hc).1, testBit_view]
  split
  · rename_i hp
    rw [testBit_exchanges fun c hc => (renamed_apart apart own c hc).1, run_renamed apart own _ p hp]
    exact run_agree own (fun k hk => by rw [testBit_view, ite_eq_left hk]) p hp
  · rename_i hp
    rw [run_apart (fun c hc => ⟨by have := differ c hc; omega, by have := differ c hc; omega⟩), testBit_view, ite_eq_right hp]
    congr 1
    exact any_congr fun w hw => testBit_outside apart own (live w hw) row

/-- The rows of a network that sorts, under the numbers of the group: the ones stand on the last wires. -/
theorem Sorter.covers (sorter : Sorter) (free : sorter.parts = []) (whole : sorter.top = none) {places : List Nat} (length : sorter.count = places.length) (apart : places.Nodup)
    (row : Nat) : view places [] (exchanges (renamed places sorter.compares) row) ∈ orderedRows (List.range places.length) := by
  have own := sorter.own
  rw [length] at own
  rw [view_exchanges apart own (by simp)]
  have bit : ∀ p < places.length, (exchanges sorter.compares (view places [] row)).testBit p = run (· && ·) (· || ·) sorter.compares (view places [] row).testBit p := by
    intro p _; rw [testBit_exchanges fun c hc => (within_apart own c hc).1]
  apply mem_orderedRows
  · intro w hw
    apply List.mem_range.mpr
    apply Classical.byContradiction; intro out
    rw [testBit_exchanges fun c hc => (within_apart own c hc).1,
      run_apart (fun c hc => ⟨by have := within_apart own c hc; omega, by have := within_apart own c hc; omega⟩), testBit_view, ite_eq_right out] at hw
    simp at hw
  · refine List.pairwise_lt_range.imp_of_mem fun {i j} hi hj less h => ?_
    have hi := List.mem_range.mp hi
    have hj := List.mem_range.mp hj
    rw [bit i hi] at h
    rw [bit j hj]
    exact sorter.sorted _ (by simp [Arrives, free]) i j (by rw [whole]; exact Nat.le_of_lt less) (length ▸ hi) (length ▸ hj) h

/-! ### Blocks -/

/-- A step of a check. -/
inductive Block where
  /-- Joins the group of the wire `left` with the group of the wire `right`. `wires` names the wires of the
  joined group: the wires of the first group, and then the wires of the second group. The compares use the
  numbers of the joined group, and so does `drop`, the wires that the group forgets after the compares. A
  block with two wires of one group joins nothing. -/
  | join (left right : Nat) (wires : List Nat) (compares : List Compare) (drop : List Nat)
  /-- Runs a network that sorts every input, on the wires `places`. -/
  | sort (sorter : Sorter) (places : List Nat)

/-- The compares of a block. -/
def Block.compares : Block → List Compare
  | .join _ _ wires compares _ => renamed wires compares
  | .sort sorter places => renamed places sorter.compares

/-- A row of the first group of a join, where the first group has `m` wires and the second group `n`
wires: the last bit moves behind the wires of both groups. -/
def widened (m n row : Nat) : Nat := row % 2 ^ m ||| (row >>> m) <<< (m + n)

/-- The row of a joined group is the `or` of the rows of the two groups. -/
theorem view_append (a b goneA goneB : List Nat) (row : Nat) : view (a ++ b) (goneA ++ goneB) row =
    (widened a.length b.length (view a goneA row) ||| view b goneB row <<< a.length) := by
  apply Nat.eq_of_testBit_eq; intro p
  simp only [widened, Nat.testBit_or, Nat.testBit_mod_two_pow, Nat.testBit_shiftLeft, Nat.testBit_shiftRight, testBit_view, List.length_append, List.any_append,
    List.getD_eq_getElem?_getD, List.getElem?_append]
  by_cases h1 : p < a.length
  · have h2 : p < a.length + b.length := by omega
    have h3 : ¬ a.length + b.length ≤ p := by omega
    have h4 : ¬ a.length ≤ p := by omega
    simp [h1, h2, h3, h4]
  · by_cases h2 : p < a.length + b.length
    · have h3 : ¬ a.length + b.length ≤ p := by omega
      have h4 : a.length ≤ p := by omega
      have h5 : p - a.length < b.length := by omega
      simp [h1, h2, h3, h4, h5]
    · have h3 : a.length + b.length ≤ p := by omega
      have h4 : a.length ≤ p := by omega
      have h5 : ¬ p - a.length < b.length := by omega
      have h6 : ¬ a.length + (p - (a.length + b.length)) < a.length := by omega
      by_cases e : p = a.length + b.length
      · subst e
        have e1 : a.length + b.length - a.length = b.length := by omega
        have e2 : ¬ a.length + b.length < a.length := by omega
        simp [h4, e1, e2]
      · have e1 : ¬ p - a.length = b.length := by omega
        have e2 : ¬ p - (a.length + b.length) = 0 := by omega
        simp [h1, h2, h3, h4, h5, h6, e, e1, e2]

/-- The row of a group that forgets wires, from the row before. `keep` and `drop` are numbers of the group. -/
theorem view_view {wires gone keep drop : List Nat} (hk : ∀ p ∈ keep, p < wires.length) (hd : ∀ p ∈ drop, p < wires.length) (row : Nat) :
    view (keep.map (wires.getD · 0)) (gone ++ drop.map (wires.getD · 0)) row = view keep (wires.length :: drop) (view wires gone row) := by
  apply Nat.eq_of_testBit_eq; intro p
  rw [testBit_view, testBit_view, List.length_map]
  split
  · rename_i hp
    have own := getD_mem hp
    rw [testBit_view, ite_eq_left (hk _ own)]
    simp [List.getD_eq_getElem?_getD, hp]
  · congr 1
    rw [List.any_append, List.any_cons, testBit_view, ite_eq_right (Nat.lt_irrefl _), List.any_map]
    simp only [decide_true, Bool.true_and]
    congr 1
    exact any_congr fun w hw => by rw [testBit_view, ite_eq_left (hd w hw)]; rfl

/-- The groups after a block that joins, or nothing where the block names a wire of no group, names other
wires than the joined group holds, meets two groups that share a wire, or needs too many rows. -/
def runJoin (groups : List Group) (left right : Nat) (wires : List Nat) (compares : List Compare) (drop : List Nat) : Option (List Group) := do
  let a ← groups.find? (·.wires.contains left)
  let b ← groups.find? (·.wires.contains right)
  let rest := groups.filter fun g => !g.wires.contains left && !g.wires.contains right
  let one := a.wires.contains right
  let gone := if one then a.gone else a.gone ++ b.gone
  let joined := if one then some (mapRows compares a.rows.toList) else
    -- The last bit of a row is zero where no wire is gone.
    join compares (2 ^ (wires.length + if gone.isEmpty then 0 else 1) - 1)
      (a.rows.toList.map (widened a.wires.length b.wires.length)) (b.rows.toList.map (· <<< a.wires.length))
  let rows ← joined
  if wires = (if one then a.wires else a.wires ++ b.wires) ∧ wires.Nodup ∧ within wires.length compares = true ∧
      (∀ w ∈ gone, w ∉ wires) ∧ (∀ p ∈ drop, p < wires.length) ∧ ∀ g ∈ rest, ∀ w ∈ g.wires ++ g.gone, w ∉ wires then
    if drop.isEmpty then some ({ wires, gone, rows } :: rest) else
      let keep := (List.range wires.length).filter (!drop.contains ·)
      some ({ wires := keep.map (wires.getD · 0), gone := gone ++ drop.map (wires.getD · 0)
              rows := rows.toList.foldl (fun out row => out.insert (view keep (wires.length :: drop) row)) ∅ } :: rest)
  else none

/-- The row of a group stays where the compares name no wire of the group. -/
theorem covers_apart {g : Group} {places : List Nat} (apart : places.Nodup) {cs : List Compare} (own : within places.length cs = true)
    (out : ∀ w ∈ g.wires ++ g.gone, w ∉ places) {row : Nat} (h : g.Covers row) : g.Covers (exchanges (renamed places cs) row) := by
  have same : view g.wires g.gone (exchanges (renamed places cs) row) = view g.wires g.gone row := by
    apply Nat.eq_of_testBit_eq; intro p
    rw [testBit_view, testBit_view]
    split
    · rename_i hp
      exact testBit_outside apart own (out _ (List.mem_append_left _ (getD_mem hp))) row
    · congr 1
      exact any_congr fun w hw => testBit_outside apart own (out w (List.mem_append_right _ hw)) row
  rw [Group.Covers, same]; exact h

theorem runJoin_covers {groups groups' : List Group} {left right : Nat} {wires : List Nat} {compares : List Compare} {drop : List Nat}
    (h : runJoin groups left right wires compares drop = some groups') {row : Nat} (hs : ∀ g ∈ groups, g.Covers row) :
    ∀ g ∈ groups', g.Covers (exchanges (renamed wires compares) row) := by
  simp only [runJoin, Option.bind_eq_bind, Option.bind_eq_some_iff] at h
  obtain ⟨a, ha, b, hb, rows, hrows, h⟩ := h
  have ca := hs a (List.mem_of_find?_eq_some ha)
  have cb := hs b (List.mem_of_find?_eq_some hb)
  rw [Option.ite_none_right_eq_some] at h
  obtain ⟨⟨names, apart, own, live, inside_, others⟩, h⟩ := h
  -- The joined group covers the row before the group forgets a wire.
  have joined_ : view wires (if a.wires.contains right then a.gone else a.gone ++ b.gone) (exchanges (renamed wires compares) row) ∈ rows := by
    rw [view_exchanges apart own live]
    split at hrows
    · rename_i one
      simp only [one, ite_true] at names ⊢
      rw [Option.some.injEq] at hrows
      rw [← hrows]
      rw [names]
      exact mem_mapRows (Std.HashSet.mem_toList.mpr ca)
    · rename_i two
      simp only [two, Bool.false_eq_true, ite_false] at names hrows ⊢
      rw [names, view_append]
      refine mem_join hrows ?_ (List.mem_map_of_mem (Std.HashSet.mem_toList.mpr ca)) (List.mem_map_of_mem (f := (· <<< a.wires.length)) (Std.HashSet.mem_toList.mpr cb)) ?_
      · apply List.all_eq_true.mpr; intro c hc
        obtain ⟨h, h1, h2⟩ := within_apart own c hc
        have h1 : c.1 < wires.length + if (a.gone ++ b.gone).isEmpty = true then 0 else 1 := by omega
        have h2 : c.2 < wires.length + if (a.gone ++ b.gone).isEmpty = true then 0 else 1 := by omega
        simp only [inside, Nat.testBit_two_pow_sub_one, h1, h2, decide_true, Bool.and_true, bne_iff_ne]
        exact h
      · rw [← view_append, ← names]
        apply Nat.eq_of_testBit_eq; intro p
        rw [Nat.testBit_and, Nat.testBit_two_pow_sub_one, testBit_view]
        split
        · rename_i hp
          have : p < wires.length + if (a.gone ++ b.gone).isEmpty = true then 0 else 1 := by omega
          rw [decide_eq_true this, Bool.and_true]
        · by_cases e : (a.gone ++ b.gone).isEmpty = true
          · rw [List.isEmpty_iff.mp e]; simp
          · by_cases hp : p = wires.length
            · subst hp; simp [e]
            · simp [hp]
  have first : ∀ g ∈ groups.filter (fun g => !g.wires.contains left && !g.wires.contains right), g.Covers (exchanges (renamed wires compares) row) := by
    intro g hg
    exact covers_apart apart own (others g hg) (hs g (List.mem_filter.mp hg).1)
  intro g hg
  split at h
  · cases h
    rcases List.mem_cons.mp hg with rfl | hg
    · exact joined_
    · exact first g hg
  · cases h
    rcases List.mem_cons.mp hg with rfl | hg
    · simp only [Group.Covers]
      rw [view_view (fun p hp => List.mem_range.mp (List.mem_filter.mp hp).1) inside_]
      exact (mem_fold_insert _ _ _ ∅).mpr (.inr ⟨_, Std.HashSet.mem_toList.mpr joined_, rfl⟩)
    · exact first g hg

/-- The groups after a block that sorts: the wires `places` in order, and the groups that share no wire
with `places`. -/
def runSort (groups : List Group) (sorter : Sorter) (places : List Nat) : Option (List Group) :=
  if sorter.parts = [] ∧ sorter.top = none ∧ sorter.count = places.length ∧ places.Nodup then
    some ({ wires := places, rows := (orderedRows (List.range places.length)).foldl (·.insert ·) ∅ } ::
      groups.filter fun g => (g.wires ++ g.gone).all (!places.contains ·))
  else none

theorem runSort_covers {groups groups' : List Group} {sorter : Sorter} {places : List Nat}
    (h : runSort groups sorter places = some groups') {row : Nat} (hs : ∀ g ∈ groups, g.Covers row) :
    ∀ g ∈ groups', g.Covers (exchanges (renamed places sorter.compares) row) := by
  simp only [runSort] at h
  split at h
  · rename_i ok
    obtain ⟨free, whole, length, apart⟩ := ok
    cases h
    intro g hg
    rcases List.mem_cons.mp hg with rfl | hg
    · exact mem_insertAll _ _ (.inr (sorter.covers free whole length apart row))
    · obtain ⟨hg, out⟩ := List.mem_filter.mp hg
      refine covers_apart apart (length ▸ sorter.own) (fun w hw => ?_) (hs g hg)
      simpa using List.all_eq_true.mp out w hw
  · cases h

/-- The groups after one block. -/
def runBlock (groups : List Group) : Block → Option (List Group)
  | .join left right wires compares drop => runJoin groups left right wires compares drop
  | .sort sorter places => runSort groups sorter places

/-- The groups after all blocks. -/
def runBlocks (groups : List Group) : List Block → Option (List Group)
  | [] => some groups
  | block :: blocks => do runBlocks (← runBlock groups block) blocks

/-- The compares of the blocks, in order. -/
def comparesOf (blocks : List Block) : List Compare := blocks.flatMap Block.compares

theorem exchanges_append (a b : List Compare) (row : Nat) : exchanges (a ++ b) row = exchanges b (exchanges a row) := by
  simp [exchanges, List.foldl_append]

theorem runBlocks_covers : ∀ {blocks : List Block} {groups groups' : List Group},
    runBlocks groups blocks = some groups' → ∀ {row : Nat}, (∀ g ∈ groups, g.Covers row) →
    ∀ g ∈ groups', g.Covers (exchanges (comparesOf blocks) row)
  | [], _, _, h, _, hs => by cases h; exact hs
  | block :: blocks, groups, groups', h, row, hs => by
    simp only [runBlocks, Option.bind_eq_bind, Option.bind_eq_some_iff] at h
    obtain ⟨middle, h1, h2⟩ := h
    have step : ∀ g ∈ middle, g.Covers (exchanges block.compares row) := by
      cases block with
      | join left right wires compares drop => exact runJoin_covers h1 hs
      | sort sorter places => exact runSort_covers h1 hs
    simpa [comparesOf, exchanges_append] using runBlocks_covers h2 step

end Sortnet
