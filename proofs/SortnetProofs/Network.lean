import Std.Data.HashSet

/-!
Sorting networks, and a check that a network sorts.

A network compares pairs of wires. The check follows the rows of zeros and ones that the wires can
hold, one set of rows for each group of wires that the compares have joined.
-/

namespace Sortnet

/-- A compare of two wires: the first wire takes the minimum, and the second wire the maximum. -/
abbrev Compare := Nat × Nat

/-! ### The meaning of a network -/

section Meaning

variable {α : Type u} (mn mx : α → α → α)

/-- One compare on the values of all wires. -/
def step (c : Compare) (x : Nat → α) : Nat → α := fun k =>
  if k = c.1 then mn (x c.1) (x c.2) else if k = c.2 then mx (x c.1) (x c.2) else x k

/-- The compares in order. -/
def run (cs : List Compare) (x : Nat → α) : Nat → α := cs.foldl (fun x c => step mn mx c x) x

theorem run_nil (x : Nat → α) : run mn mx [] x = x := rfl

theorem run_cons (c : Compare) (cs : List Compare) (x : Nat → α) :
    run mn mx (c :: cs) x = run mn mx cs (step mn mx c x) := rfl

theorem run_append (a b : List Compare) (x : Nat → α) :
    run mn mx (a ++ b) x = run mn mx b (run mn mx a x) := by
  simp [run, List.foldl_append]

/-- A map that respects the minimum and the maximum may run before or after the network. -/
theorem run_map {β : Type v} {mn' mx' : β → β → β} (h : α → β)
    (hmn : ∀ a b, h (mn a b) = mn' (h a) (h b)) (hmx : ∀ a b, h (mx a b) = mx' (h a) (h b))
    (cs : List Compare) : ∀ x, (fun k => h (run mn mx cs x k)) = run mn' mx' cs (fun k => h (x k)) := by
  induction cs with
  | nil => intro x; rfl
  | cons c cs ih =>
    intro x
    rw [run_cons, ih, run_cons]
    congr 1
    funext k
    simp only [step]
    split
    · exact hmn _ _
    · split
      · exact hmx _ _
      · rfl

end Meaning

/-! ### Rows of zeros and ones

One natural number holds one row: bit `k` is the value of wire `k`. -/

/-- One compare on a row. -/
def exchange (c : Compare) (row : Nat) : Nat :=
  if row.testBit c.1 && !row.testBit c.2 then row ^^^ (2 ^ c.1 ||| 2 ^ c.2) else row

/-- The compares in order, on a row. -/
def exchanges (cs : List Compare) (row : Nat) : Nat := cs.foldl (fun row c => exchange c row) row

theorem testBit_exchange {c : Compare} (hne : c.1 ≠ c.2) (row k : Nat) :
    (exchange c row).testBit k = step (· && ·) (· || ·) c row.testBit k := by
  simp only [exchange, step]
  by_cases h1 : k = c.1 <;> by_cases h2 : k = c.2
  · exact absurd (h1.symm.trans h2) hne
  · subst h1
    cases ha : row.testBit c.1 <;> cases hb : row.testBit c.2 <;>
      simp [ha, Nat.testBit_xor, Nat.testBit_or, Nat.testBit_two_pow_self]
  · subst h2
    cases ha : row.testBit c.1 <;> cases hb : row.testBit c.2 <;>
      simp [hb, h1, Nat.testBit_xor, Nat.testBit_or, Nat.testBit_two_pow_self]
  · have p1 : (2 ^ c.1).testBit k = false := Nat.testBit_two_pow_of_ne (Ne.symm h1)
    have p2 : (2 ^ c.2).testBit k = false := Nat.testBit_two_pow_of_ne (Ne.symm h2)
    cases ha : row.testBit c.1 <;> cases hb : row.testBit c.2 <;>
      simp [h1, h2, Nat.testBit_xor, Nat.testBit_or, p1, p2]

/-! ### Groups of wires -/

/-- A hash of all bits of a row. The hash of `Nat` reads the lowest 64 bits alone, and the rows of wires
above bit 64 would fall into one place. -/
def rowHash (row : Nat) : UInt64 :=
  if row < 2 ^ 64 then hash row else mixHash (hash row) (rowHash (row >>> 64))
termination_by row
decreasing_by rw [Nat.shiftRight_eq_div_pow]; omega

/-- A set of rows. -/
abbrev Rows := @Std.HashSet Nat inferInstance ⟨rowHash⟩

/-- The row that holds the bit `p k` at each wire `k` below `n`. -/
def rowOf (p : Nat → Bool) : Nat → Nat
  | 0 => 0
  | n + 1 => rowOf p n ||| (p n).toNat <<< n

theorem testBit_rowOf (p : Nat → Bool) (k : Nat) : ∀ n, (rowOf p n).testBit k = (decide (k < n) && p k)
  | 0 => by simp [rowOf]
  | n + 1 => by
    rw [rowOf, Nat.testBit_or, testBit_rowOf p k n, Nat.testBit_shiftLeft]
    rcases Nat.lt_trichotomy k n with h | h | h
    · have : ¬ n ≤ k := by omega
      have h' : k < n + 1 := by omega
      simp [h, h', this]
    · subst h
      cases p k <;> simp
    · have h1 : ¬ k < n := by omega
      have h2 : ¬ k < n + 1 := by omega
      have h3 : n ≤ k := by omega
      obtain ⟨d, rfl⟩ : ∃ d, k = n + d + 1 := ⟨k - n - 1, by omega⟩
      have : n + d + 1 - n = d + 1 := by omega
      cases p n <;> simp [h1, h2, this, Nat.testBit_succ]

/-- Wires that compares have joined, and every row that the wires can hold. The rows use the numbers of
the group: bit `p` belongs to the wire `wires[p]`, so the rows of a small group are small numbers. A wire
of `gone` is a wire that the group has forgotten, because no later compare reads the wire. The rows keep
one bit for all forgotten wires, behind the bits of the wires. -/
structure Group where
  wires : List Nat
  gone : List Nat := []
  rows : Rows

/-- The row of a group, from the row `row` of all wires. The last bit says whether a wire of `gone` holds
a one. -/
def view (wires gone : List Nat) (row : Nat) : Nat :=
  rowOf (fun p => if p = wires.length then gone.any row.testBit else row.testBit (wires.getD p 0)) (wires.length + 1)

theorem testBit_view (wires gone : List Nat) (row p : Nat) : (view wires gone row).testBit p =
    if p < wires.length then row.testBit (wires.getD p 0) else decide (p = wires.length) && gone.any row.testBit := by
  rw [view, testBit_rowOf]
  rcases Nat.lt_trichotomy p wires.length with h | h | h
  · have h1 : p < wires.length + 1 := by omega
    have h2 : ¬ p = wires.length := by omega
    simp [h, h1, h2]
  · subst h; simp
  · have h1 : ¬ p < wires.length + 1 := by omega
    have h2 : ¬ p = wires.length := by omega
    have h3 : ¬ p < wires.length := by omega
    simp [h1, h2, h3]

/-- The group covers the row `row` of all wires. -/
def Group.Covers (g : Group) (row : Nat) : Prop := view g.wires g.gone row ∈ g.rows

/-- Whether both wires of a compare differ and stand among the wires of the bits `mask`. -/
def inside (mask : Nat) (c : Compare) : Bool := c.1 != c.2 && mask.testBit c.1 && mask.testBit c.2

theorem exchange_and {mask : Nat} {c : Compare} (h : inside mask c = true) (row : Nat) :
    exchange c row &&& mask = exchange c (row &&& mask) := by
  simp only [inside, Bool.and_eq_true, bne_iff_ne] at h
  obtain ⟨⟨hne, h1⟩, h2⟩ := h
  apply Nat.eq_of_testBit_eq
  intro k
  rw [Nat.testBit_and, testBit_exchange hne, testBit_exchange hne]
  simp only [step, Nat.testBit_and, h1, h2, Bool.and_true]
  by_cases e1 : k = c.1
  · subst e1; simp [h1]
  · by_cases e2 : k = c.2
    · subst e2; simp [e1, h2]
    · simp [e1, e2]

theorem exchanges_and {mask : Nat} : ∀ {cs : List Compare}, cs.all (inside mask) = true → ∀ row,
    exchanges cs row &&& mask = exchanges cs (row &&& mask)
  | [], _, _ => rfl
  | c :: cs, h, row => by
    simp only [List.all_cons, Bool.and_eq_true] at h
    show exchanges cs (exchange c row) &&& mask = exchanges cs (exchange c (row &&& mask))
    rw [exchanges_and h.2, exchange_and h.1]

/-- The rows of one group after the compares `cs`. -/
def mapRows (cs : List Compare) (rows : List Nat) : Rows :=
  rows.foldl (fun out row => out.insert (exchanges cs row)) ∅

theorem mem_fold_insert (f : Nat → Nat) (v : Nat) : ∀ (rows : List Nat) (out : Rows),
    v ∈ rows.foldl (fun out row => out.insert (f row)) out ↔ v ∈ out ∨ ∃ row ∈ rows, f row = v
  | [], out => by simp
  | r :: rows, out => by
    rw [List.foldl_cons, mem_fold_insert f v rows]
    simp only [Std.HashSet.mem_insert, beq_iff_eq, List.mem_cons, exists_eq_or_imp]
    constructor
    · rintro ((h | h) | h)
      · exact .inr (.inl h)
      · exact .inl h
      · exact .inr (.inr h)
    · rintro (h | h | h)
      · exact .inl (.inr h)
      · exact .inl (.inl h)
      · exact .inr h

theorem mem_mapRows {cs : List Compare} {rows : List Nat} {row : Nat} (h : row ∈ rows) :
    exchanges cs row ∈ mapRows cs rows :=
  (mem_fold_insert (exchanges cs) _ rows ∅).mpr (.inr ⟨row, h, rfl⟩)

/-! ### Many rows at once

One long number holds one wire for all rows: bit `j` belongs to row `j`. A compare is then one `and` and
one `or`. To read one bit of a long number costs as much as to copy the number, so every loop over
single bits reads short words. -/

/-- The words of 32 bits of a number, the lowest word first. -/
def split (row : Nat) : Array Nat := (Array.range (row.log2 / 32 + 1)).map fun k => (row >>> (32 * k)) % 2 ^ 32

/-- One bit of the number with the words `words`. -/
def bitOf (words : Array Nat) (i : Nat) : Bool := (words.getD (i / 32) 0).testBit (i % 32)

theorem bitOf_split (row i : Nat) : bitOf (split row) i = row.testBit i := by
  have e : 32 * (i / 32) + i % 32 = i := by omega
  rw [bitOf, split, Array.getD_eq_getD_getElem?, Array.getElem?_map, Array.getElem?_range]
  split
  · rw [Option.map_some, Option.getD_some, Nat.testBit_mod_two_pow, Nat.testBit_shiftRight, e]
    simp [Nat.mod_lt i (by omega : 0 < 32)]
  · rename_i h
    have : row < 2 ^ i := Nat.lt_of_lt_of_le (Nat.lt_log2_self) (Nat.pow_le_pow_right (by omega) (by omega))
    simp [Nat.testBit_lt_two_pow this]

/-- The bit `i` of each number, for a few numbers. -/
def bits (rows : List (Array Nat)) (i : Nat) : Nat := rows.foldr (fun row out => (bitOf row i).toNat ||| out <<< 1) 0

theorem testBit_bits (i : Nat) : ∀ (rows : List (Array Nat)) (j : Nat), (bits rows i).testBit j = (rows[j]?.map (bitOf · i)).getD false
  | [], j => by simp [bits]
  | r :: rows, 0 => by
    simp only [bits, List.foldr_cons, Nat.testBit_or, Nat.testBit_shiftLeft]
    cases h : bitOf r i <;> simp [h]
  | r :: rows, j + 1 => by
    have own := testBit_bits i rows j
    simp only [bits] at own
    simp only [bits, List.foldr_cons, Nat.testBit_or, Nat.testBit_shiftLeft, Nat.add_sub_cancel, own, List.getElem?_cons_succ]
    cases bitOf r i <;> simp [Nat.testBit_succ]

/-- The bit `i` of each number: bit `j` of the answer belongs to the number `j`. -/
def column (rows : List (Array Nat)) (i : Nat) : Nat :=
  if _h : (rows.drop 32).isEmpty then bits rows i else bits (rows.take 32) i ||| column (rows.drop 32) i <<< 32
termination_by rows.length
decreasing_by simp only [List.isEmpty_iff, List.drop_eq_nil_iff] at _h; simp only [List.length_drop]; omega

theorem testBit_column (i : Nat) (rows : List (Array Nat)) (j : Nat) : (column rows i).testBit j = (rows[j]?.map (bitOf · i)).getD false := by
  unfold column
  split
  · exact testBit_bits i rows j
  · rename_i h
    have more : 32 < rows.length := by simp only [List.isEmpty_iff, List.drop_eq_nil_iff] at h; omega
    rw [Nat.testBit_or, testBit_bits, Nat.testBit_shiftLeft, testBit_column i (rows.drop 32) (j - 32), List.getElem?_drop, List.getElem?_take]
    by_cases hj : j < 32
    · have : ¬ 32 ≤ j := by omega
      simp [hj, this]
    · have e : 32 + (j - 32) = j := by omega
      have : 32 ≤ j := by omega
      simp [hj, this, e]
termination_by rows.length
decreasing_by simp only [List.length_drop]; omega

/-- The compares on the columns of the wires. -/
def compareColumns (cs : List Compare) (columns : Array Nat) : Array Nat :=
  cs.foldl (fun columns c =>
    let a := columns.getD c.1 0
    let b := columns.getD c.2 0
    (columns.setIfInBounds c.1 (a &&& b)).setIfInBounds c.2 (a ||| b)) columns

theorem compareColumns_spec {k mask : Nat} : ∀ {cs : List Compare} {columns : Array Nat} {row : Nat}, cs.all (inside mask) = true →
    (∀ w, mask.testBit w = true → w < columns.size) → (∀ w, mask.testBit w = true → (columns.getD w 0).testBit k = row.testBit w) →
    ∀ w, mask.testBit w = true → ((compareColumns cs columns).getD w 0).testBit k = (exchanges cs row).testBit w
  | [], _, _, _, _, h => h
  | c :: cs, columns, row, hc, size, h => by
    simp only [List.all_cons, Bool.and_eq_true] at hc
    obtain ⟨h1, h2⟩ := hc
    have own := h1
    simp only [inside, Bool.and_eq_true, bne_iff_ne] at own
    obtain ⟨⟨hne, m1⟩, m2⟩ := own
    refine compareColumns_spec (cs := cs) (row := exchange c row) h2 (by simpa using size) (fun w hw => ?_)
    rw [testBit_exchange hne]
    simp only [step, Array.getD_eq_getD_getElem?]
    rw [Array.getElem?_setIfInBounds, Array.getElem?_setIfInBounds, Array.size_setIfInBounds]
    have e1 : (columns[c.1]?.getD 0).testBit k = row.testBit c.1 := by rw [← Array.getD_eq_getD_getElem?]; exact h _ m1
    have e2 : (columns[c.2]?.getD 0).testBit k = row.testBit c.2 := by rw [← Array.getD_eq_getD_getElem?]; exact h _ m2
    by_cases w2 : w = c.2
    · have w1 : ¬ w = c.1 := fun e => hne (e.symm.trans w2)
      rw [ite_eq_left w2.symm, ite_eq_left (size _ m2), ite_eq_right w1, ite_eq_left w2, Option.getD_some, Nat.testBit_or, e1, e2]
    · rw [ite_eq_right (Ne.symm w2)]
      by_cases w1 : w = c.1
      · rw [ite_eq_left w1.symm, ite_eq_left (size _ m1), ite_eq_left w1, Option.getD_some, Nat.testBit_and, e1, e2]
      · rw [ite_eq_right (Ne.symm w1), ite_eq_right w1, ite_eq_right w2, ← Array.getD_eq_getD_getElem?]
        exact h w hw

/-- The columns of the rows `rows`, for each wire up to the last wire of `mask`. -/
def columnsOf (mask : Nat) (rows : List Nat) : Array Nat :=
  let words := rows.map split
  (Array.range (mask.log2 + 1)).map (column words)

/-- The columns of the rows `a ||| b` after the compares `cs`, for each row `b` behind the columns `base`.
The number `full` holds a one for each of the rows. -/
def joined (cs : List Compare) (base : Array Nat) (full a : Nat) : Array Nat :=
  compareColumns cs (base.mapIdx fun w own => if a.testBit w then full else own)

theorem le_log2 {mask w : Nat} (h : mask.testBit w = true) : w < mask.log2 + 1 := by
  apply Nat.lt_succ_of_le
  by_cases le : w ≤ mask.log2
  · exact le
  · have : mask < 2 ^ w := Nat.lt_of_lt_of_le (Nat.lt_log2_self) (Nat.pow_le_pow_right (by omega) (by omega))
    rw [Nat.testBit_lt_two_pow this] at h; cases h

theorem testBit_joined {cs : List Compare} {mask : Nat} {right : List Nat} (hc : cs.all (inside mask) = true) (a : Nat) {j b : Nat}
    (hb : right[j]? = some b) {w : Nat} (hw : mask.testBit w = true) :
    ((joined cs (columnsOf mask right) (2 ^ right.length - 1) a).getD w 0).testBit j = (exchanges cs (a ||| b)).testBit w := by
  have hj := (List.getElem?_eq_some_iff.mp hb).1
  refine compareColumns_spec (mask := mask) hc (fun w hw => by simpa [columnsOf] using le_log2 hw) (fun w hw => ?_) w hw
  have lt := le_log2 hw
  rw [Array.getD_eq_getD_getElem?, Array.getElem?_mapIdx, columnsOf, Array.getElem?_map, Array.getElem?_range, ite_eq_left lt]
  simp only [Option.map_some, Option.getD_some, Nat.testBit_or]
  split
  · rename_i h; rw [h, Nat.testBit_two_pow_sub_one]; simp [hj]
  · rename_i h; rw [testBit_column]; simp [h, hb, bitOf_split]

/-- The number with a one at each wire of the list. -/
def ones (wires : List Nat) : Nat := wires.foldr (fun w out => 2 ^ w ||| out) 0

theorem testBit_ones (w : Nat) : ∀ wires : List Nat, (ones wires).testBit w = decide (w ∈ wires)
  | [] => by simp [ones]
  | v :: wires => by
    have := testBit_ones w wires
    simp only [ones] at this
    simp only [ones, List.foldr_cons, Nat.testBit_or, this, List.mem_cons]
    by_cases e : w = v
    · subst e; simp [Nat.testBit_two_pow_self]
    · rw [Nat.testBit_two_pow_of_ne (Ne.symm e)]; simp [e]

/-- The rows of wires in order: the ones stand on the last wires. -/
def orderedRows : List Nat → List Nat
  | [] => [0]
  | w :: wires =>
    let rows := orderedRows wires
    (2 ^ w ||| rows.headD 0) :: rows

theorem headD_orderedRows : ∀ wires : List Nat, (orderedRows wires).headD 0 = ones wires
  | [] => rfl
  | w :: wires => by
    have own := headD_orderedRows wires
    simp only [ones] at own
    simp only [orderedRows, List.headD_cons, ones, List.foldr_cons, own]

/-- A row whose ones stand on the last wires is one of the rows in order. -/
theorem mem_orderedRows : ∀ {wires : List Nat} {row : Nat}, (∀ w, row.testBit w = true → w ∈ wires) →
    wires.Pairwise (fun v w => row.testBit v = true → row.testBit w = true) → row ∈ orderedRows wires
  | [], row, out, _ => by
    have : row = 0 := by
      apply Nat.eq_of_testBit_eq; intro w
      cases h : row.testBit w with
      | false => simp
      | true => cases out w h
    simp [orderedRows, this]
  | v :: wires, row, out, rise => by
    obtain ⟨all, rise⟩ := List.pairwise_cons.mp rise
    simp only [orderedRows, List.mem_cons]
    cases hv : row.testBit v with
    | true =>
      left
      have e : 2 ^ v ||| (orderedRows wires).headD 0 = ones (v :: wires) := by rw [headD_orderedRows]; rfl
      rw [e]
      apply Nat.eq_of_testBit_eq; intro w
      rw [testBit_ones]
      cases hw : row.testBit w with
      | true => simp only [decide_eq_true (out w hw)]
      | false =>
        have : w ∉ v :: wires := by
          intro m
          rcases List.mem_cons.mp m with rfl | m
          · rw [hv] at hw; cases hw
          · rw [all w m hv] at hw; cases hw
        simp only [decide_eq_false this]
    | false =>
      right
      refine mem_orderedRows (fun w hw => ?_) rise
      rcases List.mem_cons.mp (out w hw) with rfl | e
      · rw [hv] at hw; cases hw
      · exact e

/-- Whether every column is a part of the next column. -/
def inOrder (columns : Array Nat) : List Nat → Bool
  | v :: w :: wires => columns.getD v 0 &&& columns.getD w 0 == columns.getD v 0 && inOrder columns (w :: wires)
  | _ => true

theorem inOrder_all {columns : Array Nat} {k : Nat} : ∀ {wires : List Nat} {v : Nat}, inOrder columns (v :: wires) = true →
    (columns.getD v 0).testBit k = true → ∀ w ∈ v :: wires, (columns.getD w 0).testBit k = true
  | [], v, _, hv, w, hw => by rcases List.mem_singleton.mp hw with rfl; exact hv
  | u :: wires, v, h, hv, w, hw => by
    simp only [inOrder, Bool.and_eq_true, beq_iff_eq] at h
    rcases List.mem_cons.mp hw with rfl | hw
    · exact hv
    · have := congrArg (·.testBit k) h.1
      simp only [Nat.testBit_and, hv, Bool.true_and] at this
      exact inOrder_all h.2 this w hw

theorem pairwise_of_inOrder {columns : Array Nat} {k : Nat} : ∀ {wires : List Nat}, inOrder columns wires = true →
    wires.Pairwise fun v w => (columns.getD v 0).testBit k = true → (columns.getD w 0).testBit k = true
  | [], _ => .nil
  | v :: wires, h => by
    refine .cons (fun w hw hv => inOrder_all h hv w (List.mem_cons_of_mem _ hw)) (pairwise_of_inOrder ?_)
    cases wires with
    | nil => rfl
    | cons u wires => simp only [inOrder, Bool.and_eq_true] at h; exact h.2

/-- The wires of `mask`. -/
def wiresOf (mask : Nat) : List Nat := (List.range (mask.log2 + 1)).filter mask.testBit

theorem mem_wiresOf {mask w : Nat} : w ∈ wiresOf mask ↔ mask.testBit w = true := by
  simp only [wiresOf, List.mem_filter, List.mem_range]
  exact ⟨fun h => h.2, fun h => ⟨le_log2 h, h⟩⟩

/-- The count of the ones in a word: sums of 2, 4 and 8 bits side by side, and then the sum of the bytes. -/
def onesOfWord (word : UInt32) : UInt32 :=
  let pairs := word - ((word >>> 1) &&& (0x55555555 : UInt32))
  let fours := (pairs &&& (0x33333333 : UInt32)) + ((pairs >>> 2) &&& (0x33333333 : UInt32))
  let bytes := (fours + (fours >>> 4)) &&& (0x0f0f0f0f : UInt32)
  (bytes * (0x01010101 : UInt32)) >>> (24 : UInt32)

/-- The count of the ones in a row. Nothing is proved about the count, which orders rows alone. -/
def countOnes (row : Nat) : Nat := (split row).foldl (fun count word => count + (onesOfWord word.toUInt32).toNat) 0

/-- Parts of a list, each of at most `size` rows. -/
def parts (size : Nat) (rows : List Nat) : List (List Nat) :=
  if _h : 0 < size ∧ size < rows.length then rows.take size :: parts size (rows.drop size) else [rows]
termination_by rows.length
decreasing_by simp only [List.length_drop]; omega

/-- The rows of a part: about 32 parts share the work of a join, and a small join is one part. -/
def partOf (left right : List Nat) : Nat := if left.length * right.length < 4096 then left.length + 1 else left.length / 32 + 1

theorem mem_parts {size v : Nat} (rows : List Nat) (h : v ∈ rows) : ∃ part ∈ parts size rows, v ∈ part := by
  unfold parts
  split
  · rename_i big
    rw [← List.take_append_drop size rows] at h
    rcases List.mem_append.mp h with h | h
    · exact ⟨_, List.mem_cons_self, h⟩
    · obtain ⟨part, hp, hv⟩ := mem_parts (rows.drop size) h
      exact ⟨part, List.mem_cons_of_mem _ hp, hv⟩
  · exact ⟨rows, List.mem_singleton.mpr rfl, h⟩
termination_by rows.length
decreasing_by simp only [List.length_drop]; omega

/-! ### A join that ends in order

Where the wires end in order, the rows that remain are known without a look at a single row. -/

/-- One row for each count of ones. -/
def sample (mask : Nat) (rows : List Nat) : List Nat :=
  (rows.foldl (fun out row => out.setIfInBounds (countOnes row) (some row)) (Array.replicate (mask.log2 + 2) none)).toList.filterMap id

/-- The order that the wires can have after the compares `cs`, from a sample of the rows. The order is a
proposal: a wrong order makes the join slower and changes no answer. -/
def orderOf (cs : List Compare) (mask : Nat) (left right : List Nat) : List Nat :=
  let right := sample mask right
  let base := columnsOf mask right
  let answers := (sample mask left).map (joined cs base (2 ^ right.length - 1))
  let count := (Array.range (mask.log2 + 1)).map fun w => answers.foldl (fun n columns => n + countOnes (columns.getD w 0)) 0
  (wiresOf mask).mergeSort fun v w => count.getD v 0 ≤ count.getD w 0

/-- The rows of two joined groups after the compares `cs`, where the wires `mask` end in order. -/
def joinOrdered (cs : List Compare) (mask : Nat) (left right : List Nat) (base : Array Nat) : Option Rows :=
  let wires := orderOf cs mask left right
  let full := 2 ^ right.length - 1
  let tasks := (parts (partOf left right) left).map fun part => Task.spawn fun _ => part.all fun a => inOrder (joined cs base full a) wires
  if tasks.all Task.get then some ((orderedRows wires).foldl (·.insert ·) ∅) else none

theorem mem_insertAll {v : Nat} : ∀ (l : List Nat) (out : Rows), v ∈ out ∨ v ∈ l → v ∈ l.foldl (·.insert ·) out
  | [], _, h => by
    rcases h with h | h
    · exact h
    · cases h
  | x :: l, out, h => by
    apply mem_insertAll l
    rcases h with h | h
    · exact .inl (Std.HashSet.mem_insert.mpr (.inr h))
    · rcases List.mem_cons.mp h with rfl | h
      · exact .inl (Std.HashSet.mem_insert.mpr (.inl (by simp)))
      · exact .inr h

theorem mem_joinOrdered {cs : List Compare} {mask : Nat} {left right : List Nat} {rows : Rows} (h : joinOrdered cs mask left right (columnsOf mask right) = some rows)
    (hc : cs.all (inside mask) = true) {a b : Nat} (ha : a ∈ left) (hb : b ∈ right) (hab : (a ||| b) &&& mask = a ||| b) :
    exchanges cs (a ||| b) ∈ rows := by
  unfold joinOrdered at h
  dsimp only at h
  split at h
  · rename_i all
    cases h
    obtain ⟨part, hp, hpa⟩ := mem_parts (size := partOf left right) left ha
    have own := List.all_eq_true.mp (List.all_eq_true.mp all _ (List.mem_map.mpr ⟨part, hp, rfl⟩)) a hpa
    obtain ⟨j, hj⟩ := List.mem_iff_getElem?.mp hb
    have low : exchanges cs (a ||| b) &&& mask = exchanges cs (a ||| b) := by rw [exchanges_and hc, hab]
    have wires : ∀ w, w ∈ orderOf cs mask left right ↔ mask.testBit w = true := fun w => by
      rw [orderOf, List.mem_mergeSort, mem_wiresOf]
    refine mem_insertAll _ ∅ (.inr (mem_orderedRows (fun w hw => ?_) ?_))
    · rw [← low, Nat.testBit_and] at hw
      simp only [Bool.and_eq_true] at hw
      exact (wires w).mpr hw.2
    · refine (pairwise_of_inOrder (k := j) own).imp_of_mem fun hv hw rise => ?_
      rwa [testBit_joined hc a hj ((wires _).mp hv), testBit_joined hc a hj ((wires _).mp hw)] at rise
  · cases h

/-! ### Reading rows back

Where the wires do not end in order, the rows have to be read. Equal rows often stand side by side,
and only a row that differs from the row before needs a look. -/

/-- The row `at_` of the columns with the words `words`, for the wires of `mask`. -/
def rowAt (words : List (Array Nat)) (mask at_ : Nat) : Nat := column words at_ &&& mask

theorem testBit_rowAt (columns : Array Nat) (mask at_ w : Nat) :
    (rowAt (columns.toList.map split) mask at_).testBit w = ((columns.getD w 0).testBit at_ && mask.testBit w) := by
  rw [rowAt, Nat.testBit_and, testBit_column, List.getElem?_map, Array.getElem?_toList, Array.getD_eq_getD_getElem?]
  cases columns[w]? <;> simp [bitOf_split]

/-- A one at each bit where some column differs from the next bit of the column. -/
def changes (columns : Array Nat) (wires : List Nat) : Nat :=
  wires.foldl (fun out w => out ||| (columns.getD w 0 ^^^ columns.getD w 0 >>> 1)) 0

/-- Inserts the first `n` rows, without the rows that equal the row before. -/
def readRows (words : List (Array Nat)) (mask : Nat) (change : Array Nat) : Nat → Rows → Rows
  | 0, out => out
  | n + 1, out => readRows words mask change n (if n = 0 || bitOf change (n - 1) then out.insert (rowAt words mask n) else out)

theorem changes_false {columns : Array Nat} {wires : List Nat} {k : Nat} (h : (changes columns wires).testBit k = false) :
    ∀ w ∈ wires, (columns.getD w 0).testBit k = (columns.getD w 0).testBit (k + 1) := by
  have all : ∀ (l : List Nat) (out : Nat), (l.foldl (fun out w => out ||| (columns.getD w 0 ^^^ columns.getD w 0 >>> 1)) out).testBit k = false →
      out.testBit k = false ∧ ∀ w ∈ l, (columns.getD w 0).testBit k = (columns.getD w 0).testBit (k + 1) := by
    intro l
    induction l with
    | nil => intro out h; exact ⟨h, fun w hw => by cases hw⟩
    | cons v l ih =>
      intro out h
      obtain ⟨h1, h2⟩ := ih _ h
      simp only [Nat.testBit_or, Nat.testBit_xor, Nat.testBit_shiftRight, Bool.or_eq_false_iff] at h1
      refine ⟨h1.1, fun w hw => ?_⟩
      rcases List.mem_cons.mp hw with rfl | hw
      · have := h1.2
        rw [Nat.add_comm 1 k] at this
        revert this
        cases (columns.getD w 0).testBit k <;> cases (columns.getD w 0).testBit (k + 1) <;> simp
      · exact h2 w hw
  exact (all _ _ h).2

theorem subset_readRows {words : List (Array Nat)} {mask v : Nat} {change : Array Nat} : ∀ {n : Nat} {out : Rows}, v ∈ out → v ∈ readRows words mask change n out
  | 0, _, h => h
  | n + 1, out, h => by
    simp only [readRows]
    refine subset_readRows (n := n) ?_
    split
    · exact Std.HashSet.mem_insert.mpr (.inr h)
    · exact h

theorem mem_readRows {columns : Array Nat} {mask : Nat} : ∀ {n : Nat} {out : Rows} {j : Nat}, j < n →
    rowAt (columns.toList.map split) mask j ∈ readRows (columns.toList.map split) mask (split (changes columns (wiresOf mask))) n out
  | n + 1, out, j, hj => by
    simp only [readRows]
    by_cases e : j = n
    · subst e
      split
      · exact subset_readRows (Std.HashSet.mem_insert.mpr (.inl (by simp)))
      · rename_i h
        simp only [Bool.or_eq_true, decide_eq_true_eq, not_or, Bool.not_eq_true, bitOf_split] at h
        obtain ⟨m, rfl⟩ : ∃ m, j = m + 1 := ⟨j - 1, by omega⟩
        have same := changes_false h.2
        have : rowAt (columns.toList.map split) mask (m + 1) = rowAt (columns.toList.map split) mask m := by
          apply Nat.eq_of_testBit_eq
          intro w
          rw [testBit_rowAt, testBit_rowAt]
          cases hw : mask.testBit w with
          | false => simp
          | true =>
            have := same w (mem_wiresOf.mpr hw)
            simp only [Nat.add_sub_cancel] at this
            rw [this]
        rw [this]
        exact mem_readRows (by omega)
    · exact mem_readRows (by omega)

/-- The most rows of a group, and the most pairs of rows that a join reads. The networks of
`data/` need far fewer. The rows of a network that does not sort can grow without end, and a check
that gives up says no. -/
def mostRows : Nat := 1 <<< 16
def mostPairs : Nat := 1 <<< 25

/-- A step of a fold that does nothing more where the set holds too many rows. -/
def capped {α : Type u} (f : Rows → α → Rows) (out : Rows) (x : α) : Rows :=
  if mostRows < out.size then out else f out x

theorem foldl_capped {α : Type u} {f : Rows → α → Rows} : ∀ (l : List α) (out : Rows),
    (l.foldl (capped f) out).size ≤ mostRows → l.foldl (capped f) out = l.foldl f out
  | [], _, _ => rfl
  | x :: l, out, h => by
    have stay : ∀ (l : List α) (out : Rows), mostRows < out.size → l.foldl (capped f) out = out := by
      intro l
      induction l with
      | nil => exact fun _ _ => rfl
      | cons x l ih => intro out big; rw [List.foldl_cons, show capped f out x = out from ite_eq_left big]; exact ih out big
    by_cases big : mostRows < out.size
    · rw [stay _ _ big] at h; omega
    · have own : capped f out x = f out x := ite_eq_right big
      rw [List.foldl_cons, own] at h
      rw [List.foldl_cons, List.foldl_cons, own]
      exact foldl_capped l _ h

/-- The rows of two joined groups after the compares `cs`: all rows of `right`, behind the columns
`base`, at once, for one row of `left` after the other. A set of more than `mostRows` rows is not
complete. -/
def joinChunks (cs : List Compare) (mask : Nat) (base : Array Nat) (count : Nat) (left : List Nat) : Rows :=
  let full := 2 ^ count - 1
  let wires := wiresOf mask
  left.foldl (capped fun out a =>
    let columns := joined cs base full a
    readRows (columns.toList.map split) mask (split (changes columns wires)) count out) ∅

theorem mem_joinChunks {cs : List Compare} {mask : Nat} {left right : List Nat} (hc : cs.all (inside mask) = true) {a b : Nat}
    (ha : a ∈ left) (hb : b ∈ right) (hab : (a ||| b) &&& mask = a ||| b)
    (fit : (joinChunks cs mask (columnsOf mask right) right.length left).size ≤ mostRows) :
    exchanges cs (a ||| b) ∈ joinChunks cs mask (columnsOf mask right) right.length left := by
  obtain ⟨j, hj⟩ := List.mem_iff_getElem?.mp hb
  revert fit
  unfold joinChunks
  dsimp only
  intro fit
  rw [foldl_capped _ _ fit]
  -- The set only grows, so the rows of the chunk of `a` stay.
  have grow : ∀ (l : List Nat) (out : Rows) (v : Nat) (f : Rows → Nat → Rows),
      (∀ out x, v ∈ out → v ∈ f out x) → (v ∈ out ∨ (a ∈ l ∧ ∀ out, v ∈ f out a)) → v ∈ l.foldl f out := by
    intro l
    induction l with
    | nil =>
      intro out v f _ h
      rcases h with h | h
      · exact h
      · cases h.1
    | cons x l ih =>
      intro out v f sub h
      apply ih _ _ _ sub
      rcases h with h | ⟨h, all⟩
      · exact .inl (sub _ _ h)
      · rcases List.mem_cons.mp h with rfl | h
        · exact .inl (all _)
        · exact .inr ⟨h, all⟩
  apply grow _ _ _ _ (fun out x h => subset_readRows h)
  refine .inr ⟨ha, fun out => ?_⟩
  have low : exchanges cs (a ||| b) &&& mask = exchanges cs (a ||| b) := by rw [exchanges_and hc, hab]
  have own := mem_readRows (columns := joined cs (columnsOf mask right) (2 ^ right.length - 1) a) (mask := mask) (out := out)
    (List.getElem?_eq_some_iff.mp hj).1
  have carry : ∀ {v r : Nat} {rows : Rows}, r ∈ rows → v = r → v ∈ rows := fun h e => e ▸ h
  apply carry own
  apply Nat.eq_of_testBit_eq
  intro w
  rw [testBit_rowAt, ← low, Nat.testBit_and]
  cases hw : mask.testBit w with
  | false => simp
  | true => rw [testBit_joined hc a hj hw]

theorem mem_union {v : Nat} (rows out : Rows) (h : v ∈ out ∨ v ∈ rows) : v ∈ rows.fold (·.insert ·) out := by
  rw [Std.HashSet.fold_eq_foldl_toList]
  exact mem_insertAll _ _ (h.imp id Std.HashSet.mem_toList.mpr)

/-- One set with the rows of all parts, or nothing where a set holds too many rows. -/
def unite : List (Task Rows) → Rows → Option Rows
  | [], out => some out
  | task :: tasks, out =>
    if task.get.size ≤ mostRows ∧ out.size ≤ mostRows then unite tasks (task.get.fold (·.insert ·) out) else none

/-- `joinChunks`, with the parts of `left` on several cores. -/
def joinParallel (cs : List Compare) (mask : Nat) (left right : List Nat) (base : Array Nat) : Option Rows :=
  unite ((parts (partOf left right) left).map fun part => Task.spawn fun _ => joinChunks cs mask base right.length part) ∅

theorem mem_joinParallel {cs : List Compare} {mask : Nat} {left right : List Nat} {rows : Rows} (h : joinParallel cs mask left right (columnsOf mask right) = some rows)
    (hc : cs.all (inside mask) = true) {a b : Nat} (ha : a ∈ left) (hb : b ∈ right) (hab : (a ||| b) &&& mask = a ||| b) : exchanges cs (a ||| b) ∈ rows := by
  obtain ⟨part, hp, hpa⟩ := mem_parts (size := partOf left right) left ha
  have all : ∀ (l : List (List Nat)) (out : Rows), unite (l.map fun part => Task.spawn fun _ => joinChunks cs mask (columnsOf mask right) right.length part) out = some rows →
      exchanges cs (a ||| b) ∈ out ∨ part ∈ l → exchanges cs (a ||| b) ∈ rows := by
    intro l
    induction l with
    | nil =>
      intro out e h
      cases e
      rcases h with h | h
      · exact h
      · cases h
    | cons x l ih =>
      intro out e h
      rw [List.map_cons, unite] at e
      split at e
      · rename_i fit
        refine ih _ e ?_
        rcases h with h | h
        · exact .inl (mem_union _ _ (.inl h))
        · rcases List.mem_cons.mp h with rfl | h
          · exact .inl (mem_union _ _ (.inr (mem_joinChunks hc hpa hb hab fit.1)))
          · exact .inr h
      · cases e
  exact all _ _ h (.inr hp)

/-- The rows of two joined groups after the compares `cs`, or nothing where the join is too large. The
order of the rows changes the speed alone: rows with an equal count of ones often become equal. -/
def join (cs : List Compare) (mask : Nat) (left right : List Nat) : Option Rows :=
  if left.length * right.length ≤ mostPairs then
    let right := right.map (fun row => (countOnes row, row)) |>.mergeSort (fun a b => decide (a.1 ≤ b.1)) |>.map Prod.snd
    let base := columnsOf mask right
    match joinOrdered cs mask left right base with
    | some rows => some rows
    | none => joinParallel cs mask left right base
  else none

theorem mem_join {cs : List Compare} {mask : Nat} {left right : List Nat} {rows : Rows} (h : join cs mask left right = some rows)
    (hc : cs.all (inside mask) = true) {a b : Nat} (ha : a ∈ left) (hb : b ∈ right) (hab : (a ||| b) &&& mask = a ||| b) : exchanges cs (a ||| b) ∈ rows := by
  have hb : b ∈ (right.map (fun row => (countOnes row, row)) |>.mergeSort (fun a b => decide (a.1 ≤ b.1))).map Prod.snd :=
    List.mem_map.mpr ⟨(countOnes b, b), List.mem_mergeSort.mpr (List.mem_map.mpr ⟨b, hb, rfl⟩), rfl⟩
  unfold join at h
  dsimp only at h
  split at h
  · split at h
    · rename_i own; cases h; exact mem_joinOrdered own hc ha hb hab
    · exact mem_joinParallel h hc ha hb hab
  · cases h

end Sortnet
