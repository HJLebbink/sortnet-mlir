import Std.Data.HashMap
import SortnetProofs.Simulation

/-!
The symbolic machine: every lane of the caller has a name in place of a number, and a run gives the
terms that the listing computes. The theorem `symbolic_simulates` says that the terms stand for the
bytes of the real machine, for every value of the names.
-/

namespace Sortnet

/-! ### Terms -/

/-- What a term is. The numbers name earlier terms, and `width` counts the bytes. -/
inductive Node where
  /-- The value with the number `name` that the caller handed over. -/
  | input (name width : Nat)
  /-- A number that the listing holds. -/
  | const (number width : Nat)
  | two (op : Op) (width a b : Nat)
  /-- The value of `yes` where `mask` holds ones, and the value of `no` where `mask` holds zeros. -/
  | choice (width mask yes no : Nat)
  /-- The value of a term with the highest bit exchanged. -/
  | flip (width term : Nat)
  deriving DecidableEq, Repr, Hashable

def Node.width : Node → Nat
  | .input _ w => w
  | .const _ w => w
  | .two _ w _ _ => w
  | .choice w _ _ _ => w
  | .flip w _ => w

/-- A number of `w` bytes with the highest bit exchanged. -/
def flipped (w value : Nat) : Nat := (value + 256 ^ w / 2) % 256 ^ w

/-- The value of a term, from the values of the caller and of the earlier terms. -/
def Node.value (inputs : Nat → Nat) (earlier : List Nat) : Node → Nat
  | .input name w => inputs name % 256 ^ w
  | .const number w => number % 256 ^ w
  | .two op w a b => op.eval w (earlier.getD a 0) (earlier.getD b 0) % 256 ^ w
  | .choice w mask yes no => (if earlier.getD mask 0 = 0 then earlier.getD no 0 else earlier.getD yes 0) % 256 ^ w
  | .flip w a => flipped w (earlier.getD a 0)

/-- The values of all terms. -/
def values (inputs : Nat → Nat) (nodes : List Node) : List Nat :=
  nodes.foldl (fun earlier node => earlier ++ [node.value inputs earlier]) []

theorem values_append (inputs : Nat → Nat) (nodes : List Node) (node : Node) :
    values inputs (nodes ++ [node]) = values inputs nodes ++ [node.value inputs (values inputs nodes)] := by
  simp [values, List.foldl_append]

theorem length_values (inputs : Nat → Nat) (nodes : List Node) : (values inputs nodes).length = nodes.length := by
  have : ∀ (l : List Node) (e : List Nat), (l.foldl (fun earlier node => earlier ++ [node.value inputs earlier]) e).length = e.length + l.length := by
    intro l; induction l with
    | nil => intro e; simp
    | cons n l ih => intro e; simp [ih]; omega
  simpa [values] using this nodes []

/-- The table of the terms. `index` finds a term, and no proof trusts `index`. -/
structure Table where
  nodes : Array Node
  index : Std.HashMap Node Nat

/-- The value of the term `t`. -/
def Table.value (table : Table) (inputs : Nat → Nat) (t : Nat) : Nat := (values inputs table.nodes.toList).getD t 0

/-- Every term names earlier terms alone, of the width of the term. -/
def Node.Proper (node : Node) (nodes : List Node) : Prop :=
  match node with
  | .input .. | .const .. => True
  | .two _ w a b => (∃ m, nodes[a]? = some m ∧ m.width = w) ∧ (∃ m, nodes[b]? = some m ∧ m.width = w)
  | .choice w m a b => (∃ n, nodes[m]? = some n) ∧ (∃ m, nodes[a]? = some m ∧ m.width = w) ∧ (∃ m, nodes[b]? = some m ∧ m.width = w)
  | .flip w a => ∃ m, nodes[a]? = some m ∧ m.width = w

def Table.Good (table : Table) : Prop :=
  ∀ (t : Nat) (node : Node), table.nodes[t]? = some node → node.Proper (table.nodes.toList.take t)

/-- The first table is the start of the second table. -/
def Table.Grows (a b : Table) : Prop := ∃ more, b.nodes.toList = a.nodes.toList ++ more

/-- The term of `node`: an old term, or a new one. -/
def Table.term (table : Table) (node : Node) : Nat × Table :=
  match table.index[node]? with
  | some t => if table.nodes[t]? = some node then (t, table) else fresh
  | none => fresh
where
  fresh := (table.nodes.size, { nodes := table.nodes.push node, index := table.index.insert node table.nodes.size })

theorem Table.Grows.refl (a : Table) : a.Grows a := ⟨[], by simp⟩
theorem Table.Grows.trans {a b c : Table} : a.Grows b → b.Grows c → a.Grows c := by
  rintro ⟨x, hx⟩ ⟨y, hy⟩; exact ⟨x ++ y, by rw [hy, hx, List.append_assoc]⟩

theorem values_prefix (inputs : Nat → Nat) (nodes : List Node) : ∀ more, ∃ rest, values inputs (nodes ++ more) = values inputs nodes ++ rest := by
  intro more
  induction more generalizing nodes with
  | nil => exact ⟨[], by simp⟩
  | cons n more ih =>
    obtain ⟨rest, h⟩ := ih (nodes ++ [n])
    refine ⟨n.value inputs (values inputs nodes) :: rest, ?_⟩
    rw [show nodes ++ n :: more = nodes ++ [n] ++ more by simp, h, values_append]; simp

theorem Table.Grows.value {a b : Table} (h : a.Grows b) (inputs : Nat → Nat) {t : Nat} (ht : t < a.nodes.size) :
    b.value inputs t = a.value inputs t := by
  obtain ⟨more, h⟩ := h
  obtain ⟨rest, e⟩ := values_prefix inputs a.nodes.toList more
  simp only [Table.value, h, e, List.getD_eq_getElem?_getD]
  rw [List.getElem?_append_left (by simpa [length_values] using ht)]

theorem Table.Grows.node {a b : Table} (h : a.Grows b) {t : Nat} {node : Node} (ht : a.nodes[t]? = some node) : b.nodes[t]? = some node := by
  obtain ⟨more, h⟩ := h
  rw [← Array.getElem?_toList] at ht ⊢
  rw [h, List.getElem?_append_left (List.getElem?_eq_some_iff.mp ht).1, ht]

theorem Table.lt_of_node {a : Table} {t : Nat} {node : Node} (h : a.nodes[t]? = some node) : t < a.nodes.size :=
  (Array.getElem?_eq_some_iff.mp h).1

/-- What `Table.term` promises: a good table that has grown, and the node at the term. -/
theorem Table.term_spec {table : Table} (good : table.Good) {node : Node} (proper : node.Proper table.nodes.toList) :
    (table.term node).2.Good ∧ table.Grows (table.term node).2 ∧ (table.term node).2.nodes[(table.term node).1]? = some node := by
  have new : (Table.term.fresh table node).2.Good ∧ table.Grows (Table.term.fresh table node).2 ∧
      (Table.term.fresh table node).2.nodes[(Table.term.fresh table node).1]? = some node := by
    refine ⟨?_, ⟨[node], by simp [Table.term.fresh]⟩, by simp [Table.term.fresh]⟩
    intro t m hm
    simp only [Table.term.fresh, Array.getElem?_push] at hm
    split at hm
    · rename_i e; cases hm; subst e
      simpa [Table.term.fresh, List.take_append_of_le_length] using proper
    · have lt := (Array.getElem?_eq_some_iff.mp hm).1
      have := good t m hm
      have le : t ≤ table.nodes.toList.length := by rw [Array.length_toList]; omega
      simpa [Table.term.fresh, List.take_append_of_le_length le] using this
  unfold Table.term
  split
  · split
    · rename_i h; exact ⟨good, .refl _, h⟩
    · exact new
  · exact new

/-- The value of a term is the value of the node of the term. -/
theorem Table.value_node {table : Table} (inputs : Nat → Nat) {t : Nat} {node : Node}
    (h : table.nodes[t]? = some node) : table.value inputs t = node.value inputs (values inputs (table.nodes.toList.take t)) := by
  have ht : t < table.nodes.toList.length := by simpa using (Array.getElem?_eq_some_iff.mp h).1
  have e : table.nodes.toList = table.nodes.toList.take t ++ [node] ++ table.nodes.toList.drop (t + 1) := by
    have : table.nodes.toList[t] = node := by
      have := (Array.getElem?_eq_some_iff.mp h).2; simpa using this
    rw [← this, List.take_append_getElem ht, List.take_append_drop]
  obtain ⟨rest, p⟩ := values_prefix inputs (table.nodes.toList.take t ++ [node]) (table.nodes.toList.drop (t + 1))
  have len : (values inputs (table.nodes.toList.take t)).length = t := by
    rw [length_values, List.length_take]; omega
  have all : values inputs table.nodes.toList = values inputs (table.nodes.toList.take t) ++ (node.value inputs (values inputs (table.nodes.toList.take t)) :: rest) := by
    conv => lhs; rw [e, p, values_append]
    simp
  rw [Table.value, all, List.getD_eq_getElem?_getD, List.getElem?_append_right (by omega), len]
  simp

/-- An earlier term has one value in the start of the table and in the whole table. -/
theorem Table.value_take {table : Table} (inputs : Nat → Nat) {t c : Nat} {m : Node}
    (hc : (table.nodes.toList.take t)[c]? = some m) :
    (values inputs (table.nodes.toList.take t)).getD c 0 = table.value inputs c := by
  obtain ⟨rest, p⟩ := values_prefix inputs (table.nodes.toList.take t) (table.nodes.toList.drop t)
  rw [List.take_append_drop] at p
  have lt : c < (values inputs (table.nodes.toList.take t)).length := by
    rw [length_values]; exact (List.getElem?_eq_some_iff.mp hc).1
  simp only [Table.value, p, List.getD_eq_getElem?_getD, List.getElem?_append_left lt]

/-- A term of `two` has the value of the operation on the values of the two terms. -/
theorem Table.value_two {table : Table} (good : table.Good) (inputs : Nat → Nat) {t w a b : Nat} {op : Op}
    (h : table.nodes[t]? = some (.two op w a b)) :
    table.value inputs t = op.eval w (table.value inputs a) (table.value inputs b) % 256 ^ w := by
  obtain ⟨⟨m, hm, _⟩, ⟨m', hm', _⟩⟩ := good t _ h
  rw [table.value_node inputs h]
  simp only [Node.value]
  rw [Table.value_take inputs hm, Table.value_take inputs hm']

theorem Table.value_choice {table : Table} (good : table.Good) (inputs : Nat → Nat) {t w m a b : Nat}
    (h : table.nodes[t]? = some (.choice w m a b)) :
    table.value inputs t = (if table.value inputs m = 0 then table.value inputs b else table.value inputs a) % 256 ^ w := by
  obtain ⟨⟨n, hn⟩, ⟨m', hm, _⟩, ⟨m'', hm', _⟩⟩ := good t _ h
  rw [table.value_node inputs h]
  simp only [Node.value]
  rw [Table.value_take inputs hn, Table.value_take inputs hm, Table.value_take inputs hm']

theorem Table.value_flip {table : Table} (good : table.Good) (inputs : Nat → Nat) {t w a : Nat}
    (h : table.nodes[t]? = some (.flip w a)) : table.value inputs t = flipped w (table.value inputs a) := by
  obtain ⟨m, hm, _⟩ := good t _ h
  rw [table.value_node inputs h]
  simp only [Node.value]
  rw [Table.value_take inputs hm]

theorem Table.value_lt {table : Table} (inputs : Nat → Nat) {t : Nat} {node : Node} (h : table.nodes[t]? = some node) :
    table.value inputs t < 256 ^ node.width := by
  rw [table.value_node inputs h]
  cases node <;> exact Nat.mod_lt _ (Nat.pow_pos (by decide))

/-! ### Operations in one form

A minimum gives one answer for both orders of the values, and the minimum of two equal values is
the value. `Table.apply` uses both facts, so equal answers get one term. -/

theorem rank_inj {r : Ranking} {w a b : Nat} (ha : a < 256 ^ w) (hb : b < 256 ^ w) (h : r.rank w a = r.rank w b) : a = b := by
  cases r <;> simp only [Ranking.rank] at h
  · generalize 256 ^ w = p at ha hb h
    split at h <;> split at h <;> omega
  · omega

/-- Whether the order of the values changes nothing, and two equal values give the value. -/
def Op.symmetric : Op → Bool
  | .lower _ | .higher _ => true
  | .above _ => false

theorem Op.eval_comm {op : Op} (s : op.symmetric = true) {w a b : Nat} (ha : a < 256 ^ w) (hb : b < 256 ^ w) :
    op.eval w a b = op.eval w b a := by
  cases op with
  | above r => cases s
  | lower r =>
    simp only [Op.eval, Sortnet.lower]
    split <;> split <;> first | omega | rfl | exact rank_inj (r := r) (by assumption) (by assumption) (by omega)
  | higher r =>
    simp only [Op.eval, Sortnet.higher]
    split <;> split <;> first | omega | rfl | exact rank_inj (r := r) (by assumption) (by assumption) (by omega)

theorem Op.eval_self {op : Op} (s : op.symmetric = true) {w a : Nat} : op.eval w a a = a := by
  cases op with
  | above r => cases s
  | _ => simp [Op.eval, Sortnet.lower, Sortnet.higher]

theorem Op.eval_lt {op : Op} {w a b : Nat} (ha : a < 256 ^ w) (hb : b < 256 ^ w) : op.eval w a b < 256 ^ w := by
  have : 0 < 256 ^ w := Nat.pow_pos (by decide)
  cases op <;> simp only [Op.eval, Sortnet.lower, Sortnet.higher] <;> split <;> omega

/-- The number of the highest rank. -/
def Ranking.top (r : Ranking) (w : Nat) : Nat := match r with | .signed => 256 ^ w / 2 - 1 | .unsigned => 256 ^ w - 1
/-- The number of the lowest rank. -/
def Ranking.bottom (r : Ranking) (w : Nat) : Nat := match r with | .signed => 256 ^ w / 2 | .unsigned => 0

/-- `Ranking.top` and `Ranking.bottom` without a power for the widths of the keys. The compiler uses the fast
forms. -/
def topFast (r : Ranking) (w : Nat) : Nat := match r, w with
  | .signed, 1 => 127 | .signed, 2 => 32767 | .signed, 4 => 2147483647 | .signed, 8 => 9223372036854775807
  | .unsigned, 1 => 255 | .unsigned, 2 => 65535 | .unsigned, 4 => 4294967295 | .unsigned, 8 => 18446744073709551615
  | .signed, w => 256 ^ w / 2 - 1 | .unsigned, w => 256 ^ w - 1
def bottomFast (r : Ranking) (w : Nat) : Nat := match r, w with
  | .signed, 1 => 128 | .signed, 2 => 32768 | .signed, 4 => 2147483648 | .signed, 8 => 9223372036854775808
  | .signed, w => 256 ^ w / 2 | .unsigned, _ => 0

@[csimp] theorem top_fast : @Ranking.top = @topFast := by
  funext r w; cases r <;> simp only [Ranking.top, topFast] <;> split <;> simp_all
@[csimp] theorem bottom_fast : @Ranking.bottom = @bottomFast := by
  funext r w; cases r <;> simp only [Ranking.bottom, bottomFast] <;> split <;> simp_all

theorem even_pow {w : Nat} (hw : 0 < w) : 2 * (256 ^ w / 2) = 256 ^ w := by
  obtain ⟨v, rfl⟩ : ∃ v, w = v + 1 := ⟨w - 1, by omega⟩
  rw [Nat.pow_succ]; omega

theorem rank_top {r : Ranking} {w a : Nat} (hw : 0 < w) (ha : a < 256 ^ w) : r.rank w a ≤ r.rank w (r.top w) := by
  have := even_pow hw
  cases r
  · have e : Ranking.top .signed w = 256 ^ w / 2 - 1 := rfl
    generalize Ranking.top .signed w = t at e ⊢
    simp only [Ranking.rank]
    split <;> split <;> omega
  · simp only [Ranking.rank, Ranking.top]; omega

theorem rank_bottom {r : Ranking} {w a : Nat} (hw : 0 < w) (_ha : a < 256 ^ w) : r.rank w (r.bottom w) ≤ r.rank w a := by
  have := even_pow hw
  cases r
  · have e : Ranking.bottom .signed w = 256 ^ w / 2 := rfl
    generalize Ranking.bottom .signed w = t at e ⊢
    simp only [Ranking.rank]
    split <;> split <;> omega
  · simp only [Ranking.rank, Ranking.bottom]; omega

theorem top_lt {r : Ranking} {w : Nat} : r.top w < 256 ^ w := by
  have : 0 < 256 ^ w := Nat.pow_pos (by decide)
  cases r <;> simp only [Ranking.top] <;> omega

theorem bottom_lt {r : Ranking} {w : Nat} : r.bottom w < 256 ^ w := by
  have : 0 < 256 ^ w := Nat.pow_pos (by decide)
  cases r <;> simp only [Ranking.bottom] <;> omega

/-- A compare with the highest or the lowest number leaves one of the two values. -/
theorem extremes {r : Ranking} {w a : Nat} (hw : 0 < w) (ha : a < 256 ^ w) :
    Sortnet.lower r w a (r.top w) = a ∧ Sortnet.lower r w a (r.bottom w) = r.bottom w ∧
    Sortnet.higher r w a (r.top w) = r.top w ∧ Sortnet.higher r w a (r.bottom w) = a := by
  have t := rank_top (r := r) hw ha
  have b := rank_bottom (r := r) hw ha
  simp only [Sortnet.lower, Sortnet.higher]
  refine ⟨by rw [ite_eq_right (by omega)], ?_, by rw [ite_eq_right (by omega)], ?_⟩ <;> split
  · rfl
  · exact rank_inj (r := r) ha bottom_lt (by omega)
  · rfl
  · exact (rank_inj (r := r) ha bottom_lt (by omega)).symm

/-- The width of a term. -/
def Table.widthOf (table : Table) (t : Nat) : Option Nat := table.nodes[t]?.map Node.width

/-- Which of the two terms a compare with the number at `b` leaves: the first one for `true`. A
compare with the highest or the lowest number of a type is known. -/
def Table.known (table : Table) (op : Op) (width b : Nat) : Option Bool :=
  match op, table.nodes[b]? with
  | .lower r, some (.const v _) => if width = 0 then none else if v = r.top width then some true else if v = r.bottom width then some false else none
  | .higher r, some (.const v _) => if width = 0 then none else if v = r.top width then some false else if v = r.bottom width then some true else none
  | _, _ => none

/-- The term of an operation on two terms. -/
def Table.apply (table : Table) (op : Op) (width a b : Nat) : Nat × Table :=
  if op.symmetric then
    if a = b ∨ table.known op width b = some true ∨ table.known op width a = some false then (a, table)
    else if table.known op width b = some false ∨ table.known op width a = some true then (b, table)
    else table.term (.two op width (min a b) (max a b))
  else table.term (.two op width a b)

theorem Table.known_spec {table : Table} {op : Op} {width a b : Nat} {first : Bool} (h : table.known op width b = some first)
    (hb : table.widthOf b = some width) (inputs : Nat → Nat) (ha : table.value inputs a < 256 ^ width) :
    op.eval width (table.value inputs a) (table.value inputs b) = if first then table.value inputs a else table.value inputs b := by
  obtain ⟨nb, hnb, wb⟩ := Option.map_eq_some_iff.mp hb
  unfold Table.known at h
  rw [hnb] at h
  have value : ∀ v w', nb = .const v w' → v < 256 ^ width → table.value inputs b = v := by
    intro v w' e lt
    subst e
    rw [table.value_node inputs hnb]
    have : w' = width := wb
    simp only [Node.value, this, Nat.mod_eq_of_lt lt]
  have pick : ∀ (r : Ranking) (v w' : Nat) (yes no : Bool), some nb = some (.const v w') →
      (if width = 0 then none else if v = r.top width then some yes else if v = r.bottom width then some no else none) = some first →
      (0 < width ∧ table.value inputs b = r.top width ∧ first = yes) ∨ (0 < width ∧ table.value inputs b = r.bottom width ∧ first = no) := by
    intro r v w' yes no e own
    clear h
    have e : nb = .const v w' := Option.some.inj e
    split at own
    · cases own
    · rename_i hw
      split at own
      · rename_i top; cases own; exact .inl ⟨by omega, by rw [value v w' e (top ▸ top_lt), top], rfl⟩
      · split at own
        · rename_i bottom; cases own; exact .inr ⟨by omega, by rw [value v w' e (bottom ▸ bottom_lt), bottom], rfl⟩
        · cases own
  split at h
  · rename_i r v w' e
    rcases pick r v w' true false e h with ⟨hw, vb, rfl⟩ | ⟨hw, vb, rfl⟩ <;> rw [vb]
    · exact (extremes hw ha).1
    · exact (extremes hw ha).2.1
  · rename_i r v w' e
    rcases pick r v w' false true e h with ⟨hw, vb, rfl⟩ | ⟨hw, vb, rfl⟩ <;> rw [vb]
    · exact (extremes hw ha).2.2.1
    · exact (extremes hw ha).2.2.2
  · cases h

theorem Table.apply_spec {table : Table} (good : table.Good) {op : Op} {width a b : Nat}
    (ha : table.widthOf a = some width) (hb : table.widthOf b = some width) :
    (table.apply op width a b).2.Good ∧ table.Grows (table.apply op width a b).2 ∧
    (table.apply op width a b).2.widthOf (table.apply op width a b).1 = some width ∧
    ∀ inputs, (table.apply op width a b).2.value inputs (table.apply op width a b).1
      = op.eval width (table.value inputs a) (table.value inputs b) := by
  obtain ⟨na, hna, wa⟩ := Option.map_eq_some_iff.mp ha
  obtain ⟨nb, hnb, wb⟩ := Option.map_eq_some_iff.mp hb
  have la := fun inputs => by have := table.value_lt inputs hna; rwa [wa] at this
  have lb := fun inputs => by have := table.value_lt inputs hnb; rwa [wb] at this
  have both : ∀ c, c = a ∨ c = b → ∃ m : Node, table.nodes.toList[c]? = some m ∧ m.width = width := by
    rintro c (rfl | rfl)
    · exact ⟨na, by simpa using hna, wa⟩
    · exact ⟨nb, by simpa using hnb, wb⟩
  -- A new term on the two terms, in either order.
  have new : ∀ x y, ((x = a ∧ y = b) ∨ (op.symmetric = true ∧ x = b ∧ y = a)) →
      (table.term (.two op width x y)).2.Good ∧ table.Grows (table.term (.two op width x y)).2 ∧
      (table.term (.two op width x y)).2.widthOf (table.term (.two op width x y)).1 = some width ∧
      ∀ inputs, (table.term (.two op width x y)).2.value inputs (table.term (.two op width x y)).1
        = op.eval width (table.value inputs a) (table.value inputs b) := by
    intro x y hxy
    have proper : (Node.two op width x y).Proper table.nodes.toList := ⟨both _ (by omega), both _ (by omega)⟩
    obtain ⟨good', grows, node⟩ := table.term_spec good proper
    refine ⟨good', grows, by rw [Table.widthOf, node]; rfl, fun inputs => ?_⟩
    rw [Table.value_two good' inputs node]
    rcases hxy with ⟨rfl, rfl⟩ | ⟨s, rfl, rfl⟩
    · rw [grows.value inputs (Table.lt_of_node hna), grows.value inputs (Table.lt_of_node hnb),
        Nat.mod_eq_of_lt (Op.eval_lt (la inputs) (lb inputs))]
    · rw [grows.value inputs (Table.lt_of_node hna), grows.value inputs (Table.lt_of_node hnb),
        Nat.mod_eq_of_lt (Op.eval_lt (lb inputs) (la inputs)), Op.eval_comm s (la inputs) (lb inputs)]
  unfold Table.apply
  split
  · rename_i s
    split
    · rename_i h
      refine ⟨good, .refl _, ha, fun inputs => ?_⟩
      rcases h with e | h | h
      · subst e; exact (Op.eval_self s).symm
      · rw [Table.known_spec h hb inputs (la inputs)]; rfl
      · rw [Op.eval_comm s (la inputs) (lb inputs), Table.known_spec h ha inputs (lb inputs)]; rfl
    · split
      · rename_i h
        refine ⟨good, .refl _, hb, fun inputs => ?_⟩
        rcases h with h | h
        · rw [Table.known_spec h hb inputs (la inputs)]; rfl
        · rw [Op.eval_comm s (la inputs) (lb inputs), Table.known_spec h ha inputs (lb inputs)]; rfl
      · apply new
        rcases Nat.le_total a b with h | h
        · exact .inl ⟨Nat.min_eq_left h, Nat.max_eq_right h⟩
        · exact .inr ⟨s, Nat.min_eq_right h, Nat.max_eq_left h⟩
  · exact new a b (.inl ⟨rfl, rfl⟩)

theorem Table.Grows.widthOf {a b : Table} (h : a.Grows b) {t w : Nat} (ht : a.widthOf t = some w) : b.widthOf t = some w := by
  obtain ⟨node, hn, hw⟩ := Option.map_eq_some_iff.mp ht
  rw [Table.widthOf, h.node hn]; exact congrArg some hw

theorem Table.lt_of_width {a : Table} {t w : Nat} (ht : a.widthOf t = some w) : t < a.nodes.size := by
  obtain ⟨node, hn, _⟩ := Option.map_eq_some_iff.mp ht
  exact Table.lt_of_node hn

/-! ### The highest bit

An instruction set without an unsigned compare exchanges the highest bit of both values and compares
the results as signed numbers. -/

theorem flipped_flipped {w v : Nat} (hw : 0 < w) (hv : v < 256 ^ w) : flipped w (flipped w v) = v := by
  have := even_pow hw
  simp only [flipped]
  rw [Nat.mod_add_mod, show v + 256 ^ w / 2 + 256 ^ w / 2 = v + 256 ^ w by omega, Nat.add_mod_right, Nat.mod_eq_of_lt hv]

theorem rank_flipped {w v : Nat} (hw : 0 < w) (hv : v < 256 ^ w) :
    Ranking.signed.rank w (flipped w v) = Ranking.unsigned.rank w v - ((256 ^ w / 2 : Nat) : Int) := by
  have := even_pow hw
  by_cases h : v < 256 ^ w / 2
  · have e : flipped w v = v + 256 ^ w / 2 := Nat.mod_eq_of_lt (by omega)
    generalize flipped w v = u at e ⊢
    simp only [Ranking.rank]
    split <;> omega
  · have e : flipped w v = v - 256 ^ w / 2 := by
      rw [flipped, show v + 256 ^ w / 2 = (v - 256 ^ w / 2) + 256 ^ w by omega, Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
    generalize flipped w v = u at e ⊢
    simp only [Ranking.rank]
    split <;> omega

/-- The term of a term with the highest bit exchanged. -/
def Table.flip (table : Table) (w t : Nat) : Nat × Table :=
  match table.nodes[t]? with
  | some (.flip v a) => if v = w then (a, table) else table.term (.flip w t)
  | _ => table.term (.flip w t)

theorem Table.flip_spec {table : Table} (good : table.Good) {w t : Nat} (hw : 0 < w) (ht : table.widthOf t = some w) :
    (table.flip w t).2.Good ∧ table.Grows (table.flip w t).2 ∧ (table.flip w t).2.widthOf (table.flip w t).1 = some w ∧
    ∀ inputs, (table.flip w t).2.value inputs (table.flip w t).1 = flipped w (table.value inputs t) := by
  obtain ⟨n, hn, wn⟩ := Option.map_eq_some_iff.mp ht
  have new : (table.term (.flip w t)).2.Good ∧ table.Grows (table.term (.flip w t)).2 ∧
      (table.term (.flip w t)).2.widthOf (table.term (.flip w t)).1 = some w ∧
      ∀ inputs, (table.term (.flip w t)).2.value inputs (table.term (.flip w t)).1 = flipped w (table.value inputs t) := by
    obtain ⟨good', grows, node⟩ := table.term_spec good (node := .flip w t) ⟨n, by simpa using hn, wn⟩
    exact ⟨good', grows, by rw [Table.widthOf, node]; rfl, fun inputs => by
      rw [Table.value_flip good' inputs node, grows.value inputs (Table.lt_of_node hn)]⟩
  unfold Table.flip
  split
  · rename_i v a h
    split
    · rename_i e; subst e
      obtain ⟨m, hm, wm⟩ := good t _ h
      have hm : table.nodes[a]? = some m := by
        rw [List.getElem?_take] at hm; split at hm
        · simpa using hm
        · cases hm
      refine ⟨good, .refl _, by rw [Table.widthOf, hm]; exact congrArg some wm, fun inputs => ?_⟩
      have := table.value_lt inputs hm
      rw [wm] at this
      rw [Table.value_flip good inputs h, flipped_flipped hw this]
    · exact new
  · exact new

/-- The term before the exchange of the highest bit, where the table knows the term. -/
def Table.unflip (table : Table) (w t : Nat) : Option (Nat × Table) :=
  match table.nodes[t]? with
  | some (.flip v a) => if v = w then some (a, table) else none
  | some (.const c v) => if v = w then some (table.term (.const (flipped w c) w)) else none
  | _ => none

theorem Table.unflip_spec {table : Table} (good : table.Good) {w t : Nat} {out : Nat × Table} (hw : 0 < w) (h : table.unflip w t = some out) :
    out.2.Good ∧ table.Grows out.2 ∧ out.2.widthOf out.1 = some w ∧ ∀ inputs, table.value inputs t = flipped w (out.2.value inputs out.1) := by
  unfold Table.unflip at h
  split at h
  · rename_i v a hn
    split at h
    · rename_i e; subst e; cases h
      obtain ⟨m, hm, wm⟩ := good t _ hn
      have hm : table.nodes[a]? = some m := by
        rw [List.getElem?_take] at hm; split at hm
        · simpa using hm
        · cases hm
      exact ⟨good, .refl _, by rw [Table.widthOf, hm]; exact congrArg some wm, fun inputs => Table.value_flip good inputs hn⟩
    · cases h
  · rename_i c v hn
    split at h
    · rename_i e; subst e; cases h
      obtain ⟨good', grows, node⟩ := table.term_spec good (node := .const (flipped v c) v) trivial
      refine ⟨good', grows, by rw [Table.widthOf, node]; rfl, fun inputs => ?_⟩
      have positive : 0 < 256 ^ v := Nat.pow_pos (by decide)
      rw [table.value_node inputs hn, Table.value_node inputs node]
      simp only [Node.value]
      have e : flipped v c = flipped v (c % 256 ^ v) := by simp only [flipped, Nat.mod_add_mod]
      rw [e, Nat.mod_eq_of_lt (show flipped v (c % 256 ^ v) < 256 ^ v from Nat.mod_lt _ positive),
        flipped_flipped hw (Nat.mod_lt _ positive)]
    · cases h
  · cases h

/-- Whether the term is a term with the highest bit exchanged. -/
def Table.isFlip (table : Table) (t : Nat) : Bool := match table.nodes[t]? with | some (.flip ..) => true | _ => false

/-- The term of an operation on two terms, where a signed compare of two values with the highest bit
exchanged becomes the unsigned compare of the values. -/
def Table.operate (table : Table) (op : Op) (width a b : Nat) : Nat × Table :=
  if op = .above .signed ∧ 0 < width ∧ (table.isFlip a ∨ table.isFlip b) then
    match table.unflip width a with
    | none => table.apply op width a b
    | some (x, middle) => match middle.unflip width b with
      | none => table.apply op width a b
      | some (y, last) => last.apply (.above .unsigned) width x y
  else table.apply op width a b

theorem Table.operate_spec {table : Table} (good : table.Good) {op : Op} {width a b : Nat}
    (ha : table.widthOf a = some width) (hb : table.widthOf b = some width) :
    (table.operate op width a b).2.Good ∧ table.Grows (table.operate op width a b).2 ∧
    (table.operate op width a b).2.widthOf (table.operate op width a b).1 = some width ∧
    ∀ inputs, (table.operate op width a b).2.value inputs (table.operate op width a b).1
      = op.eval width (table.value inputs a) (table.value inputs b) := by
  unfold Table.operate
  split
  · rename_i h; obtain ⟨rfl, hw, _⟩ := h
    split
    · exact table.apply_spec good ha hb
    · rename_i x middle hx
      split
      · exact table.apply_spec good ha hb
      · rename_i y last hy
        obtain ⟨g1, gr1, w1, v1⟩ := table.unflip_spec good hw hx
        obtain ⟨g2, gr2, w2, v2⟩ := middle.unflip_spec g1 hw hy
        obtain ⟨g3, gr3, w3, v3⟩ := last.apply_spec g2 (op := .above .unsigned) (gr2.widthOf w1) w2
        refine ⟨g3, gr1.trans (gr2.trans gr3), w3, fun inputs => ?_⟩
        obtain ⟨nx, hnx, wx⟩ := Option.map_eq_some_iff.mp w1
        obtain ⟨ny, hny, wy⟩ := Option.map_eq_some_iff.mp w2
        have lx := middle.value_lt inputs hnx; rw [wx] at lx
        have ly := last.value_lt inputs hny; rw [wy] at ly
        have vb := v2 inputs
        rw [gr1.value inputs (Table.lt_of_width hb)] at vb
        rw [v3 inputs, v1 inputs, vb, gr2.value inputs (Table.lt_of_width w1)]
        dsimp only at lx ly ⊢
        simp only [Op.eval]
        rw [rank_flipped hw lx, rank_flipped hw ly]
        congr 1
        apply propext; omega
  · exact table.apply_spec good ha hb

/-! ### The numbers of a loop -/

/-- The numbers of a call for many arrays: the count of the arrays, the stride of each row of arrays as a
count of values, and the number of the array that the function works on. -/
structure Turn where
  count : Nat
  stride : Nat → Nat
  turn : Nat

/-- A number that depends on the call or on the turn of the loop. -/
inductive Amount where
  | count
  | stride (array : Nat)
  /-- The number of the turn, or of the next turn with `more`. -/
  | turn (more : Bool)
  /-- The number of the turn times the stride. -/
  | offset (array : Nat) (more : Bool)
  deriving DecidableEq, Repr, Inhabited

def Amount.value (turn : Turn) : Amount → Nat
  | .count => turn.count
  | .stride array => turn.stride array
  | .turn more => turn.turn + more.toNat
  | .offset array more => (turn.turn + more.toNat) * turn.stride array

/-! ### Bytes -/

/-- A byte of the symbolic machine. -/
inductive SByte where
  /-- A byte that every run knows. -/
  | known (byte : MByte)
  /-- The byte `part` of a term. -/
  | part (term part : Nat)
  /-- The byte `part` of a number of the loop times `factor`. -/
  | loop (amount : Amount) (factor part : Nat)
  /-- Some number, and no part of an address. -/
  | any
  /-- A byte that a listing may move and may not use. -/
  | unknown
  deriving DecidableEq, Repr, Inhabited

/-- The symbolic byte stands for the byte. -/
def Stands (turn : Turn) (inputs : Nat → Nat) (table : Table) : SByte → MByte → Prop
  | .known v, b => b = v
  | .part t i, b => t < table.nodes.size ∧ b = .num (byteOf (table.value inputs t) i)
  | .loop amount factor i, b => b = .num (byteOf (factor * amount.value turn % 2 ^ 64) i)
  | .any, b => ∃ v, b = .num v
  | .unknown, _ => True

/-- The byte, where the byte is a number that every run knows. -/
def SByte.number : SByte → Option UInt8
  | .known (.num v) => some v
  | _ => none

/-- Whether every run has a number at the byte, and no part of an address. -/
def SByte.isNumber : SByte → Bool
  | .known (.num _) | .part .. | .any => true
  | _ => false

/-- The term whose bytes stand in a row in `bytes`. -/
def termOf (table : Table) (width : Nat) (bytes : List SByte) : Option Nat :=
  match bytes with
  | .part t _ :: _ =>
    if bytes = (List.range width).map (.part t) ∧ table.widthOf t = some width then some t else none
  | _ => none

/-- Whether `bytes` holds the bytes `i`, `i + 1` and so on of the term `t`, `count` bytes in all. -/
def isRow (t : Nat) : Nat → Nat → List SByte → Bool
  | _, 0, [] => true
  | i, count + 1, .part u j :: bytes => u == t && j == i && isRow t (i + 1) count bytes
  | _, _, _ => false

theorem isRow_iff (t : Nat) : ∀ (count i : Nat) (bytes : List SByte), isRow t i count bytes = true ↔ bytes = (List.range count).map fun k => .part t (i + k)
  | 0, i, [] => by simp [isRow]
  | 0, i, b :: bytes => by simp [isRow]
  | count + 1, i, [] => by simp [isRow, List.range_succ_eq_map]
  | count + 1, i, b :: bytes => by
    have own := isRow_iff t count (i + 1) bytes
    have e : (fun k => SByte.part t (i + 1 + k)) = fun k => SByte.part t (i + (k + 1)) := by funext k; congr 1; omega
    rw [e] at own
    cases b <;> simp [isRow, List.range_succ_eq_map, own, Function.comp_def, and_assoc]

/-- `termOf` without a new list. The compiler uses the fast form. -/
def termOfFast (table : Table) (width : Nat) (bytes : List SByte) : Option Nat :=
  match bytes with
  | .part t _ :: _ => if isRow t 0 width bytes && table.widthOf t == some width then some t else none
  | _ => none

@[csimp] theorem termOf_fast : @termOf = @termOfFast := by
  funext table width bytes
  unfold termOf termOfFast
  split
  · simp only [Bool.and_eq_true, isRow_iff, Nat.zero_add, beq_iff_eq]
  · rfl

theorem termOf_bytes {table : Table} {width t : Nat} {bytes : List SByte} (h : termOf table width bytes = some t) :
    bytes = (List.range width).map (.part t) := by
  unfold termOf at h
  split at h
  · split at h
    · rename_i ok; cases h; exact ok.1
    · cases h
  · cases h

/-- The term with the highest bit exchanged whose bytes the lane holds: the highest byte belongs to
the term, and every other byte is a byte of the term before the exchange too. -/
def flipOf (table : Table) (width : Nat) (bytes : List SByte) : Option Nat :=
  match bytes.getLast? with
  | some (.part t _) => match table.nodes[t]? with
    | some (.flip w a) =>
      if w = width ∧ 0 < width ∧ bytes = (List.range (width - 1)).map (.part a) ++ [.part t (width - 1)] then some t else none
    | _ => none
  | _ => none

/-- The term of a lane: the term whose bytes the lane holds, or the term of a number. -/
def laneTerm (table : Table) (width : Nat) (bytes : List SByte) : Option (Nat × Table) :=
  match termOf table width bytes with
  | some t => some (t, table)
  | none => match flipOf table width bytes with
    | some t => some (t, table)
    | none => match bytes.mapM SByte.number with
      | some own => if own.length = width then some (table.term (.const (ofBytes own) width)) else none
      | none => none

/-- The bytes of a lane with the term `t`: numbers, where the term is a number. -/
def laneBytes (table : Table) (width t : Nat) : List SByte :=
  match table.nodes[t]? with
  | some (.const c w) => if w = width then (toBytes width (c % 256 ^ width)).map fun v => .known (.num v) else (List.range width).map (.part t)
  | _ => (List.range width).map (.part t)

/-- The term of a choice between the terms `p` and `q` by the compare at the term `m`: the maximum or
the minimum where the compare compares the two terms, and a new term elsewhere. -/
def chooseTerm (table : Table) (r : Ranking) (w m x y p q : Nat) : Nat × Table :=
  if p = q then (p, table)
  else if p = x ∧ q = y then table.apply (.higher r) w p q
  else if p = y ∧ q = x then table.apply (.lower r) w q p
  else table.term (.choice w m p q)

/-- The bytes that `pick` gives: `mask` is a byte of a compare or a number. The bytes of the choice are
a whole lane, or a part of two lanes. -/
def pickBytes (width : Nat) (mask : SByte) (yes no : List SByte) (table : Table) : Option (List SByte × Table) :=
  match mask with
  | .known (.num v) => some (if 128 ≤ v.toNat then yes else no, table)
  | .part m i => match table.nodes[m]? with
    | some (.two (.above r) w x y) =>
      if i < w then
        if width = w then do
          let (p, table) ← laneTerm table w yes
          let (q, table) ← laneTerm table w no
          let (t, table) := chooseTerm table r w m x y p q
          return (laneBytes table w t, table)
        else match yes, no with
          | .part p j :: _, .part q _ :: _ =>
            if yes = (List.range width).map (fun k => .part p (j + k)) ∧ no = (List.range width).map (fun k => .part q (j + k)) ∧
                table.widthOf p = some w ∧ table.widthOf q = some w then
              let (t, table) := chooseTerm table r w m x y p q
              some ((List.range width).map (fun k => .part t (j + k)), table)
            else none
          | _, _ => none
      else none
    | _ => none
  | _ => none

/-- What an operation leaves of a byte `b` beside the known byte `a`: a known byte, or the byte `b`. -/
def besideKnown (op : Bitwise) (a : UInt8) : Option (Option UInt8) :=
  match op with
  | .and => if a = 0 then some (some 0) else if a = 255 then some none else none
  | .or => if a = 0 then some none else if a = 255 then some (some 255) else none
  | .xor => if a = 0 then some none else none
  | .andNot => if a = 255 then some (some 0) else if a = 0 then some none else none

/-- The byte of an operation on bits, where one byte is known and leaves the other byte or a number,
or where both bytes are one byte. -/
def bitsByte (op : Bitwise) (a b : SByte) : Option SByte :=
  if a = b ∧ (op = .and ∨ op = .or) then (match a with | .part t i => some (.part t i) | .known (.num v) => some (.known (.num v)) | _ => none) else
  match a, b with
  | .known (.num a), .known (.num b) => some (.known (.num (op.eval a b)))
  | .known (.num a), .part t i => (besideKnown op a).map fun | some v => .known (.num v) | none => .part t i
  | .part t i, .known (.num b) =>
    if op = .andNot then (if b = 0 then some (.known (.num 0)) else none)
    else (besideKnown op b).map fun | some v => .known (.num v) | none => .part t i
  | _, _ => none

/-- The byte of an exclusive or that exchanges the highest bit of a term. -/
def flipByte (op : Bitwise) (a b : SByte) (table : Table) : Option (SByte × Table) :=
  match op, a, b with
  | .xor, .part t i, .known (.num 128) | .xor, .known (.num 128), .part t i => match table.widthOf t with
    | some w => if i + 1 = w then let (f, table) := table.flip w t; some (.part f i, table) else none
    | none => none
  | _, _, _ => none

/-- The bytes of an operation on two lanes that hold terms. -/
def twoTerms (op : Op) (width : Nat) (a b : List SByte) (table : Table) : Option (List SByte × Table) := do
  let (a, table) ← laneTerm table width a
  let (b, table) ← laneTerm table width b
  let (t, table) := table.operate op width a b
  return (laneBytes table width t, table)

/-- Whether a lane holds a term or a number. -/
def isLane (table : Table) (width : Nat) (bytes : List SByte) : Bool :=
  (termOf table width bytes).isSome || (flipOf table width bytes).isSome || bytes.all (·.number.isSome)

/-- A word of the symbolic machine: a word that every run knows, or a number of the loop times a factor. -/
inductive SWord where
  | known (word : Word)
  | loop (amount : Amount) (factor : Nat)

def SWord.word (turn : Turn) : SWord → Word
  | .known word => word
  | .loop amount factor => .num (factor * amount.value turn % 2 ^ 64)

def swordOf (bytes : List SByte) : Option SWord :=
  match bytes with
  | .loop amount factor _ :: _ => if bytes = (List.range 8).map (.loop amount factor) then some (.loop amount factor) else none
  | _ => do return .known (← wordOf (← bytes.mapM fun | .known v => some v | _ => none))

/-- The word in a register. -/
def symbolicWord (units : Units SByte) (spot : Spot) : Option SWord := do swordOf (← units.reads spot 8)

def symbolicInput (units : Units SByte) : Input → Option SWord
  | .at_ spot => symbolicWord units spot
  | .number value => some (.known (.num value))

/-- Arithmetic on the numbers of a loop: the next turn, the offset of the next turn, a stride in bytes in
place of a stride in values, and an offset as a product. -/
def loopSum (op : WordOp) (a b : SWord) : Option (Amount × Nat) :=
  match op, a, b with
  | .add, .loop (.turn false) 1, .known (.num 1) => some (.turn true, 1)
  | .add, .loop (.offset a false) f, .loop (.stride b) g => if a = b ∧ f = g then some (.offset a true, f) else none
  | .add, .loop (.stride a) f, .loop (.stride b) g => if a = b then some (.stride a, f + g) else none
  | .left, .loop (.stride a) f, .known (.num k) => if k < 64 then some (.stride a, f * 2 ^ k) else none
  | .times, .loop (.turn more) 1, .loop (.stride a) g => some (.offset a more, g)
  | _, _, _ => none

/-- The rows of arrays that a loop visits: the unit `arrayUnit + k` belongs to the row `k`. A row has the
number of the stride and the bytes of a value. -/
abbrev Visits := List (Nat × Nat)

/-- The row of a unit. -/
def Visits.row (visits : Visits) (unit : Nat) : Option (Nat × Nat) :=
  if arrayUnit ≤ unit ∧ unit ≠ Sortnet.nowhere.1 then visits[unit - arrayUnit]? else none

/-- The place of an address. An array of a loop has an address that moves with the turn, and the place counts
from the first byte of the array of the turn. -/
def symbolicPlace (visits : Visits) (address : Address) (units : Units SByte) : Option Spot := do
  let first := address.base.bind fun unit => if unit < arrayUnit then symbolicWord units (unit, 0) else none
  let second := address.index.bind fun own => if own.1 < arrayUnit then symbolicWord units (own.1, 0) else none
  let moving (unit : Nat) (place : Int) (array size : Nat) : Option Spot :=
    let place := place + address.distance
    if visits.row unit = some (array, size) ∧ 0 ≤ place then some (unit, place.toNat) else none
  match address.constant, address.index, first, second with
  | none, some (_, scale), some (.known (.addr unit place)), some (.loop (.offset array false) factor) => moving unit place array (factor * scale)
  | none, some (_, 1), some (.loop (.offset array false) factor), some (.known (.addr unit place)) => moving unit place array factor
  | _, _, _, _ =>
    let known (word : Option SWord) : Option Word := word.bind fun | .known word => some word | _ => none
    let spot ← address.spot (known first) (known second)
    if (visits.row spot.1).isNone then some spot else none

/-- The bytes that a source gives on the symbolic machine. An operation on lanes that hold no terms gives
some numbers: a sort of fewer values than the lanes of a register can leave the last lanes open. The
question whether the lanes hold terms comes first, because a table that a later branch still needs would be
copied at every operation. -/
def symbolicWork (source : Source) (units : Units SByte) (table : Table) : Option (List SByte × Table) :=
  match source with
  | .copy from_ count => do return (← units.reads from_ count, table)
  | .fill bytes => some (bytes.map .known, table)
  | .two op width a b => do
    let a ← units.reads a width
    let b ← units.reads b width
    if isLane table width a && isLane table width b then twoTerms op width a b table
    else if a.all SByte.isNumber && b.all SByte.isNumber then some ((List.range width).map fun _ => .any, table) else none
  | .pick width mask yes no => do
    pickBytes width (← units.read mask) (← units.reads yes width) (← units.reads no width) table
  | .bits op a b => do
    let a ← units.read a
    let b ← units.read b
    match bitsByte op a b with
    | some out => return ([out], table)
    | none => do
      let (out, table) ← flipByte op a b table
      return ([out], table)
  | .word op a b => do
    let a ← symbolicWord units a
    let b ← symbolicInput units b
    match a, b with
    | .known a, .known b => return ((← arithmetic op a b).bytes.map .known, table)
    | a, b => do
      let (amount, factor) ← loopSum op a b
      return ((List.range 8).map (.loop amount factor), table)
  | .compare a b => do
    match ← symbolicWord units a, ← symbolicInput units b with
    | .known (.num a), .known (.num b) => some ((comparison a b).map .known, table)
    | _, _ => none
  | .compute function inputs => do
    let rows ← inputs.mapM fun (spot, count) => do (← units.reads spot count).mapM fun | .known v => some v | _ => none
    return ((← function rows).map .known, table)

/-- The symbolic machine of a loop that visits rows of arrays. Without rows, the machine runs a function for one call. -/
def symbolic (visits : Visits) : Kind SByte Table where
  known | .known v => some v | _ => none
  place := symbolicPlace visits
  work := symbolicWork

/-! ### The symbolic machine stands for the real machine -/

theorem ofBytes_toBytes (value : Nat) : ∀ width, ofBytes (toBytes width value) = value % 256 ^ width := by
  have key : ∀ width value, ofBytes (toBytes width value) = value % 256 ^ width := by
    intro width
    induction width with
    | zero => intro value; simp [toBytes, ofBytes, Nat.mod_one]
    | succ width ih =>
      intro value
      have e : toBytes (width + 1) value = byteOf value 0 :: toBytes width (value / 256) := by
        simp only [toBytes, List.range_succ_eq_map, List.map_cons, List.map_map]
        congr 1
        apply List.map_congr_left; intro i _
        simp only [Function.comp, byteOf]
        rw [Nat.div_div_eq_div_mul, Nat.pow_succ']
      rw [e]
      simp only [ofBytes, ih, byteOf, Nat.pow_zero, Nat.div_one]
      rw [Nat.pow_succ', Nat.mod_mul]
      simp
  exact fun width => key width value

theorem laneOf_num (bytes : List UInt8) : laneOf (bytes.map .num) = some (ofBytes bytes) := by
  have : (bytes.map MByte.num).mapM MByte.number = some bytes := by
    induction bytes with
    | nil => rfl
    | cons b bytes ih => rw [List.map_cons, List.mapM_cons, ih]; rfl
  rw [laneOf, this]
  rfl

theorem Each.of_map {R : A → B → Prop} {f : S → A} {g : S → B} : ∀ {l : List S}, (∀ s ∈ l, R (f s) (g s)) → Each R (l.map f) (l.map g)
  | [], _ => .nil
  | s :: l, h => .cons (h s (by simp)) (Each.of_map fun s hs => h s (by simp [hs]))

theorem Each.stands_parts {turn : Turn} {inputs : Nat → Nat} {table : Table} {t : Nat} : ∀ {l : List Nat} {bytes : List MByte},
    Each (Stands turn inputs table) (l.map (.part t)) bytes → bytes = l.map fun i => MByte.num (byteOf (table.value inputs t) i)
  | [], _, h => by cases h; rfl
  | i :: l, _, h => by
    cases h with
    | cons r rest => rw [List.map_cons, r.2, rest.stands_parts]

/-- A lane that holds a term holds the value of the term. -/
theorem lane_of_term {turn : Turn} {inputs : Nat → Nat} {table : Table} {width t : Nat} {bytes : List SByte} {bytes' : List MByte}
    (h : termOf table width bytes = some t) (each : Each (Stands turn inputs table) bytes bytes') :
    laneOf bytes' = some (table.value inputs t) ∧ table.widthOf t = some width := by
  unfold termOf at h
  split at h
  · split at h
    · rename_i t' _ _ ok
      cases h
      obtain ⟨e, whole⟩ := ok
      obtain ⟨node, hn, hw⟩ := Option.map_eq_some_iff.mp whole
      refine ⟨?_, whole⟩
      rw [e] at each
      rw [each.stands_parts]
      have : (List.range width).map (fun i => MByte.num (byteOf (table.value inputs t) i)) = (toBytes width (table.value inputs t)).map .num := by
        simp [toBytes]
      rw [this, laneOf_num, ofBytes_toBytes, Nat.mod_eq_of_lt]
      have := table.value_lt inputs hn
      rwa [hw] at this
    · cases h
  · cases h


/-- A row of numbers stands for the numbers alone. -/
theorem numbers_stand {turn : Turn} {inputs : Nat → Nat} {table : Table} : ∀ {bytes : List SByte} {own : List UInt8} {bytes' : List MByte},
    bytes.mapM SByte.number = some own → Each (Stands turn inputs table) bytes bytes' → bytes' = own.map .num ∧ own.length = bytes.length
  | [], own, _, h, each => by cases each; simp at h; subst h; exact ⟨rfl, rfl⟩
  | b :: bytes, own, _, h, each => by
    cases each with
    | cons r rest =>
      simp only [List.mapM_cons, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def, Option.some.injEq] at h
      obtain ⟨v, hv, more, hm, rfl⟩ := h
      obtain ⟨e, len⟩ := numbers_stand hm rest
      have : b = .known (.num v) := by
        unfold SByte.number at hv; split at hv <;> simp_all
      subst this
      exact ⟨by rw [e, show _ = MByte.num v from r]; rfl, by simp [len]⟩

theorem ofBytes_lt : ∀ bytes : List UInt8, ofBytes bytes < 256 ^ bytes.length
  | [] => by simp [ofBytes]
  | b :: bytes => by
    have := ofBytes_lt bytes
    have := b.toNat_lt
    simp only [ofBytes, List.length_cons, Nat.pow_succ]
    omega

/-- The highest byte of a number of `n + 1` bytes with the highest bit exchanged. -/
theorem flipped_top (n v : Nat) : byteOf (flipped (n + 1) v) n = byteOf v n ^^^ 128 := by
  have half : 256 ^ (n + 1) / 2 = 128 * 256 ^ n := by rw [Nat.pow_succ]; omega
  have p : 0 < 256 ^ n := Nat.pow_pos (by decide)
  have all : ∀ x < 256, UInt8.ofNat ((x + 128) % 256) = UInt8.ofNat x ^^^ 128 := by decide +kernel
  simp only [byteOf, flipped, half]
  rw [Nat.pow_succ, Nat.mod_mul_right_div_self, Nat.mod_mod, Nat.add_mul_div_right _ _ p, ← all _ (Nat.mod_lt _ (by decide)), Nat.mod_add_mod]

/-- Every other byte stays. -/
theorem flipped_low {n i v : Nat} (h : i < n) : byteOf (flipped (n + 1) v) i = byteOf v i := by
  obtain ⟨d, rfl⟩ : ∃ d, n = i + 1 + d := ⟨n - i - 1, by omega⟩
  have half : 256 ^ (i + 1 + d + 1) / 2 = 128 * 256 ^ d * (256 * 256 ^ i) := by
    rw [Nat.pow_succ, Nat.pow_add, Nat.pow_succ, Nat.mul_comm (256 ^ i) 256]
    generalize 256 * 256 ^ i = q
    generalize 256 ^ d = r
    rw [show q * r * 256 = 2 * (128 * r * q) by rw [Nat.mul_comm q r, Nat.mul_assoc 128 r q]; generalize r * q = s; omega]
    exact Nat.mul_div_cancel_left _ (by decide)
  have p : 0 < 256 ^ i := Nat.pow_pos (by decide)
  simp only [byteOf, flipped]
  congr 1
  rw [half, show 256 ^ (i + 1 + d + 1) = 256 ^ i * (256 * 256 ^ (d + 1)) by
    rw [show i + 1 + d + 1 = i + (1 + (d + 1)) by omega, Nat.pow_add, Nat.pow_add, Nat.pow_one]]
  rw [Nat.mod_mul_right_div_self, Nat.mod_mul_right_mod, show 128 * 256 ^ d * (256 * 256 ^ i) = 256 * (128 * 256 ^ d) * 256 ^ i by
    rw [← Nat.mul_assoc, Nat.mul_comm (128 * 256 ^ d) 256], Nat.add_mul_div_right _ _ p, Nat.add_mul_mod_self_left]

/-- A lane that holds a term with the highest bit exchanged holds the value of the term. -/
theorem lane_of_flip {turn : Turn} {inputs : Nat → Nat} {table : Table} (good : table.Good) {width t : Nat} {bytes : List SByte} {bytes' : List MByte}
    (h : flipOf table width bytes = some t) (each : Each (Stands turn inputs table) bytes bytes') :
    laneOf bytes' = some (table.value inputs t) ∧ table.widthOf t = some width := by
  unfold flipOf at h
  split at h
  · split at h
    · rename_i t' _ _ _ w a hn
      split at h
      · rename_i ok
        cases h
        obtain ⟨rfl, hw, e⟩ := ok
        obtain ⟨n, rfl⟩ : ∃ n, w = n + 1 := ⟨w - 1, by omega⟩
        have wide : table.widthOf t = some (n + 1) := by rw [Table.widthOf, hn]; rfl
        refine ⟨?_, wide⟩
        rw [e, Nat.add_sub_cancel] at each
        have split_ : ∀ {l : List SByte} {last : SByte} {bytes : List MByte}, Each (Stands turn inputs table) (l ++ [last]) bytes →
            ∃ front b, bytes = front ++ [b] ∧ Each (Stands turn inputs table) l front ∧ Stands turn inputs table last b := by
          intro l
          induction l with
          | nil => intro last bytes h; cases h with | cons r rest => cases rest; exact ⟨[], _, rfl, .nil, r⟩
          | cons x l ih =>
            intro last bytes h
            cases h with
            | cons r rest =>
              obtain ⟨front, b, rfl, h1, h2⟩ := ih rest
              exact ⟨_ :: front, b, rfl, .cons r h1, h2⟩
        obtain ⟨front, b, rfl, h1, h2⟩ := split_ each
        have v := Table.value_flip good inputs hn
        have : front ++ [b] = (toBytes (n + 1) (table.value inputs t)).map .num := by
          rw [h1.stands_parts, h2.2, toBytes, List.range_succ, List.map_append, List.map_append, List.map_map]
          congr 1
          apply List.map_congr_left; intro i hi
          simp only [Function.comp]
          rw [v, flipped_low (List.mem_range.mp hi)]
        have lt : table.value inputs t < 256 ^ (n + 1) := table.value_lt inputs hn
        rw [this, laneOf_num, ofBytes_toBytes, Nat.mod_eq_of_lt lt]
      · cases h
    · cases h
  · cases h

theorem flip_byte_spec {turn : Turn} {inputs : Nat → Nat} {table : Table} (good : table.Good) {op : Bitwise} {a b : SByte} {out : SByte × Table} {a' b' : MByte}
    (h : flipByte op a b table = some out) (ra : Stands turn inputs table a a') (rb : Stands turn inputs table b b') :
    out.2.Good ∧ table.Grows out.2 ∧ ∃ x y, a'.number = some x ∧ b'.number = some y ∧ Stands turn inputs out.2 out.1 (.num (op.eval x y)) := by
  have key : ∀ {t i : Nat} {out : SByte × Table} {w : Nat}, table.widthOf t = some w → i + 1 = w →
      (some (SByte.part (table.flip w t).1 i, (table.flip w t).2) : Option (SByte × Table)) = some out →
      out.2.Good ∧ table.Grows out.2 ∧ Stands turn inputs out.2 out.1 (.num (byteOf (table.value inputs t) i ^^^ 128)) := by
    intro t i out w wt hi e
    cases e
    subst hi
    obtain ⟨g, gr, wd, v⟩ := table.flip_spec good (by omega) wt
    exact ⟨g, gr, Table.lt_of_width wd, by rw [v inputs, flipped_top]⟩
  unfold flipByte at h
  split at h
  · rename_i t i
    split at h
    · rename_i w wt
      split at h
      · rename_i hi
        obtain ⟨g, gr, s⟩ := key wt hi h
        exact ⟨g, gr, _, 128, by rw [ra.2]; rfl, by rw [show b' = _ from rb]; rfl, s⟩
      · cases h
    · cases h
  · rename_i t i
    split at h
    · rename_i w wt
      split at h
      · rename_i hi
        obtain ⟨g, gr, s⟩ := key wt hi h
        refine ⟨g, gr, 128, _, by rw [show a' = _ from ra]; rfl, by rw [rb.2]; rfl, ?_⟩
        rw [show Bitwise.xor.eval 128 (byteOf (table.value inputs t) i) = byteOf (table.value inputs t) i ^^^ 128 from UInt8.xor_comm _ _]
        exact s
      · cases h
    · cases h
  · cases h

/-- A lane holds the value of the term of the lane. -/
theorem lane_spec {turn : Turn} {inputs : Nat → Nat} {table : Table} (good : table.Good) {width : Nat} {bytes : List SByte} {bytes' : List MByte} {out : Nat × Table}
    (h : laneTerm table width bytes = some out) (each : Each (Stands turn inputs table) bytes bytes') :
    out.2.Good ∧ table.Grows out.2 ∧ laneOf bytes' = some (out.2.value inputs out.1) ∧ out.2.widthOf out.1 = some width := by
  unfold laneTerm at h
  split at h
  · rename_i t ht
    cases h
    obtain ⟨v, w⟩ := lane_of_term ht each
    exact ⟨good, .refl _, v, w⟩
  · split at h
    · rename_i t ht
      cases h
      obtain ⟨v, w⟩ := lane_of_flip good ht each
      exact ⟨good, .refl _, v, w⟩
    · split at h
      · rename_i own hown
        split at h
        · rename_i len
          cases h
          obtain ⟨e, _⟩ := numbers_stand hown each
          obtain ⟨good', grows, node⟩ := table.term_spec good (node := .const (ofBytes own) width) trivial
          refine ⟨good', grows, ?_, by rw [Table.widthOf, node]; rfl⟩
          rw [e, laneOf_num, Table.value_node inputs node]
          have := ofBytes_lt own
          rw [len] at this
          simp only [Node.value, Nat.mod_eq_of_lt this]
        · cases h
      · cases h

theorem byteOf_ones {w i : Nat} (h : i < w) : byteOf (256 ^ w - 1) i = 255 := by
  obtain ⟨d, rfl⟩ : ∃ d, w = i + 1 + d := ⟨w - i - 1, by omega⟩
  have p1 : 0 < 256 ^ i := Nat.pow_pos (by decide)
  have p2 : 0 < 256 ^ d := Nat.pow_pos (by decide)
  have e : 256 ^ (i + 1 + d) - 1 = 256 ^ i * (256 * 256 ^ d - 1) + (256 ^ i - 1) := by
    rw [Nat.pow_add, Nat.pow_succ, Nat.mul_assoc]
    obtain ⟨r, hr⟩ : ∃ r, 256 * 256 ^ d = r + 1 := ⟨256 * 256 ^ d - 1, by omega⟩
    rw [hr, Nat.mul_succ, Nat.add_sub_cancel]
    omega
  have : byteOf (256 ^ (i + 1 + d) - 1) i = UInt8.ofNat ((256 * 256 ^ d - 1) % 256) := by
    simp only [byteOf]
    rw [e, Nat.mul_add_div p1, Nat.div_eq_of_lt (by omega), Nat.add_zero]
  rw [this]
  have : (256 * 256 ^ d - 1) % 256 = 255 := by omega
  rw [this]; rfl

theorem byteOf_zero (i : Nat) : byteOf 0 i = 0 := by simp [byteOf]

/-- The value of a compare is all ones or zero. -/
theorem value_above {table : Table} (good : table.Good) (inputs : Nat → Nat) {m w x y : Nat} {r : Ranking}
    (h : table.nodes[m]? = some (.two (.above r) w x y)) :
    table.value inputs m = if r.rank w (table.value inputs y) < r.rank w (table.value inputs x) then 256 ^ w - 1 else 0 := by
  have : 0 < 256 ^ w := Nat.pow_pos (by decide)
  rw [Table.value_two good inputs h]
  simp only [Op.eval]
  split
  · exact Nat.mod_eq_of_lt (by omega)
  · exact Nat.zero_mod _

theorem Stands.grows {turn : Turn} {inputs : Nat → Nat} {s s' : Table} (grows : s.Grows s') {a : SByte} {b : MByte} (r : Stands turn inputs s a b) : Stands turn inputs s' a b := by
  cases a with
  | known v => exact r
  | unknown => trivial
  | any => exact r
  | loop => exact r
  | part t i =>
    obtain ⟨lt, e⟩ := r
    have lt' : t < s'.nodes.size := by
      obtain ⟨more, h⟩ := grows
      have := congrArg List.length h
      simp only [Array.length_toList, List.length_append] at this
      omega
    exact ⟨lt', by rw [e, grows.value inputs lt]⟩

/-- The bytes of a lane stand for the bytes of the value of the term. -/
theorem laneBytes_stand {turn : Turn} {table : Table} (inputs : Nat → Nat) {width t : Nat} (lt : t < table.nodes.size) :
    Each (Stands turn inputs table) (laneBytes table width t) ((toBytes width (table.value inputs t)).map .num) := by
  have parts : Each (Stands turn inputs table) ((List.range width).map (.part t)) ((toBytes width (table.value inputs t)).map .num) := by
    simp only [toBytes, List.map_map]
    exact Each.of_map fun k _ => ⟨lt, rfl⟩
  unfold laneBytes
  split
  · rename_i c w h
    split
    · rename_i e; subst e
      rw [show table.value inputs t = c % 256 ^ w by rw [table.value_node inputs h]; rfl]
      exact Each.of_map fun _ _ => rfl
    · exact parts
  · exact parts

/-- The term of a choice has the value that the compare chooses. -/
theorem choose_spec {table : Table} (good : table.Good) {r : Ranking} {w m x y p q : Nat} (hw : 0 < w)
    (hm : table.nodes[m]? = some (.two (.above r) w x y)) (wp : table.widthOf p = some w) (wq : table.widthOf q = some w) :
    (chooseTerm table r w m x y p q).2.Good ∧ table.Grows (chooseTerm table r w m x y p q).2 ∧
    (chooseTerm table r w m x y p q).2.widthOf (chooseTerm table r w m x y p q).1 = some w ∧
    ∀ inputs, (chooseTerm table r w m x y p q).2.value inputs (chooseTerm table r w m x y p q).1
      = if table.value inputs m = 0 then table.value inputs q else table.value inputs p := by
  have positive : 0 < 256 ^ w - 1 := by
    have : 256 ^ 1 ≤ 256 ^ w := Nat.pow_le_pow_right (by decide) (by omega)
    omega
  unfold chooseTerm
  split
  · rename_i same; subst same
    exact ⟨good, .refl _, wp, fun inputs => by split <;> rfl⟩
  split
  · rename_i same; obtain ⟨rfl, rfl⟩ := same
    obtain ⟨g, gr, wd, v⟩ := table.apply_spec good (op := .higher r) wp wq
    refine ⟨g, gr, wd, fun inputs => (v inputs).trans ?_⟩
    rw [value_above good inputs hm]; simp only [Op.eval, Sortnet.higher]
    split <;> simp <;> omega
  · split
    · rename_i same; obtain ⟨rfl, rfl⟩ := same
      obtain ⟨g, gr, wd, v⟩ := table.apply_spec good (op := .lower r) wq wp
      refine ⟨g, gr, wd, fun inputs => (v inputs).trans ?_⟩
      rw [value_above good inputs hm]; simp only [Op.eval, Sortnet.lower]
      split <;> simp <;> omega
    · obtain ⟨np, hp, wp'⟩ := Option.map_eq_some_iff.mp wp
      obtain ⟨nq, hq, wq'⟩ := Option.map_eq_some_iff.mp wq
      obtain ⟨good', grows, node⟩ := table.term_spec good (node := .choice w m p q)
        ⟨⟨_, by simpa using hm⟩, ⟨np, by simpa using hp, wp'⟩, ⟨nq, by simpa using hq, wq'⟩⟩
      refine ⟨good', grows, by rw [Table.widthOf, node]; rfl, fun inputs => (Table.value_choice good' inputs node).trans ?_⟩
      rw [grows.value inputs (Table.lt_of_node hm), grows.value inputs (Table.lt_of_width wp), grows.value inputs (Table.lt_of_width wq)]
      have := table.value_lt inputs hp; have := table.value_lt inputs hq
      rw [wp'] at *; rw [wq'] at *
      exact Nat.mod_eq_of_lt (by split <;> assumption)

/-- The value of a lane whose bytes are the bytes of the value. -/
theorem bytes_of_lane {width value : Nat} {bytes : List MByte} (h : laneOf bytes = some value) (len : bytes.length = width) :
    bytes = (toBytes width value).map .num := by
  obtain ⟨own, hown, e⟩ := Option.map_eq_some_iff.mp (show Option.map ofBytes (bytes.mapM MByte.number) = some value by
    rw [← h]; unfold laneOf; cases bytes.mapM MByte.number <;> rfl)
  subst e
  have numbers : ∀ {bytes : List MByte} {own : List UInt8}, bytes.mapM MByte.number = some own → bytes = own.map .num := by
    intro bytes
    induction bytes with
    | nil => intro own h; simp at h; subst h; rfl
    | cons b bytes ih =>
      intro own h
      simp only [List.mapM_cons, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def, Option.some.injEq] at h
      obtain ⟨v, hv, more, hm, rfl⟩ := h
      rw [ih hm]
      cases b with
      | num w => cases hv; rfl
      | addr => cases hv
  have e := numbers hown
  have len' : own.length = width := by rw [← len, e, List.length_map]
  rw [e]
  congr 1
  subst len'
  clear hown h len e numbers
  induction own with
  | nil => rfl
  | cons b own ih =>
    have : toBytes (b :: own).length (ofBytes (b :: own)) = byteOf (ofBytes (b :: own)) 0 :: toBytes own.length (ofBytes (b :: own) / 256) := by
      simp only [toBytes, List.length_cons, List.range_succ_eq_map, List.map_cons, List.map_map]
      congr 1
      apply List.map_congr_left; intro i _
      simp only [Function.comp, byteOf]
      rw [Nat.div_div_eq_div_mul, Nat.pow_succ']
    rw [this]
    have lt := b.toNat_lt
    have d : ofBytes (b :: own) / 256 = ofBytes own := by simp only [ofBytes]; omega
    have m : ofBytes (b :: own) % 256 = b.toNat := by simp only [ofBytes]; omega
    rw [d, ← ih]
    simp [byteOf, m]

theorem Each.length_eq {R : A → B → Prop} {as : List A} {bs : List B} (h : Each R as bs) : as.length = bs.length := by
  induction h with
  | nil => rfl
  | cons _ _ ih => simp [ih]

theorem laneTerm_length {table : Table} {width : Nat} {bytes : List SByte} {out : Nat × Table} (h : laneTerm table width bytes = some out) :
    bytes.length = width := by
  unfold laneTerm at h
  split at h
  · rename_i t ht; rw [termOf_bytes ht]; simp
  · split at h
    · rename_i t ht
      unfold flipOf at ht
      split at ht
      · split at ht
        · split at ht
          · rename_i ok; rw [ok.2.2]; simp; omega
          · cases ht
        · cases ht
      · cases ht
    split at h
    · rename_i own hown
      split at h
      · rename_i len
        have : ∀ {bytes : List SByte} {own : List UInt8}, bytes.mapM SByte.number = some own → bytes.length = own.length := by
          intro bytes
          induction bytes with
          | nil => intro own h; simp at h; subst h; rfl
          | cons b bytes ih =>
            intro own h
            simp only [List.mapM_cons, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def, Option.some.injEq] at h
            obtain ⟨v, _, more, hm, rfl⟩ := h
            simp [ih hm]
        rw [this hown, len]
      · cases h
    · cases h

/-- The bytes of `pick` stand for the bytes that the mask picks. -/
theorem pick_spec {turn : Turn} {inputs : Nat → Nat} {table : Table} (good : table.Good) {width : Nat} {mask : SByte} {yes no : List SByte} {mask' : MByte} {yes' no' : List MByte}
    {out : List SByte × Table} (h : pickBytes width mask yes no table = some out) (rm : Stands turn inputs table mask mask')
    (ry : Each (Stands turn inputs table) yes yes') (rn : Each (Stands turn inputs table) no no') :
    out.2.Good ∧ table.Grows out.2 ∧ ∃ v, mask'.number = some v ∧ Each (Stands turn inputs out.2) out.1 (if 128 ≤ v.toNat then yes' else no') := by
  unfold pickBytes at h
  split at h
  · rename_i v
    cases h
    refine ⟨good, .refl _, v, by rw [show mask' = .num v from rm]; rfl, ?_⟩
    dsimp only
    split <;> assumption
  · rename_i m i
    split at h
    · rename_i r w x y hm
      split at h
      · rename_i hi
        obtain ⟨lm, em⟩ := rm
        -- What the highest bit of the mask says about the compare.
        have bit : (128 ≤ (byteOf (table.value inputs m) i).toNat) ↔ table.value inputs m ≠ 0 := by
          rw [value_above good inputs hm]
          split
          · rw [byteOf_ones hi]
            have : 256 ^ w - 1 ≠ 0 := by
              have : 256 ^ 1 ≤ 256 ^ w := Nat.pow_le_pow_right (by decide) (by omega)
              omega
            exact ⟨fun _ => this, fun _ => by decide⟩
          · rw [byteOf_zero]; exact ⟨fun h => absurd h (by decide), fun h => absurd rfl h⟩
        split at h
        · rename_i hw; subst hw
          simp only [Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def, Option.some.injEq] at h
          obtain ⟨p, hp, q, hq, rfl⟩ := h
          obtain ⟨g1, gr1, vp, wp⟩ := lane_spec good hp ry
          obtain ⟨g2, gr2, vq, wq⟩ := lane_spec g1 hq (rn.imp fun r => r.grows gr1)
          obtain ⟨g3, gr3, wt, vt⟩ := choose_spec g2 (p := p.1) (q := q.1) (by omega) (gr2.node (gr1.node hm)) (gr2.widthOf wp) wq
          refine ⟨g3, gr1.trans (gr2.trans gr3), _, by rw [em]; rfl, ?_⟩
          have ly := bytes_of_lane vp (ry.length_eq ▸ laneTerm_length hp)
          have ln := bytes_of_lane vq (rn.length_eq ▸ laneTerm_length hq)
          have mv : q.2.value inputs m = table.value inputs m := by
            rw [gr2.value inputs (Table.lt_of_node (gr1.node hm)), gr1.value inputs lm]
          have v := vt inputs
          rw [mv, gr2.value inputs (Table.lt_of_width wp)] at v
          have : (if 128 ≤ (byteOf (table.value inputs m) i).toNat then yes' else no') =
              (toBytes width ((chooseTerm q.2 r width m x y p.1 q.1).2.value inputs (chooseTerm q.2 r width m x y p.1 q.1).1)).map .num := by
            rw [v]
            by_cases z : table.value inputs m = 0
            · rw [ite_eq_right (fun h => (bit.mp h) z), ite_eq_left z, ln]
            · rw [ite_eq_left (bit.mpr z), ite_eq_right z, ly]
          rw [this]
          exact laneBytes_stand inputs (Table.lt_of_width wt)
        · split at h
          · rename_i p j _ q _ _
            split at h
            · rename_i ok
              obtain ⟨ey, en, wp, wq⟩ := ok
              cases h
              obtain ⟨g, gr, wt, vt⟩ := choose_spec good (p := p) (q := q) (by omega) hm wp wq
              refine ⟨g, gr, _, by rw [em]; rfl, ?_⟩
              rw [ey] at ry; rw [en] at rn
              have parts : ∀ {t : Nat} {l : List Nat} {bytes : List MByte}, Each (Stands turn inputs table) (l.map fun k => .part t (j + k)) bytes →
                  bytes = l.map fun k => MByte.num (byteOf (table.value inputs t) (j + k)) := by
                intro t l
                induction l with
                | nil => intro bytes h; cases h; rfl
                | cons k l ih => intro bytes h; cases h with | cons r rest => rw [List.map_cons, r.2, ih rest]
              rw [parts ry, parts rn]
              have v := vt inputs
              by_cases z : table.value inputs m = 0
              · rw [ite_eq_right (fun h => (bit.mp h) z)]
                rw [ite_eq_left z] at v
                exact Each.of_map fun k _ => ⟨Table.lt_of_width wt, congrArg (fun value => MByte.num (byteOf value (j + k))) v.symm⟩
              · rw [ite_eq_left (bit.mpr z)]
                rw [ite_eq_right z] at v
                exact Each.of_map fun k _ => ⟨Table.lt_of_width wt, congrArg (fun value => MByte.num (byteOf value (j + k))) v.symm⟩
            · cases h
          · cases h
      · cases h
    · cases h
  · cases h

theorem beside_spec {op : Bitwise} {a : UInt8} {out : Option UInt8} (h : besideKnown op a = some out) (b : UInt8) :
    op.eval a b = out.getD b := by
  have ones : (255 : UInt8).toBitVec = BitVec.allOnes 8 := by decide
  have a0 : 0 &&& b = 0 := by apply UInt8.toBitVec_inj.mp; simp
  have a1 : 255 &&& b = b := by apply UInt8.toBitVec_inj.mp; rw [UInt8.toBitVec_and, ones, BitVec.allOnes_and]
  have o0 : 0 ||| b = b := by apply UInt8.toBitVec_inj.mp; simp
  have o1 : 255 ||| b = 255 := by apply UInt8.toBitVec_inj.mp; rw [UInt8.toBitVec_or, ones, BitVec.allOnes_or]
  have x0 : 0 ^^^ b = b := by apply UInt8.toBitVec_inj.mp; simp
  have n1 : ~~~255 &&& b = 0 := (show ~~~(255 : UInt8) = 0 by decide) ▸ a0
  have n0 : ~~~0 &&& b = b := (show ~~~(0 : UInt8) = 255 by decide) ▸ a1
  cases op <;> simp only [besideKnown] at h <;> split at h
  all_goals first
    | (rename_i e; subst e; cases h; first | exact a0 | exact o0 | exact x0 | exact n1)
    | (split at h <;> first
        | (rename_i e; subst e; cases h; first | exact a1 | exact o1 | exact n0)
        | cases h)
    | cases h

theorem beside_comm {op : Bitwise} (h : op ≠ .andNot) (a b : UInt8) : op.eval a b = op.eval b a := by
  cases op with
  | and => exact UInt8.and_comm a b
  | or => exact UInt8.or_comm a b
  | xor => exact UInt8.xor_comm a b
  | andNot => exact absurd rfl h

theorem bits_spec {turn : Turn} {inputs : Nat → Nat} {table : Table} {op : Bitwise} {a b out : SByte} {a' b' : MByte}
    (h : bitsByte op a b = some out) (ra : Stands turn inputs table a a') (rb : Stands turn inputs table b b') :
    ∃ x y, a'.number = some x ∧ b'.number = some y ∧ Stands turn inputs table out (.num (op.eval x y)) := by
  unfold bitsByte at h
  split at h
  · rename_i same
    obtain ⟨rfl, hop⟩ := same
    split at h
    · rename_i t i
      cases h
      obtain ⟨lt, ea⟩ := ra
      obtain ⟨_, eb⟩ := rb
      refine ⟨_, _, by rw [ea]; rfl, by rw [eb]; rfl, lt, ?_⟩
      rcases hop with rfl | rfl
      · exact congrArg MByte.num UInt8.and_self
      · exact congrArg MByte.num UInt8.or_self
    · rename_i v
      cases h
      refine ⟨v, v, by rw [show a' = _ from ra]; rfl, by rw [show b' = _ from rb]; rfl, ?_⟩
      rcases hop with rfl | rfl
      · exact congrArg MByte.num UInt8.and_self
      · exact congrArg MByte.num UInt8.or_self
    · cases h
  rename_i no
  clear no
  split at h
  · rename_i x y
    cases h
    exact ⟨x, y, by rw [show a' = _ from ra]; rfl, by rw [show b' = _ from rb]; rfl, rfl⟩
  · rename_i x t i
    obtain ⟨o, ho, rfl⟩ := Option.map_eq_some_iff.mp h
    obtain ⟨lt, e⟩ := rb
    refine ⟨x, _, by rw [show a' = _ from ra]; rfl, by rw [e]; rfl, ?_⟩
    rw [beside_spec ho]
    cases o with
    | some v => rfl
    | none => exact ⟨lt, rfl⟩
  · rename_i t i y
    obtain ⟨lt, e⟩ := ra
    split at h
    · rename_i hop
      split at h
      · rename_i hy
        cases h; subst hop; subst hy
        exact ⟨_, 0, by rw [e]; rfl, by rw [show b' = _ from rb]; rfl, by simp [Bitwise.eval, Stands]⟩
      · cases h
    · rename_i hop
      obtain ⟨o, ho, rfl⟩ := Option.map_eq_some_iff.mp h
      refine ⟨_, y, by rw [e]; rfl, by rw [show b' = _ from rb]; rfl, ?_⟩
      rw [beside_comm hop, beside_spec ho]
      cases o with
      | some v => rfl
      | none => exact ⟨lt, rfl⟩
  · cases h

/-- Rows that every run knows are equal on both machines. -/
theorem known_rows {turn : Turn} {inputs : Nat → Nat} {table : Table} {bytes : List SByte} {own : List MByte} {bytes' : List MByte}
    (h : bytes.mapM (fun | .known v => some v | _ => none : SByte → Option MByte) = some own) (each : Each (Stands turn inputs table) bytes bytes') : bytes' = own := by
  induction each generalizing own with
  | nil => simp at h; exact h.symm ▸ rfl
  | @cons a b as bs r _ ih =>
    simp only [List.mapM_cons, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def, Option.some.injEq] at h
    obtain ⟨v, hv, more, hm, rfl⟩ := h
    rw [ih hm]
    cases a with
    | known w => cases hv; rw [show b = _ from r]
    | part => cases hv
    | unknown => cases hv
    | any => cases hv
    | loop => cases hv

/-- A lane whose bytes are numbers has a number on every run. -/
theorem lane_of_numbers {turn : Turn} {inputs : Nat → Nat} {table : Table} {bytes : List SByte} {bytes' : List MByte}
    (h : bytes.all SByte.isNumber = true) (each : Each (Stands turn inputs table) bytes bytes') : ∃ v, laneOf bytes' = some v := by
  have : ∃ own : List UInt8, bytes' = own.map .num := by
    induction each with
    | nil => exact ⟨[], rfl⟩
    | @cons a b as bs r _ ih =>
      simp only [List.all_cons, Bool.and_eq_true] at h
      obtain ⟨own, rfl⟩ := ih h.2
      have : ∃ v, b = .num v := by
        cases a with
        | known w => cases w with
          | num v => exact ⟨v, r⟩
          | addr => cases h.1
        | part t i => exact ⟨_, r.2⟩
        | any => exact r
        | unknown => cases h.1
        | loop => cases h.1
      obtain ⟨v, rfl⟩ := this
      exact ⟨v :: own, rfl⟩
  obtain ⟨own, rfl⟩ := this
  exact ⟨_, laneOf_num own⟩

/-! ### The numbers of a loop on the real machine -/

theorem wordOf_num (value : Nat) (small : value < 2 ^ 64) : wordOf ((List.range 8).map fun i => .num (byteOf value i)) = some (.num value) := by
  have e : ((List.range 8).map fun i => MByte.num (byteOf value i)) = (toBytes 8 value).map .num := by simp [toBytes]
  have l : laneOf ((toBytes 8 value).map .num) = some value := by
    rw [laneOf_num, ofBytes_toBytes, Nat.mod_eq_of_lt (by omega)]
  rw [e]
  unfold wordOf
  split
  · rename_i h; simp [toBytes, List.range_succ_eq_map] at h
  · rw [l]; rfl

/-- The word of a register on the real machine. -/
theorem word_stands {turn : Turn} {inputs : Nat → Nat} {table : Table} {bytes : List SByte} {bytes' : List MByte} {word : SWord}
    (h : swordOf bytes = some word) (each : Each (Stands turn inputs table) bytes bytes') : wordOf bytes' = some (word.word turn) := by
  unfold swordOf at h
  split at h
  · rename_i amount factor _ _
    split at h
    · rename_i e
      cases h
      rw [e] at each
      have : bytes' = (List.range 8).map fun i => MByte.num (byteOf (factor * amount.value turn % 2 ^ 64) i) := by
        clear e
        generalize List.range 8 = l at each
        induction l generalizing bytes' with
        | nil => cases each; rfl
        | cons x l ih => cases each with | cons r rest => rw [ih rest, show _ = MByte.num _ from r]; rfl
      rw [this]
      exact wordOf_num _ (Nat.mod_lt _ (by decide))
    · cases h
  · simp only [Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def, Option.some.injEq] at h
    obtain ⟨own, h1, w, h2, rfl⟩ := h
    rw [known_rows h1 each]; exact h2

theorem symbolicWord_stands {move : Spot → Spot} (moves : Moves move) {turn : Turn} {inputs : Nat → Nat} {table : Table} {units : Units SByte} {units' : Units MByte}
    (alike : Alike move (Stands turn inputs table) units units') {spot : Spot} {word : SWord} (h : symbolicWord units spot = some word) :
    units'.word (move spot) = some (word.word turn) := by
  simp only [symbolicWord, Option.bind_eq_bind, Option.bind_eq_some_iff] at h
  obtain ⟨bytes, h1, h2⟩ := h
  obtain ⟨bytes', h1', each⟩ := alike.reads moves h1
  simp [Units.word, h1', word_stands h2 each]

theorem symbolicInput_stands {move : Spot → Spot} (moves : Moves move) {turn : Turn} {inputs : Nat → Nat} {table : Table} {units : Units SByte} {units' : Units MByte}
    (alike : Alike move (Stands turn inputs table) units units') {memory : Spot} {input : Input} {word : SWord} (h : symbolicInput units (input.named memory) = some word) :
    units'.input (input.named (move memory)) = some (word.word turn) := by
  cases input with
  | at_ spot =>
    have := symbolicWord_stands moves alike h
    rw [moves.named] at this
    exact this
  | number => cases h; rfl

theorem loopSum_spec (turn : Turn) {op : WordOp} {a b : SWord} {amount : Amount} {factor : Nat} (h : loopSum op a b = some (amount, factor)) :
    arithmetic op (a.word turn) (b.word turn) = some (.num (factor * amount.value turn % 2 ^ 64)) := by
  unfold loopSum at h
  split at h
  · cases h; simp [SWord.word, arithmetic, Amount.value, Nat.add_mod]
  · rename_i a f b g
    split at h
    · rename_i e; obtain ⟨rfl, rfl⟩ := e; cases h
      simp [SWord.word, arithmetic, Amount.value, Nat.add_mul, Nat.mul_add]
    · cases h
  · rename_i a f b g
    split at h
    · rename_i e; subst e; cases h
      simp [SWord.word, arithmetic, Amount.value, Nat.add_mul]
    · cases h
  · rename_i a f k
    split at h
    · rename_i e; cases h
      simp only [SWord.word, arithmetic, Amount.value, e, ite_true, Option.some.injEq, Word.num.injEq]
      rw [Nat.mod_mul_mod, Nat.mul_right_comm]
    · cases h
  · rename_i more a g
    cases h
    simp only [SWord.word, arithmetic, Amount.value, Option.some.injEq, Word.num.injEq, Nat.one_mul, ← Nat.mul_mod]
    rw [Nat.mul_left_comm]
  · cases h

/-- Where the arrays of the turn stand on the real machine. -/
def moved (visits : Visits) (turn : Turn) (spot : Spot) : Spot :=
  match visits.row spot.1 with
  | some (array, size) => (spot.1, turn.turn * turn.stride array * size + spot.2)
  | none => spot

theorem moved_moves (visits : Visits) (turn : Turn) : Moves (moved visits turn) where
  own spot h := by
    have : visits.row spot.1 = none := by unfold Visits.row; rw [ite_eq_right (by omega)]
    simp [moved, this]
  nowhere := by simp [moved, Visits.row, nowhere]
  row spot k := by
    unfold moved
    cases visits.row spot.1 with
    | none => rfl
    | some own => simp [Nat.add_assoc]
  apart a b h := by
    unfold moved at h
    obtain ⟨u, i⟩ := a
    obtain ⟨v, j⟩ := b
    cases h1 : visits.row u with
    | none =>
      cases h2 : visits.row v with
      | none => simpa [h1, h2] using h
      | some own => simp only [h1, h2, Prod.mk.injEq] at h; rw [h.1, h2] at h1; cases h1
    | some own =>
      cases h2 : visits.row v with
      | none => simp only [h1, h2, Prod.mk.injEq] at h; rw [h.1, h2] at h1; cases h1
      | some own' =>
        simp only [h1, h2, Prod.mk.injEq] at h
        obtain ⟨rfl, h⟩ := h
        rw [h1] at h2; cases h2
        simp only [Prod.mk.injEq, true_and]; omega

theorem moved_nil (turn : Turn) : moved [] turn = id := by
  funext spot; simp [moved, Visits.row]

/-- The arrays up to the turn lie in the memory of a processor. -/
def Turn.Small (turn : Turn) (visits : Visits) : Prop := ∀ row ∈ visits, turn.turn * turn.stride row.1 * row.2 < 2 ^ 63

theorem Visits.mem_of_row {visits : Visits} {unit : Nat} {own : Nat × Nat} (h : visits.row unit = some own) : own ∈ visits := by
  unfold Visits.row at h; split at h
  · exact List.mem_of_getElem? h
  · cases h

/-- The number of a register that holds an offset, times the scale. -/
theorem offset_small {i s f scale : Nat} (small : i * s * (f * scale) < 2 ^ 63) :
    signed64 (f * (i * s) % 2 ^ 64) * (scale : Int) = ((i * s * (f * scale) : Nat) : Int) := by
  rcases Nat.eq_zero_or_pos scale with rfl | positive
  · simp
  · have e : i * s * (f * scale) = f * (i * s) * scale := by rw [← Nat.mul_assoc, Nat.mul_comm (i * s) f]
    have less : f * (i * s) < 2 ^ 63 := by
      have := Nat.le_mul_of_pos_right (f * (i * s)) positive
      omega
    rw [e, Nat.mod_eq_of_lt (by omega)]
    simp [signed64, less]

/-- A machine that knows more words finds the place that a machine with fewer words finds. -/
theorem Address.spot_more {address : Address} {a b a' b' : Option Word} {spot : Spot} (ha : ∀ w, a = some w → a' = some w) (hb : ∀ w, b = some w → b' = some w)
    (h : address.spot a b = some spot) : address.spot a' b' = some spot := by
  obtain ⟨base, index, constant, distance⟩ := address
  cases a with
  | none =>
    cases constant with
    | none => cases base <;> cases index <;> simp [Address.spot] at h
    | some => cases base <;> cases index <;> first | exact h | simp [Address.spot] at h
  | some w =>
    rw [ha w rfl]
    cases b with
    | none =>
      cases constant <;> cases base <;> cases index <;> first | exact h | (cases w <;> simp [Address.spot] at h)
    | some w' => rw [hb w' rfl]; exact h

theorem place_stands {visits : Visits} {turn : Turn} (small : turn.Small visits) {inputs : Nat → Nat} {table : Table} {units : Units SByte} {units' : Units MByte}
    (alike : Alike (moved visits turn) (Stands turn inputs table) units units') {address : Address} {spot : Spot} (h : symbolicPlace visits address units = some spot) :
    real.place address units' = some (moved visits turn spot) := by
  have moves := moved_moves visits turn
  -- The words of the two registers on the real machine.
  have register {unit : Nat} {word : SWord} (h : (if unit < arrayUnit then symbolicWord units (unit, 0) else none) = some word) :
      units'.word (unit, 0) = some (word.word turn) := by
    split at h
    · rename_i own
      have := symbolicWord_stands moves alike h
      rwa [moves.own _ own] at this
    · cases h
  simp only [symbolicPlace] at h
  show address.spot _ _ = _
  generalize hb : (address.base.bind fun unit => if unit < arrayUnit then symbolicWord units (unit, 0) else none) = first at h
  generalize hi : (address.index.bind fun own => if own.1 < arrayUnit then symbolicWord units (own.1, 0) else none) = second at h
  have base {word : SWord} (e : first = some word) : ∃ unit, address.base = some unit ∧ units'.word (unit, 0) = some (word.word turn) := by
    subst e; obtain ⟨unit, e1, e2⟩ := Option.bind_eq_some_iff.mp hb; exact ⟨unit, e1, register e2⟩
  have index {word : SWord} (e : second = some word) : ∃ own, address.index = some own ∧ units'.word (own.1, 0) = some (word.word turn) := by
    subst e; obtain ⟨own, e1, e2⟩ := Option.bind_eq_some_iff.mp hi; exact ⟨own, e1, register e2⟩
  -- The place in the array of the turn.
  have moving {unit : Nat} {place : Int} {array f scale : Nat}
      (h : (if visits.row unit = some (array, f * scale) ∧ 0 ≤ place + address.distance then some (unit, (place + address.distance).toNat) else none) = some spot) :
      (if place + signed64 (f * (turn.turn * turn.stride array) % 2 ^ 64) * (scale : Int) + address.distance < 0 then none
        else some (unit, (place + signed64 (f * (turn.turn * turn.stride array) % 2 ^ 64) * (scale : Int) + address.distance).toNat)) = some (moved visits turn spot) := by
    split at h
    · rename_i own
      cases h
      rw [offset_small (small _ (Visits.mem_of_row own.1)), ite_eq_right (by omega)]
      simp only [moved, own.1, Option.some.injEq, Prod.mk.injEq, true_and]
      omega
    · cases h
  split at h
  · rename_i _ scale unit place array factor constant ind
    obtain ⟨b, hb', wb⟩ := base rfl
    obtain ⟨i, hi', wi⟩ := index rfl
    have : i.2 = scale := by rw [ind] at hi'; cases hi'; rfl
    subst this
    have := moving h
    simp only [SWord.word, Amount.value, Bool.toNat_false, Nat.add_zero] at wb wi
    simp only [Address.spot, constant, hb', hi', Option.bind_some, wb, wi, Option.bind_eq_bind]
    exact this
  · rename_i _ array factor unit place constant ind
    obtain ⟨b, hb', wb⟩ := base rfl
    obtain ⟨i, hi', wi⟩ := index rfl
    have : i.2 = 1 := by rw [ind] at hi'; cases hi'; rfl
    have place_ := moving (f := factor) (scale := 1) (by simpa using h)
    simp only [SWord.word, Amount.value, Bool.toNat_false, Nat.add_zero] at wb wi
    obtain ⟨i, one⟩ := i
    simp only at this
    subst this
    simp only [Address.spot, constant, hb', hi', Option.bind_some, wb, wi, Option.bind_eq_bind, ite_true]
    simpa using place_
  · simp only [Option.bind_eq_bind, Option.bind_eq_some_iff] at h
    obtain ⟨own, h1, h2⟩ := h
    split at h2
    · rename_i still
      cases h2
      have : moved visits turn spot = spot := by unfold moved; rw [Option.isNone_iff_eq_none.mp still]
      rw [this, ← h1]
      rw [h1]
      refine Address.spot_more ?_ ?_ h1
      · intro w e
        obtain ⟨x, e1, e2⟩ := Option.bind_eq_some_iff.mp e
        obtain ⟨b, hb', wb⟩ := base e1
        cases x with
        | known own => cases e2; simp only [hb', Option.bind_some]; exact wb
        | loop => cases e2
      · intro w e
        obtain ⟨x, e1, e2⟩ := Option.bind_eq_some_iff.mp e
        obtain ⟨b, hb', wb⟩ := index e1
        cases x with
        | known own => cases e2; simp only [hb', Option.bind_some]; exact wb
        | loop => cases e2
    · cases h2

/-- The symbolic machine stands for the real machine, with the arrays of the loop at the places of the turn. -/
theorem symbolic_simulates {visits : Visits} {turn : Turn} (small : turn.Small visits) (inputs : Nat → Nat) :
    Simulates (moved visits turn) (symbolic visits) real (Stands turn inputs) Table.Good Table.Grows where
  moves := moved_moves visits turn
  refl := .refl
  trans := .trans
  keeps := fun grows r => r.grows grows
  known := by
    intro s a b v r h
    cases a with
    | known w => cases h; exact congrArg some r
    | unknown => cases h
    | any => cases h
    | loop => cases h
    | part t i => cases h
  place := fun alike h => place_stands small alike h
  work := by
    intro s s' source units units' memory bytes good alike h _
    have moves := moved_moves visits turn
    have name := moves.named memory
    generalize moved visits turn = move at *
    cases source with
    | copy from_ count =>
      simp only [Source.named, symbolic, symbolicWork, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def, Option.some.injEq, Prod.mk.injEq] at h
      obtain ⟨read, h1, rfl, rfl⟩ := h
      obtain ⟨read', h1', each⟩ := alike.reads moves h1
      rw [name] at h1'
      exact ⟨read', by simp [Source.named, real, realWork, h1'], each, good, .refl _⟩
    | fill own =>
      simp only [Source.named, symbolic, symbolicWork, Option.some.injEq, Prod.mk.injEq] at h
      obtain ⟨rfl, rfl⟩ := h
      refine ⟨own, by simp [Source.named, real, realWork], ?_, good, .refl _⟩
      have : own = own.map id := by simp
      rw [this, List.map_map]
      exact Each.of_map fun _ _ => rfl
    | two op width a b =>
      simp only [Source.named, symbolic, symbolicWork, Option.bind_eq_bind, Option.bind_eq_some_iff] at h
      obtain ⟨la, h1, lb, h3, h⟩ := h
      obtain ⟨la', h1', each1⟩ := alike.reads moves h1
      obtain ⟨lb', h3', each2⟩ := alike.reads moves h3
      rw [name] at h1' h3'
      split at h
      rotate_left
      · split at h
        · rename_i numbers
          simp only [Bool.and_eq_true] at numbers
          cases h
          obtain ⟨x, hx⟩ := lane_of_numbers numbers.1 each1
          obtain ⟨y, hy⟩ := lane_of_numbers numbers.2 each2
          refine ⟨_, by simp [Source.named, real, realWork, h1', h3', hx, hy]; rfl, ?_, good, .refl _⟩
          rw [toBytes, List.map_map]
          exact Each.of_map fun _ _ => ⟨_, rfl⟩
        · cases h
      simp only [twoTerms, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def, Option.some.injEq, Prod.mk.injEq] at h
      obtain ⟨ta, h2, tb, h4, rfl, rfl⟩ := h
      obtain ⟨good1, grows1, va, wa⟩ := lane_spec good h2 each1
      obtain ⟨good2, grows2, vb, wb⟩ := lane_spec good1 h4 (each2.imp fun r => r.grows grows1)
      have wa := grows2.widthOf wa
      rw [← grows2.value inputs (Table.lt_of_width (by assumption : ta.2.widthOf ta.1 = some width))] at va
      obtain ⟨good', grows3, width', value⟩ := tb.2.operate_spec good2 (op := op) wa wb
      have grows := grows1.trans (grows2.trans grows3)
      obtain ⟨node, hn, _⟩ := Option.map_eq_some_iff.mp width'
      refine ⟨_, by simp [Source.named, real, realWork, h1', h3', va, vb]; rfl, ?_, good', grows⟩
      have stand := laneBytes_stand (turn := turn) inputs (width := width) (Table.lt_of_node hn)
      rw [value inputs] at stand
      exact stand
    | pick width mask yes no =>
      simp only [Source.named, symbolic, symbolicWork, Option.bind_eq_bind, Option.bind_eq_some_iff] at h
      obtain ⟨m, h1, y, h2, n, h3, h4⟩ := h
      obtain ⟨m', hm', rm⟩ := alike _ _ h1
      obtain ⟨y', hy', ry⟩ := alike.reads moves h2
      obtain ⟨n', hn', rn⟩ := alike.reads moves h3
      rw [name] at hm' hy' hn'
      obtain ⟨good', grows, v, hv, stands⟩ := pick_spec good h4 rm ry rn
      exact ⟨_, by simp [Source.named, real, realWork, hm', hy', hn', hv], stands, good', grows⟩
    | bits op a b =>
      simp only [Source.named, symbolic, symbolicWork, Option.bind_eq_bind, Option.bind_eq_some_iff] at h
      obtain ⟨x, h1, y, h2, h3⟩ := h
      obtain ⟨x', hx', rx⟩ := alike _ _ h1
      obtain ⟨y', hy', ry⟩ := alike _ _ h2
      rw [name] at hx' hy'
      split at h3
      · rename_i out hout
        cases h3
        obtain ⟨u, v, hu, hv, stands⟩ := bits_spec hout rx ry
        exact ⟨[.num (op.eval u v)], by simp [Source.named, real, realWork, hx', hy', hu, hv], .cons stands .nil, good, .refl _⟩
      · simp only [Option.bind_eq_some_iff, Option.pure_def, Option.some.injEq, Prod.mk.injEq] at h3
        obtain ⟨out, hout, rfl, rfl⟩ := h3
        obtain ⟨good', grows, u, v, hu, hv, stands⟩ := flip_byte_spec good hout rx ry
        exact ⟨[.num (op.eval u v)], by simp [Source.named, real, realWork, hx', hy', hu, hv], .cons stands .nil, good', grows⟩
    | word op a b =>
      simp only [Source.named, symbolic, symbolicWork, Option.bind_eq_bind, Option.bind_eq_some_iff] at h
      obtain ⟨x, h1, y, h2, h3⟩ := h
      have hx := symbolicWord_stands moves alike h1
      have hy := symbolicInput_stands moves alike h2
      rw [name] at hx
      split at h3
      · rename_i u v
        simp only [Option.bind_eq_some_iff, Option.pure_def, Option.some.injEq, Prod.mk.injEq] at h3
        obtain ⟨out, hout, rfl, rfl⟩ := h3
        refine ⟨out.bytes, by simp [Source.named, real, realWork, hx, hy, SWord.word, hout], ?_, good, .refl _⟩
        have : out.bytes = out.bytes.map id := by simp
        rw [this, List.map_map]
        exact Each.of_map fun _ _ => rfl
      · simp only [Option.bind_eq_some_iff, Option.pure_def, Option.some.injEq, Prod.mk.injEq, Prod.exists] at h3
        obtain ⟨amount, factor, hout, rfl, rfl⟩ := h3
        refine ⟨_, by simp [Source.named, real, realWork, hx, hy, loopSum_spec turn hout]; rfl, ?_, good, .refl _⟩
        simp only [Word.bytes, toBytes, List.map_map]
        exact Each.of_map fun _ _ => rfl
    | compare a b =>
      simp only [Source.named, symbolic, symbolicWork, Option.bind_eq_bind, Option.bind_eq_some_iff] at h
      obtain ⟨x, h1, y, h2, h3⟩ := h
      have hx := symbolicWord_stands moves alike h1
      have hy := symbolicInput_stands moves alike h2
      rw [name] at hx
      split at h3
      · rename_i u v
        cases h3
        refine ⟨comparison u v, by simp [Source.named, real, realWork, hx, hy, SWord.word], ?_, good, .refl _⟩
        have : comparison u v = (comparison u v).map id := by simp
        rw [this, List.map_map]
        exact Each.of_map fun _ _ => rfl
      · cases h3
    | compute function inputs' =>
      simp only [Source.named, symbolic, symbolicWork, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def, Option.some.injEq, Prod.mk.injEq] at h
      obtain ⟨rows, h1, own, h2, rfl, rfl⟩ := h
      rw [List.mapM_map] at h1
      obtain ⟨rows', h1', each⟩ := Each.mapM (R := Eq) (g := fun (own : Spot × Nat) => units'.reads (named (move memory) own.1) own.2) (fun own row hrow => by
        obtain ⟨bytes, hb, hk⟩ := Option.bind_eq_some_iff.mp hrow
        obtain ⟨bytes', hb', each⟩ := alike.reads moves hb
        rw [name] at hb'
        exact ⟨bytes', hb', (known_rows hk each).symm⟩) h1
      have : rows = rows' := by
        clear h1 h1' h2
        induction each with
        | nil => rfl
        | cons r _ ih => rw [r, ih]
      subst this
      refine ⟨own, by simp only [Source.named, real, realWork, List.mapM_map, Option.bind_eq_bind]; simp only [Function.comp_def, h1', Option.bind_some, h2]; rfl, ?_, good, .refl _⟩
      have : own = own.map id := by simp
      rw [this, List.map_map]
      exact Each.of_map fun _ _ => rfl

end Sortnet
#print axioms Sortnet.symbolic_simulates
