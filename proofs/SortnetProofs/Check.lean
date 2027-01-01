import SortnetProofs.Padding
import SortnetProofs.Symbolic

/-!
The check of a listing. `Claim.check_sound` says what the check proves: on the real machine, the
listing ends, the answer keeps the promise of the claim, no key is lost, and the caller finds the kept bytes
unchanged.
-/

namespace Sortnet

/-! ### A network on terms -/

/-- The terms on the wires after the compares. The first wire of a compare takes the answer of `low`, and
the second wire the answer of `high`. -/
def compareTerms (low high : Op) (w : Nat) : List Compare → Array Nat → Table → Option (Array Nat × Table)
  | [], wires, table => some (wires, table)
  | c :: cs, wires, table => do
    let a ← wires[c.1]?
    let b ← wires[c.2]?
    if table.widthOf a = some w ∧ table.widthOf b = some w then
      let (first, table) := table.apply low w a b
      let (second, table) := table.apply high w a b
      compareTerms low high w cs ((wires.setIfInBounds c.1 first).setIfInBounds c.2 second) table
    else none

/-- The wires hold terms, and the values of the terms follow the network. -/
theorem compareTerms_spec {low high : Op} {w : Nat} (inputs : Nat → Nat) : ∀ {cs : List Compare} {wires wires' : Array Nat} {table table' : Table},
    table.Good → (∀ (k t : Nat), wires[k]? = some t → table.widthOf t = some w) →
    cs.all (fun c => c.1 != c.2) = true →
    compareTerms low high w cs wires table = some (wires', table') →
    table'.Good ∧ table.Grows table' ∧ wires'.size = wires.size ∧ (∀ (k t : Nat), wires'[k]? = some t → table'.widthOf t = some w) ∧
    ∀ k < wires.size, table'.value inputs (wires'.getD k 0) = run (low.eval w) (high.eval w) cs (fun k => table.value inputs (wires.getD k 0)) k
  | [], wires, wires', table, table', good, wide, _, h => by
    simp only [compareTerms, Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    exact ⟨good, .refl _, rfl, wide, fun _ _ => rfl⟩
  | c :: cs, wires, wires', table, table', good, wide, apart, h => by
    simp only [List.all_cons, Bool.and_eq_true, bne_iff_ne] at apart
    simp only [compareTerms, Option.bind_eq_bind, Option.bind_eq_some_iff] at h
    obtain ⟨a, ha, b, hb, h⟩ := h
    split at h
    · rename_i ok
      obtain ⟨wa, wb⟩ := ok
      obtain ⟨good1, grows1, width1, value1⟩ := table.apply_spec good (op := low) wa wb
      obtain ⟨good2, grows2, width2, value2⟩ := Table.apply_spec good1 (op := high) (grows1.widthOf wa) (grows1.widthOf wb)
      revert h
      generalize table.apply low w a b = first at good1 grows1 width1 value1 good2 grows2 width2 value2 ⊢
      generalize first.2.apply high w a b = second at good2 grows2 width2 value2 ⊢
      intro h
      have la := (Array.getElem?_eq_some_iff.mp ha).1
      have lb := (Array.getElem?_eq_some_iff.mp hb).1
      have get : ∀ k, ((wires.setIfInBounds c.1 first.1).setIfInBounds c.2 second.1)[k]? =
          if k = c.2 then some second.1 else if k = c.1 then some first.1 else wires[k]? := by
        intro k
        rw [Array.getElem?_setIfInBounds, Array.getElem?_setIfInBounds, Array.size_setIfInBounds]
        by_cases e2 : k = c.2
        · rw [ite_eq_left e2, ite_eq_left e2.symm, ite_eq_left lb]
        · rw [ite_eq_right e2, ite_eq_right (Ne.symm e2)]
          by_cases e1 : k = c.1
          · rw [ite_eq_left e1, ite_eq_left e1.symm, ite_eq_left la]
          · rw [ite_eq_right e1, ite_eq_right (Ne.symm e1)]
      have wide' : ∀ (k t : Nat), ((wires.setIfInBounds c.1 first.1).setIfInBounds c.2 second.1)[k]? = some t → second.2.widthOf t = some w := by
        intro k t hk
        rw [get] at hk
        split at hk
        · cases hk; exact width2
        · split at hk
          · cases hk; exact grows2.widthOf width1
          · exact grows2.widthOf (grows1.widthOf (wide k t hk))
      obtain ⟨good', grows', size', wide'', value'⟩ := compareTerms_spec inputs good2 wide' apart.2 h
      refine ⟨good', .trans grows1 (.trans grows2 grows'), by simpa using size', wide'', fun k hk => ?_⟩
      rw [value' k (by simpa using hk), run_cons]
      -- Below the count of wires, the values after one compare are the step of the values.
      have all : (fun k => second.2.value inputs (((wires.setIfInBounds c.1 first.1).setIfInBounds c.2 second.1).getD k 0)) =
          step (low.eval w) (high.eval w) c (fun k => table.value inputs (wires.getD k 0)) := by
        funext k
        have va : wires.getD c.1 0 = a := by simp [Array.getD_eq_getD_getElem?, ha]
        have vb : wires.getD c.2 0 = b := by simp [Array.getD_eq_getD_getElem?, hb]
        simp only [step, va, vb, Array.getD_eq_getD_getElem?, get]
        by_cases e1 : k = c.1
        · have e2 : ¬ k = c.2 := fun e => apart.1 (e1.symm.trans e)
          simp only [e1, ite_eq_right (e1 ▸ e2), ite_true, Option.getD_some]
          rw [grows2.value inputs (Table.lt_of_width width1), value1]
        · by_cases e2 : k = c.2
          · simp only [e2, ite_true, Option.getD_some, ite_eq_right (e2 ▸ e1)]
            rw [value2, grows1.value inputs (Table.lt_of_width wa), grows1.value inputs (Table.lt_of_width wb)]
          · simp only [ite_eq_right e1, ite_eq_right e2]
            cases hw : wires[k]? with
            | some t =>
              simp only [Option.getD_some]
              have wt := wide k t hw
              rw [grows2.value inputs (Table.lt_of_width (grows1.widthOf wt)), grows1.value inputs (Table.lt_of_width wt)]
            | none =>
              simp only [Option.getD_none]
              have lt : 0 < table.nodes.size := by have := Table.lt_of_width wa; omega
              have lt1 : 0 < first.2.nodes.size := by have := Table.lt_of_width (grows1.widthOf wa); omega
              rw [grows2.value inputs lt1, grows1.value inputs lt]
      rw [all]
    · cases h

/-! ### The promise of a sort, of a merge and of a selection -/

/-- What the check needs to know about a function. -/
structure Claim where
  /-- The count of the keys, the bytes of a key, and the order of the type. -/
  count : Nat
  width : Nat
  ranking : Ranking
  /-- Whether the function works from the highest key to the lowest key. -/
  descending : Bool
  /-- With `none`, the answer holds all keys in order. With `some k`, the answer holds the `k` last keys of
  the order, in any order. -/
  top : Option Nat
  /-- The keys that the caller has put in order before the call: the rank rises along each part. A sort
  and a selection have no parts, and a merge has two. -/
  parts : List (List Nat)
  /-- The place of each key of the answer after the call. -/
  keyAt : Nat → Spot
  /-- The units before the call. -/
  units : Units SByte
  /-- The names of the caller: the keys first, and then every value that the function must keep. -/
  table : Table
  /-- The spots that must hold the bytes of before the call when the function returns. -/
  kept : List Spot

/-- The rank of a key in the order of the answer: a key with a higher rank comes later. -/
def Claim.rank (claim : Claim) (key : Nat) : Int :=
  if claim.descending then - claim.ranking.rank claim.width key else claim.ranking.rank claim.width key

/-- The count of the keys in the answer. -/
def Claim.answers (claim : Claim) : Nat := claim.top.getD claim.count

/-- The key of the lower rank, and the key of the higher rank. -/
def Claim.low (claim : Claim) : Op := if claim.descending then .higher claim.ranking else .lower claim.ranking
def Claim.high (claim : Claim) : Op := if claim.descending then .lower claim.ranking else .higher claim.ranking

/-- The minimum and the maximum of a claim pick one of the two values by the rank. -/
def Claim.ranked (claim : Claim) : Ranked (claim.low.eval claim.width) (claim.high.eval claim.width) where
  rank := claim.rank
  mn_rank a b := by unfold Claim.rank Claim.low; cases claim.descending <;> simp only [Op.eval, Sortnet.lower, Sortnet.higher, ite_true, Bool.false_eq_true, ite_false] <;> split <;> omega
  mx_rank a b := by unfold Claim.rank Claim.high; cases claim.descending <;> simp only [Op.eval, Sortnet.lower, Sortnet.higher, ite_true, Bool.false_eq_true, ite_false] <;> split <;> omega
  picks a b := by unfold Claim.low Claim.high; cases claim.descending <;> simp only [Op.eval, Sortnet.lower, Sortnet.higher, ite_true, Bool.false_eq_true, ite_false] <;> split <;> simp

/-- The value of a wire without a key: the last value of the order in a sort, and the first value in a
selection, so that the answer holds no filler that a key could replace. -/
def Claim.filler (claim : Claim) : Nat :=
  if claim.descending = claim.top.isSome then claim.ranking.top claim.width else claim.ranking.bottom claim.width

theorem Claim.filler_lt (claim : Claim) : claim.filler < 256 ^ claim.width := by
  unfold Claim.filler; split
  · exact top_lt
  · exact bottom_lt

theorem Claim.rank_inj (claim : Claim) {v w : Nat} (hv : v < 256 ^ claim.width) (hw : w < 256 ^ claim.width) (h : claim.rank v = claim.rank w) : v = w := by
  unfold Claim.rank at h
  exact Sortnet.rank_inj (r := claim.ranking) hv hw (by split at h <;> omega)

theorem Claim.filler_far (claim : Claim) (positive : 0 < claim.width) {v : Nat} (hv : v < 256 ^ claim.width) :
    if claim.top.isSome then claim.rank claim.filler ≤ claim.rank v else claim.rank v ≤ claim.rank claim.filler := by
  have high := rank_top (r := claim.ranking) positive hv
  have low := rank_bottom (r := claim.ranking) positive hv
  unfold Claim.filler Claim.rank
  cases claim.descending <;> cases claim.top.isSome <;> simp <;> omega

/-- The terms on the wires before the network: a key for each number below the count of the keys, and the
filler `fill` for every other number. -/
def Claim.start (claim : Claim) (order : List Nat) (fill : Nat) : Array Nat := (order.map fun k => if k < claim.count then k else fill).toArray

/-- The names that stand for the keys. -/
def Claim.named (claim : Claim) : Bool :=
  (List.range claim.count).all fun k => claim.table.nodes[k]? == some (.input k claim.width)

/-- The table before the call holds names alone. -/
def Claim.plain (claim : Claim) : Bool := claim.table.nodes.toList.all fun | .input .. => true | _ => false

/-- The order of the wires at the start and the network that a search proposes for the terms `answer`. -/
abbrev Search := Table → List Nat → Option (List Nat × Sorter)

/-- The terms at the places of the answer. -/
def Claim.answer (claim : Claim) (units : Units SByte) (table : Table) : Option (List Nat) :=
  (List.range claim.answers).mapM fun k => do termOf table claim.width (← units.reads (claim.keyAt k) claim.width)

/-- What a claim must say before any run: the first names stand for the keys, and the answer has places for keys alone. -/
def Claim.sane (claim : Claim) : Bool :=
  claim.named && claim.plain && claim.parts.all (·.all (· < claim.count)) && decide (claim.answers ≤ claim.count ∧ 0 < claim.width)

/-- Whether the spots hold the bytes of before. A byte that nobody knows is no answer. -/
def keeps (spots : List Spot) (before after : Units SByte) : Bool :=
  spots.all fun spot => (before.read spot).isSome && after.read spot == before.read spot && before.read spot != some .unknown && before.read spot != some .any

/-- Whether the places of the answer hold the answer of a network. The search proposes the network, and the order
of the wires at the start. -/
def Claim.answered (claim : Claim) (units : Units SByte) (table : Table) (search : Search) : Bool :=
  match claim.answer units table with
  | none => false
  | some answer =>
    match search table answer with
    | none => false
    | some (order, sorter) =>
    -- `order` holds every wire once, so the network starts from the keys and the fillers in another order.
    order.isPerm (List.range sorter.count) && decide (claim.count ≤ sorter.count) && sorter.top == claim.top &&
    sorter.parts.map (·.map (order.toArray.getD · 0)) == claim.parts &&
    let filled := table.term (.const claim.filler claim.width)
    match compareTerms claim.low claim.high claim.width sorter.compares (claim.start order filled.1) filled.2 with
    | none => false
    -- The wire `k` ends in the place `k` of the answer.
    | some (wires, _) => (List.range claim.answers).all fun k => wires[k]? == answer[k]?

/-- The check: run the listing on names, and prove that the terms in the answer are a claim. -/
def Claim.check (claim : Claim) (program : Program) (fuel : Nat) (search : Search) : Bool :=
  claim.sane &&
  match (symbolic []).run program none fuel 0 claim.units claim.table with
  | none => false
  | some (units, table) => keeps claim.kept claim.units units && claim.answered units table search

/-- The answer after a call: `out` holds the keys in another order, and the first keys of `out` stand at the
places of the answer. -/
structure Claim.Right (claim : Claim) (inputs : Nat → Nat) (place : Nat → Spot) (after : Units MByte) (out : Nat → Nat) : Prop where
  /-- The places of the answer hold the first values of `out`. -/
  holds : ∀ k < claim.answers, after.reads (place k) claim.width = some ((toBytes claim.width (out k)).map .num)
  /-- Without a selection, every later value has no lower rank. With a selection of `k` keys, no value
  behind the first `k` has a higher rank than one of the first `k` values. -/
  inOrder : ∀ i j, Leads claim.top i j → i < claim.count → j < claim.count → claim.rank (out i) ≤ claim.rank (out j)
  /-- The values are the keys of the caller. -/
  keys : ((List.range claim.count).map out).Perm ((List.range claim.count).map fun k => inputs k % 256 ^ claim.width)

/-- What the caller finds after the call. -/
structure Claim.Done (claim : Claim) (inputs : Nat → Nat) (before after : Units MByte) (out : Nat → Nat) : Prop
    extends claim.Right inputs claim.keyAt after out where
  /-- The kept bytes are the bytes of before the call. -/
  same : ∀ spot ∈ claim.kept, after.read spot = before.read spot

/-- What the caller promises about the keys: the ranks rise along each part. -/
def Claim.Promise (claim : Claim) (inputs : Nat → Nat) : Prop :=
  Rises claim.rank claim.parts fun k => inputs k % 256 ^ claim.width

/-- A table of names is a good table. -/
theorem Claim.good_of_plain {claim : Claim} (plain : claim.plain = true) : claim.table.Good := by
  intro t node ht
  have := List.all_eq_true.mp plain node (by
    rw [← Array.getElem?_toList] at ht; exact List.mem_of_getElem? ht)
  cases node with
  | input => trivial
  | const => cases this
  | two => cases this
  | choice => cases this
  | flip => cases this

/-- The spots that pass `keeps` hold equal bytes on the real machine before and after. -/
theorem keeps_sound {spots : List Spot} {before after : Units SByte} (kept : keeps spots before after = true)
    {move move' : Spot → Spot} {turn : Turn} {inputs : Nat → Nat} {table table' : Table} (grows : table.Grows table') {before' after' : Units MByte}
    (start : Alike move (Stands turn inputs table) before before') (alike : Alike move' (Stands turn inputs table') after after') :
    ∀ spot ∈ spots, after'.read (move' spot) = before'.read (move spot) := by
  intro spot hs
  have := List.all_eq_true.mp kept spot hs
  simp only [Bool.and_eq_true, beq_iff_eq, bne_iff_ne] at this
  obtain ⟨⟨⟨some_, eq⟩, known⟩, exact_⟩ := this
  obtain ⟨b, hb⟩ := Option.isSome_iff_exists.mp some_
  rw [hb] at known exact_ eq
  obtain ⟨x, hx, sx⟩ := start _ _ hb
  obtain ⟨y, hy, sy⟩ := alike _ _ eq
  rw [hx, hy]
  cases b with
  | unknown => exact absurd rfl known
  | any => exact absurd rfl exact_
  | known v => rw [sx, sy]
  | loop => rw [sx, sy]
  | part t i => rw [sy.2, sx.2, grows.value inputs sx.1]

/-- Terms that pass `answered` are the right answer on the real machine, for all keys that keep the promise of the caller. -/
theorem Claim.answered_sound {claim : Claim} (sane : claim.sane = true) {units : Units SByte} {table : Table} {search : Search}
    (good' : table.Good) (grows : claim.table.Grows table) (h : claim.answered units table search = true)
    {move : Spot → Spot} (moves : Moves move) {turn : Turn} (inputs : Nat → Nat) (promise : claim.Promise inputs) {after : Units MByte}
    (alike : Alike move (Stands turn inputs table) units after) :
    ∃ out, claim.Right inputs (fun k => move (claim.keyAt k)) after out := by
  simp only [Claim.sane, Bool.and_eq_true, decide_eq_true_eq] at sane
  obtain ⟨⟨⟨named, _⟩, below⟩, fewer, positive⟩ := sane
  unfold Claim.answered at h
  split at h
  · cases h
  rename_i answer hanswer
  split at h
  · cases h
  rename_i order sorter _
  simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at h
  obtain ⟨⟨⟨⟨perm, more⟩, goal⟩, parts⟩, h⟩ := h
  obtain ⟨padding, same⟩ : ∃ padding, sorter.count = claim.count + padding := ⟨sorter.count - claim.count, by omega⟩
  -- The table with a term for the filler.
  obtain ⟨goodF, growsF, nodeF⟩ := Table.term_spec good' (node := .const claim.filler claim.width) trivial
  generalize table.term (.const claim.filler claim.width) = filled at goodF growsF nodeF h
  split at h
  · cases h
  rename_i wires table' hwires
  have perm := List.isPerm_iff.mp perm
  rw [same] at perm
  have len : order.length = claim.count + padding := by simpa using perm.length_eq
  -- The keys are the first terms.
  have key : ∀ k < claim.count, filled.2.nodes[k]? = some (.input k claim.width) := fun k hk =>
    growsF.node (grows.node (eq_of_beq (List.all_eq_true.mp named k (List.mem_range.mpr hk))))
  have keyValue : ∀ k < claim.count, filled.2.value inputs k = inputs k % 256 ^ claim.width := fun k hk => by
    rw [filled.2.value_node inputs (key k hk)]; rfl
  have fillerValue : filled.2.value inputs filled.1 = claim.filler := by
    rw [filled.2.value_node inputs nodeF]; exact Nat.mod_eq_of_lt claim.filler_lt
  have wide : ∀ (k t : Nat), (claim.start order filled.1)[k]? = some t → filled.2.widthOf t = some claim.width := by
    intro k t hk
    simp only [Claim.start, List.getElem?_toArray, List.getElem?_map, Option.map_eq_some_iff] at hk
    obtain ⟨own, _, rfl⟩ := hk
    split
    · rename_i less; rw [Table.widthOf, key own less]; rfl
    · rw [Table.widthOf, nodeF]; rfl
  have apart : sorter.compares.all (fun c => c.1 != c.2) = true := by
    apply List.all_eq_true.mpr; intro c hc
    have := List.all_eq_true.mp sorter.own c hc
    simp only [Bool.and_eq_true] at this; exact this.1.1
  obtain ⟨_, grows', size, _, value⟩ := compareTerms_spec inputs goodF wide apart hwires
  have startSize : (claim.start order filled.1).size = claim.count + padding := by simp [Claim.start, len]
  -- The values on the wires before and after the network.
  let first : Nat → Nat := fun k => filled.2.value inputs ((claim.start order filled.1).getD k 0)
  let last : Nat → Nat := run (claim.low.eval claim.width) (claim.high.eval claim.width) sorter.compares first
  have arrives : Rises claim.rank sorter.parts first := by
    intro part hp
    have own : part.map (order.toArray.getD · 0) ∈ claim.parts := parts ▸ List.mem_map_of_mem hp
    refine (List.pairwise_map.mp (promise _ own)).imp_of_mem fun {v w} hv hw le => ?_
    have less (k : Nat) (hk : k ∈ part) := of_decide_eq_true
      (List.all_eq_true.mp (List.all_eq_true.mp below _ own) _ (List.mem_map_of_mem (f := (order.toArray.getD · 0)) hk))
    have at_ (k : Nat) (hk : k ∈ part) : first k = inputs (order.toArray.getD k 0) % 256 ^ claim.width := by
      have small := less k hk
      have e : (claim.start order filled.1).getD k 0 = order.toArray.getD k 0 := by
        simp only [Claim.start, Array.getD_eq_getD_getElem?, List.getElem?_toArray, List.getElem?_map] at small ⊢
        cases hk : order[k]? with
        | none => simp
        | some own => simp only [hk, Option.getD_some] at small; simp [small]
      show filled.2.value inputs _ = _
      rw [e, keyValue _ small]
    rw [at_ v hv, at_ w hw]
    exact le
  obtain ⟨rise, keep⟩ := sorter.sound claim.ranked first arrives
  rw [same, goal] at rise
  rw [same] at keep
  -- The wires start with the keys and the fillers.
  have before_ : ((List.range (claim.count + padding)).map first).Perm
      (((List.range claim.count).map fun k => inputs k % 256 ^ claim.width) ++ List.replicate padding claim.filler) := by
    let of_ : Nat → Nat := fun k => if k < claim.count then inputs k % 256 ^ claim.width else claim.filler
    have e1 : (List.range (claim.count + padding)).map first = order.map of_ := by
      apply List.ext_getElem?
      intro i
      by_cases hi : i < order.length
      · have less : i < claim.count + padding := by omega
        have : first i = of_ order[i] := by
          show filled.2.value inputs _ = _
          have e : (claim.start order filled.1).getD i 0 = if order[i] < claim.count then order[i] else filled.1 := by
            simp [Claim.start, Array.getD_eq_getD_getElem?, hi]
          rw [e]
          by_cases small : order[i] < claim.count
          · simp only [small, ite_true, of_]; exact keyValue _ small
          · simp only [small, ite_false, of_]; exact fillerValue
        simp [less, hi, this]
      · have h1 : claim.count + padding ≤ i := by omega
        have h2 : order.length ≤ i := by omega
        simp [h1, h2]
    have e2 : (List.range (claim.count + padding)).map of_ =
        ((List.range claim.count).map fun k => inputs k % 256 ^ claim.width) ++ List.replicate padding claim.filler := by
      rw [range_split]
      congr 1
      · exact List.map_congr_left fun k hk => by simp [of_, List.mem_range.mp hk]
      · apply List.eq_replicate_iff.mpr
        refine ⟨by simp, fun v hv => ?_⟩
        obtain ⟨i, _, rfl⟩ := List.mem_map.mp hv
        have behind : ¬ claim.count + i < claim.count := by omega
        simp [of_, behind]
    rw [e1, ← e2]
    exact perm.map _
  have bound : ∀ v ∈ (List.range claim.count).map (fun k => inputs k % 256 ^ claim.width), v < 256 ^ claim.width := by
    intro v hv
    obtain ⟨k, _, rfl⟩ := List.mem_map.mp hv
    exact Nat.mod_lt _ (Nat.pow_pos (by decide))
  obtain ⟨out, answer_, order_, keys⟩ := without_filler (keep.trans before_) rise
    (fun v hv => claim.filler_far positive (bound v hv)) (fun v hv e => claim.rank_inj (bound v hv) claim.filler_lt e) fewer
  -- The term at a place of the answer has the value of the wire.
  have there : ∀ k < claim.answers, ∃ t, answer[k]? = some t ∧ table.value inputs t = out k ∧
      after.reads (move (claim.keyAt k)) claim.width = some ((toBytes claim.width (table.value inputs t)).map .num) := by
    intro k hk
    obtain ⟨terms, hterms, each⟩ := Each.mapM (R := fun a b => a = b.1 ∧
        after.reads (move (claim.keyAt b.2)) claim.width = some ((toBytes claim.width (table.value inputs b.1)).map .num))
      (g := fun k => (do return (← termOf table claim.width (← units.reads (claim.keyAt k) claim.width), k) : Option (Nat × Nat)))
      (fun s a ha => by
        simp only [Option.bind_eq_bind, Option.bind_eq_some_iff] at ha
        obtain ⟨bytes, hb, ht⟩ := ha
        obtain ⟨bytes', hb', each⟩ := alike.reads moves hb
        refine ⟨(a, s), by simp [hb, ht], rfl, ?_⟩
        have eb := (termOf_bytes ht)
        rw [eb] at each
        rw [hb', each.stands_parts]; simp [toBytes])
      hanswer
    have at_ : ∀ {l : List Nat} {as : List Nat} {bs : List (Nat × Nat)},
        l.mapM (fun k => (do return (← termOf table claim.width (← units.reads (claim.keyAt k) claim.width), k) : Option (Nat × Nat))) = some bs →
        Each (fun a b => a = b.1 ∧ after.reads (move (claim.keyAt b.2)) claim.width = some ((toBytes claim.width (table.value inputs b.1)).map .num)) as bs →
        ∀ (i s : Nat), l[i]? = some s → ∃ t : Nat, as[i]? = some t ∧
          after.reads (move (claim.keyAt s)) claim.width = some ((toBytes claim.width (table.value inputs t)).map .num) := by
      intro l
      induction l with
      | nil => intro as bs _ _ i s hs; simp at hs
      | cons x l ih =>
        intro as bs hb each i s hs
        simp only [List.mapM_cons, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def, Option.some.injEq] at hb
        obtain ⟨b, hb1, bs', hb2, rfl⟩ := hb
        obtain ⟨_, _, t, _, rfl⟩ := hb1
        cases each with
        | cons r rest =>
          cases i with
          | zero => simp at hs; subst hs; exact ⟨t, by simp [r.1], r.2⟩
          | succ i => simpa using ih hb2 rest i s (by simpa using hs)
    obtain ⟨t, ht, read⟩ := at_ hterms each k k (by simp [hk])
    refine ⟨t, ht, ?_, read⟩
    have eq := eq_of_beq (List.all_eq_true.mp h k (List.mem_range.mpr hk))
    rw [ht] at eq
    have v := value k (by have : k < claim.count := Nat.lt_of_lt_of_le hk fewer; omega)
    rw [Array.getD_eq_getD_getElem?, eq, Option.getD_some] at v
    have tw : t < table.nodes.size := by
      have : ∀ {l as : List Nat}, l.mapM (fun k => (do termOf table claim.width (← units.reads (claim.keyAt k) claim.width) : Option Nat)) = some as →
          ∀ t ∈ as, table.widthOf t = some claim.width := by
        intro l as hm t ht
        obtain ⟨bs, unused, each⟩ := Each.mapM (R := fun a _ => table.widthOf a = some claim.width) (g := fun k => some k) (fun s a ha => by
          simp only [Option.bind_eq_bind, Option.bind_eq_some_iff] at ha
          obtain ⟨bytes, hb, ht⟩ := ha
          obtain ⟨bytes', _, each⟩ := alike.reads moves hb
          exact ⟨s, rfl, (lane_of_term ht each).2⟩) hm
        clear hm unused
        induction each with
        | nil => cases ht
        | cons r _ ih =>
          rcases List.mem_cons.mp ht with rfl | ht
          · exact r
          · exact ih ht
      exact Table.lt_of_width (this hanswer t (List.mem_of_getElem? ht))
    have tw' : t < filled.2.nodes.size := by
      obtain ⟨more, e⟩ := growsF
      have := congrArg List.length e
      simp only [Array.length_toList, List.length_append] at this
      omega
    rw [← growsF.value inputs tw, ← grows'.value inputs tw', v, answer_ k hk]
  refine ⟨out, ?_, order_, keys⟩
  intro k hk
  obtain ⟨t, _, v, read⟩ := there k hk
  rw [read, v]

/-- A listing that passes the check keeps the promise of the claim: for all keys that keep the promise of the caller, and for all bytes of the machine
that the listing may not rely on, the real run ends and the answer is right. -/
theorem Claim.check_sound {claim : Claim} {program : Program} {fuel : Nat} {search : Search}
    (h : claim.check program fuel search = true) (turn : Turn) (inputs : Nat → Nat) (promise : claim.Promise inputs) (before : Units MByte)
    (start : Alike id (Stands turn inputs claim.table) claim.units before) :
    ∃ after out, real.run program none fuel 0 before () = some (after, ()) ∧ claim.Done inputs before after out := by
  simp only [Claim.check, Bool.and_eq_true] at h
  obtain ⟨sane, h⟩ := h
  have plain : claim.plain = true := by simp only [Claim.sane, Bool.and_eq_true] at sane; exact sane.1.1.2
  split at h
  · cases h
  rename_i units table hrun
  have small : turn.Small [] := fun _ h => absurd h (by simp)
  have simulates := symbolic_simulates small inputs
  rw [moved_nil] at simulates
  obtain ⟨after, hreal, alike, good', grows, _⟩ := run_alike simulates (.id program) () (Claim.good_of_plain plain) start hrun
  simp only [Bool.and_eq_true] at h
  obtain ⟨kept, h⟩ := h
  obtain ⟨out, right⟩ := Claim.answered_sound sane good' grows h .id inputs promise alike
  exact ⟨after, out, hreal, ⟨right, keeps_sound kept grows start alike⟩⟩

end Sortnet
#print axioms Sortnet.Claim.check_sound
