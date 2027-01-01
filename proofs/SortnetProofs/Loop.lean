import SortnetProofs.Check

/-!
A function that works on many arrays in one call. The function has one loop, and each turn works on one array.
`LoopClaim.check` runs three parts of the listing on names: the lines before the loop, one turn, and the lines
behind the loop. `LoopClaim.check_sound` says what the check proves, by induction over the turns: for every count
of arrays and every stride, each array gets the right answer, and no other byte of the caller changes.
-/

namespace Sortnet

/-! ### The claim -/

/-- The call at another turn. -/
def Turn.at_ (turn : Turn) (number : Nat) : Turn := { turn with turn := number }

/-- What the check needs to know about a function that works on many arrays. -/
structure LoopClaim where
  /-- The claim about one turn. The unit of an array holds the array of the turn alone, and the places count from
  the first byte of that array. The registers hold what the function finds before the call. -/
  one : Claim
  /-- The rows of arrays. -/
  visits : Visits
  /-- The names below `own` stand for the bytes of the array of the turn. The other names stand for the numbers
  of the caller, which every turn finds unchanged. -/
  own : Nat
  /-- For each row: how many values at the start of an array a turn may change. The answer stands there. -/
  changed : Nat → Nat

/-- Whether a unit holds arrays that the loop visits. -/
def LoopClaim.visited (claim : LoopClaim) (unit : Nat) : Bool := (claim.visits.row unit).isSome

/-- Whether a turn may change a byte of the array of the turn. -/
def LoopClaim.changes (claim : LoopClaim) (spot : Spot) : Bool :=
  match claim.visits.row spot.1 with
  | some (array, size) => spot.2 < claim.changed array * size
  | none => false

/-- The units without the arrays. -/
def LoopClaim.still (claim : LoopClaim) (units : Units SByte) : Units SByte :=
  units.mapIdx fun unit bytes => if claim.visited unit then #[] else bytes

/-- What the caller promises. `inputs j` are the numbers behind the names in the turn `j`. -/
structure LoopClaim.Arrives (claim : LoopClaim) (turn : Turn) (inputs : Nat → Nat → Nat) (before : Units MByte) : Prop where
  /-- The arrays lie in the memory of a processor. -/
  count : turn.count < 2 ^ 63
  rows : ∀ row ∈ claim.visits, turn.count * turn.stride row.1 * row.2 < 2 ^ 63
  /-- The next array starts behind the last byte that a turn may change. -/
  apart : ∀ row ∈ claim.visits, claim.changed row.1 ≤ turn.stride row.1
  promise : ∀ j < turn.count, claim.one.Promise (inputs j)
  /-- The numbers of the caller do not change with the turn. -/
  shared : ∀ j k, claim.own ≤ k → inputs j k = inputs 0 k
  /-- The registers, the constants and the stack hold what the claim says. -/
  registers : ∀ spot a, claim.visited spot.1 = false → claim.one.units.read spot = some a →
    ∃ b, before.read spot = some b ∧ Stands (turn.at_ 0) (inputs 0) claim.one.table a b
  /-- The memory holds every array at the place of the turn. -/
  arrays : ∀ j < turn.count, ∀ spot a, claim.visited spot.1 = true → claim.one.units.read spot = some a →
    ∃ b, before.read (moved claim.visits (turn.at_ j) spot) = some b ∧ Stands (turn.at_ j) (inputs j) claim.one.table a b

/-- What the caller finds after the call. -/
structure LoopClaim.Done (claim : LoopClaim) (turn : Turn) (inputs : Nat → Nat → Nat) (before after : Units MByte) : Prop where
  /-- Each array has the right answer. -/
  right : ∀ j < turn.count, ∃ out, claim.one.Right (inputs j) (fun k => moved claim.visits (turn.at_ j) (claim.one.keyAt k)) after out
  /-- The kept registers and the stack of the caller hold the bytes of before the call. -/
  same : ∀ spot ∈ claim.one.kept, claim.visited spot.1 = false → after.read spot = before.read spot
  /-- Every byte between and behind the arrays stays, and so does every array that only holds keys. -/
  beside : ∀ spot, claim.visited spot.1 = true →
    (∀ j < turn.count, ∀ own, claim.changes own = true → moved claim.visits (turn.at_ j) own ≠ spot) → after.read spot = before.read spot

/-! ### The check -/

/-- The compare of two registers at a line and the jump behind the compare: the two registers, the flag, and the
lines for "less" and for "not less". -/
def Program.compares (program : Program) (at_ : Nat) : Option (Spot × Spot × Spot × Nat × Nat) :=
  match program.memory at_, program.addresses at_, program.patterns at_, program.action at_ [] [] with
  | none, some [], some [], some { effects := [(flag, .compare a (.at_ b))], next := .line then_ } =>
    match program.memory then_, program.addresses then_, program.patterns then_, program.action then_ [] [] with
    | none, some [], some [], some { effects := [], next := .choose flag' yes no } =>
      if flag' = flag ∧ flag.1 < arrayUnit ∧ a.1 < arrayUnit ∧ b.1 < arrayUnit ∧ a.1 ≠ flag.1 ∧ b.1 ≠ flag.1 then some (a, b, flag, yes, no) else none
    | _, _, _, _ => none
  | _, _, _, _ => none

/-- Whether a byte has one meaning in every turn. -/
def LoopClaim.fixed (claim : LoopClaim) : SByte → Bool
  | .known _ => true
  | .part t _ => match claim.one.table.nodes[t]? with | some (.input k _) => claim.own ≤ k | _ => false
  | .loop .count .. | .loop (.stride _) .. => true
  | _ => false

/-- Whether a byte that the loop finds at the start of a turn follows from the byte `now` at the end of the turn
before. With `first`, the byte `now` is the byte before the first turn. -/
def LoopClaim.follows (claim : LoopClaim) (first : Bool) (head now : SByte) : Bool :=
  match head with
  | .unknown => true
  | .loop (.turn false) factor i => if first then now = .known (.num 0) else now = .loop (.turn true) factor i
  | .loop (.offset array false) factor i => if first then now = .known (.num 0) else now = .loop (.offset array true) factor i
  | head => claim.fixed head && now == head

/-- Whether `follows` holds for every register and every byte of the stack. -/
def LoopClaim.opens (claim : LoopClaim) (first : Bool) (head now : Units SByte) : Bool :=
  (List.range head.size).all fun unit => claim.visited unit ||
    (List.range (head.getD unit #[]).size).all fun i =>
      match head.read (unit, i), now.read (unit, i) with
      | some head, some now => claim.follows first head now
      | none, _ => true
      | _, _ => false

/-- Whether a turn gives every byte of the arrays back that the turn may not change. -/
def LoopClaim.restores (claim : LoopClaim) (before after : Units SByte) : Bool :=
  (List.range before.size).all fun unit => !claim.visited unit || (List.range (before.getD unit #[]).size).all fun i =>
    claim.changes (unit, i) || keeps [(unit, i)] before after

/-- What a search proposes about the loop: the lines of the two compares, and what the loop finds at the start
of every turn. -/
structure LoopPlan where
  first : Nat
  last : Nat
  head : Units SByte

/-- Whether eight bytes hold a number of the loop. -/
def holdsAmount (units : Units SByte) (spot : Spot) (amount : Amount) : Bool :=
  (List.range 8).all fun i => units.read (spot.1, spot.2 + i) == some (.loop amount 1 i)

def LoopClaim.check (claim : LoopClaim) (program : Program) (fuel : Nat) (search : Search) (plan : LoopPlan) : Bool :=
  let one := claim.one
  let machine := symbolic claim.visits
  one.sane &&
  -- The answer stands at bytes that a turn may change.
  ((List.range one.answers).all fun k => (List.range one.width).all fun i => claim.changes ((one.keyAt k).1, (one.keyAt k).2 + i)) &&
  -- Each turn starts with the names of the claim in the array.
  decide (plan.head.size = one.units.size) && ((List.range plan.head.size).all fun unit => !claim.visited unit || plan.head[unit]? == one.units[unit]?) &&
  match program.compares plan.first with
  | none => false
  | some (a, b, flag, yes, no) =>
    program.compares plan.last == some (a, b, flag, yes, no) &&
    holdsAmount plan.head a (.turn false) && holdsAmount plan.head b .count &&
    ((List.range 3).all fun i => plan.head.read (flag.1, flag.2 + i) == some .unknown) &&
    (match machine.run program (some plan.first) fuel 0 (claim.still one.units) one.table with
      | none => false
      | some (units, _) => claim.opens true plan.head units) &&
    (match machine.run program (some plan.last) fuel yes plan.head one.table with
      | none => false
      | some (units, table) => claim.opens false plan.head units &&
        claim.restores one.units units && one.answered units table search) &&
    (match machine.run program none fuel no (claim.still plan.head) one.table with
      | none => false
      | some (units, _) => one.kept.all fun spot => claim.visited spot.1 ||
        match one.units.read spot with
        | some byte => claim.fixed byte && units.read spot == some byte
        | none => false)

/-! ### Runs in parts -/

variable {B σ : Type}

theorem run_longer {kind : Kind B σ} {program : Program} {stop : Option Nat} (more : Nat) : ∀ {fuel at_ : Nat} {units : Units B} {s : σ} {out : Units B × σ},
    kind.run program stop fuel at_ units s = some out → kind.run program stop (fuel + more) at_ units s = some out
  | 0, _, _, _, _, h => by cases h
  | fuel + 1, at_, units, s, out, h => by
    rw [Nat.add_right_comm]
    unfold Kind.run at h ⊢
    split at h
    · rename_i e; rw [ite_eq_left e]; exact h
    · rename_i e
      rw [ite_eq_right e]
      simp only [Option.bind_eq_bind, Option.bind_eq_some_iff] at h ⊢
      obtain ⟨own, h1, h2⟩ := h
      refine ⟨own, h1, ?_⟩
      cases h3 : own.1 with
      | none => simp only [h3] at h2 ⊢; exact h2
      | some at' => simp only [h3] at h2 ⊢; exact run_longer more h2

/-- A run up to a line, and a run from the line on. -/
theorem run_then {kind : Kind B σ} {program : Program} {line : Nat} {rest : Nat} {out : Units B × σ} : ∀ {fuel at_ : Nat} {units middle : Units B} {s s' : σ},
    kind.run program (some line) fuel at_ units s = some (middle, s') → kind.run program none rest line middle s' = some out →
    kind.run program none (fuel + rest) at_ units s = some out
  | 0, _, _, _, _, _, h, _ => by cases h
  | fuel + 1, at_, units, middle, s, s', h, h' => by
    unfold Kind.run at h
    split at h
    · rename_i e
      cases h; cases e
      rw [Nat.add_comm]
      exact run_longer _ h'
    · simp only [Option.bind_eq_bind, Option.bind_eq_some_iff] at h
      obtain ⟨own, h1, h2⟩ := h
      rw [Nat.add_right_comm]
      unfold Kind.run
      rw [ite_eq_right (by simp)]
      simp only [Option.bind_eq_bind, Option.bind_eq_some_iff]
      refine ⟨own, h1, ?_⟩
      cases h3 : own.1 with
      | none => simp [h3] at h2
      | some at' => simp only [h3] at h2 ⊢; exact run_then h2 h'

/-- The compare and the jump on the real machine. -/
theorem compares_run {program : Program} {at_ : Nat} {a b flag : Spot} {yes no : Nat} (h : program.compares at_ = some (a, b, flag, yes, no))
    {units : Units MByte} {x y : Nat} (ha : units.word a = some (.num x)) (hb : units.word b = some (.num y))
    (room : ∀ i < 3, ∃ old, units.read (flag.1, flag.2 + i) = some old) :
    ∃ after, (∀ fuel, real.run program none (fuel + 2) at_ units () = real.run program none fuel (if signed64 x < signed64 y then yes else no) after ()) ∧
      (∀ spot, (∀ i < 3, spot ≠ (flag.1, flag.2 + i)) → after.read spot = units.read spot) ∧
      (∀ spot old, units.read spot = some old → ∃ new, after.read spot = some new) := by
  unfold Program.compares at h
  split at h
  rotate_left
  · cases h
  rename_i flag0 a0 b0 then_ m1 d1 p1 c1
  split at h
  rotate_left
  · cases h
  rename_i flag' yes' no' m2 d2 p2 c2
  split at h
  rotate_left
  · cases h
  rename_i own
  cases h
  obtain ⟨rfl, own, oa, ob, _, _⟩ := own
  -- The three bytes of the answer.
  obtain ⟨u1, w1⟩ := write_some (room 0 (by decide)).choose_spec (MByte.num (if signed64 x < signed64 y then 1 else 0))
  obtain ⟨o2, h2⟩ := room 1 (by decide)
  have r2 : ∃ old, u1.read (flag'.1, flag'.2 + 1) = some old := by rw [read_write w1]; split; exact ⟨_, rfl⟩; exact ⟨_, h2⟩
  obtain ⟨u2, w2⟩ := write_some r2.choose_spec (MByte.num (if x = y then 1 else 0))
  obtain ⟨o3, h3⟩ := room 2 (by decide)
  have r3 : ∃ old, u2.read (flag'.1, flag'.2 + 2) = some old := by
    rw [read_write w2]; split; exact ⟨_, rfl⟩; rw [read_write w1]; split; exact ⟨_, rfl⟩; exact ⟨_, h3⟩
  obtain ⟨u3, w3⟩ := write_some r3.choose_spec (MByte.num (if x < y then 1 else 0))
  have wrote : units.writes flag' (comparison x y) = some u3 := by
    simp only [Nat.add_zero] at w1
    simp [comparison, Units.writes, w1, w2, w3]
  have step1 : real.step program at_ units () = some (some then_, u3, ()) := by
    have na : named nowhere a = a := by simp [named, oa]
    have nb : named nowhere b = b := by simp [named, ob]
    have nf : named nowhere flag' = flag' := by simp [named, own]
    simp [Kind.step, Kind.operand, m1, d1, p1, c1, Kind.goes, Kind.works, Source.named, Input.named, na, nb, nf, real, realWork, ha, hb, Units.input, writeAll, wrote]
  have flagged : u3.read flag' = some (.num (if signed64 x < signed64 y then 1 else 0)) := by
    rw [read_write w3, ite_eq_right (by intro e; have := congrArg Prod.snd e; simp at this),
      read_write w2, ite_eq_right (by intro e; have := congrArg Prod.snd e; simp at this), read_write w1, ite_eq_left (by simp)]
  have step2 : real.step program then_ u3 () = some (some (if signed64 x < signed64 y then yes else no), u3, ()) := by
    have nf : named nowhere flag' = flag' := by simp [named, own]
    simp only [Kind.step, Kind.operand, m2, d2, p2, c2, Kind.goes, Kind.look, Kind.works, nf, real, flagged, writeAll, Option.bind_eq_bind, Option.bind_some,
      List.mapM_nil, Option.pure_def]
    by_cases less : signed64 x < signed64 y <;> simp [less]
  refine ⟨u3, fun fuel => ?_, fun spot ne => ?_, fun spot old h => ?_⟩
  · rw [Kind.run, ite_eq_right (by simp), step1]
    simp only [Option.bind_eq_bind, Option.bind_some]
    rw [Kind.run, ite_eq_right (by simp), step2]
    rfl
  · rw [read_write w3, ite_eq_right (ne 2 (by decide)), read_write w2, ite_eq_right (ne 1 (by decide)), read_write w1, ite_eq_right (ne 0 (by decide))]
  · rw [read_write w3]; split; exact ⟨_, rfl⟩
    rw [read_write w2]; split; exact ⟨_, rfl⟩
    rw [read_write w1]; split; exact ⟨_, rfl⟩
    exact ⟨_, h⟩

/-! ### Bytes from turn to turn -/

theorem LoopClaim.still_read (claim : LoopClaim) (units : Units SByte) (spot : Spot) :
    (claim.still units).read spot = if claim.visited spot.1 then none else units.read spot := by
  simp only [LoopClaim.still, Units.read, Array.getElem?_mapIdx, Option.bind_eq_bind]
  cases units[spot.1]? with
  | none => simp
  | some bytes => by_cases h : claim.visited spot.1 <;> simp [h]

theorem LoopClaim.moved_still {claim : LoopClaim} {turn : Turn} {spot : Spot} (h : claim.visited spot.1 = false) : moved claim.visits turn spot = spot := by
  unfold LoopClaim.visited at h
  simp [moved, Option.isSome_eq_false_iff.mp h |> Option.isNone_iff_eq_none.mp]

theorem moved_unit (visits : Visits) (turn : Turn) (spot : Spot) : (moved visits turn spot).1 = spot.1 := by
  unfold moved; split <;> rfl

variable {claim : LoopClaim} {turn : Turn} {inputs : Nat → Nat → Nat}

/-- A byte with one meaning in every turn. -/
theorem LoopClaim.fixed_sound (shared : ∀ j k, claim.own ≤ k → inputs j k = inputs 0 k) {byte : SByte} (h : claim.fixed byte = true) {table : Table}
    (grows : claim.one.table.Grows table) {i : Nat} (j : Nat) {x : MByte} (stands : Stands (turn.at_ i) (inputs i) table byte x) :
    Stands (turn.at_ j) (inputs j) claim.one.table byte x := by
  cases byte with
  | known => exact stands
  | part t p =>
    simp only [LoopClaim.fixed] at h
    split at h
    · rename_i k w node
      have own := of_decide_eq_true h
      obtain ⟨_, e⟩ := stands
      refine ⟨Table.lt_of_node node, ?_⟩
      rw [e, table.value_node _ (grows.node node), claim.one.table.value_node _ node]
      simp only [Node.value]
      rw [shared i k own, shared j k own]
    · cases h
  | loop amount factor p =>
    cases amount with
    | count => exact stands
    | stride => exact stands
    | turn => cases h
    | offset => cases h
  | any => cases h
  | unknown => cases h

/-- What the loop finds at the start of a turn, from the bytes at the end of the turn before. -/
theorem LoopClaim.follows_sound (shared : ∀ j k, claim.own ≤ k → inputs j k = inputs 0 k) {first : Bool} {head now : SByte} (h : claim.follows first head now = true)
    {table : Table} (grows : claim.one.table.Grows table) {i j : Nat} (next : if first then j = 0 else j = i + 1) {x : MByte}
    (stands : Stands (turn.at_ i) (inputs i) table now x) : Stands (turn.at_ j) (inputs j) claim.one.table head x := by
  unfold LoopClaim.follows at h
  split at h
  · trivial
  · rename_i factor p
    cases first with
    | true =>
      simp only [ite_true] at h next
      subst next
      have e := of_decide_eq_true h; subst e
      simp only [Stands] at stands ⊢
      simp [stands, Amount.value, Turn.at_, byteOf_zero]
    | false =>
      simp only [Bool.false_eq_true, ite_false] at h next
      subst next
      have e := of_decide_eq_true h; subst e
      exact stands
  · rename_i array factor p
    cases first with
    | true =>
      simp only [ite_true] at h next
      subst next
      have e := of_decide_eq_true h; subst e
      simp only [Stands] at stands ⊢
      simp [stands, Amount.value, Turn.at_, byteOf_zero]
    | false =>
      simp only [Bool.false_eq_true, ite_false] at h next
      subst next
      have e := of_decide_eq_true h; subst e
      exact stands
  · simp only [Bool.and_eq_true, beq_iff_eq] at h
    obtain ⟨fixed, rfl⟩ := h
    exact LoopClaim.fixed_sound shared fixed grows j stands

theorem LoopClaim.opens_sound {first : Bool} {head now : Units SByte} (h : claim.opens first head now = true) {spot : Spot} (still : claim.visited spot.1 = false)
    {a : SByte} (ha : head.read spot = some a) : ∃ x, now.read spot = some x ∧ claim.follows first a x = true := by
  obtain ⟨unit, i⟩ := spot
  have hr := ha
  simp only [Units.read, Option.bind_eq_bind, Option.bind_eq_some_iff] at ha
  obtain ⟨bytes, h1, h2⟩ := ha
  obtain ⟨hu, e⟩ := Array.getElem?_eq_some_iff.mp h1
  obtain ⟨hi, _⟩ := Array.getElem?_eq_some_iff.mp h2
  have own := List.all_eq_true.mp h unit (List.mem_range.mpr hu)
  rw [show claim.visited unit = false from still, Bool.false_or] at own
  have own := List.all_eq_true.mp own i (List.mem_range.mpr (by simpa [Array.getD_eq_getD_getElem?, h1] using hi))
  rw [hr] at own
  cases hn : now.read (unit, i) with
  | none => simp [hn] at own
  | some x => exact ⟨x, rfl, by simpa [hn] using own⟩

theorem holdsAmount_word {units : Units SByte} {spot : Spot} {amount : Amount} (h : holdsAmount units spot amount = true)
    {real_ : Units MByte} {turn : Turn} {inputs : Nat → Nat} {table : Table}
    (alike : ∀ i, ∀ a, units.read (spot.1, spot.2 + i) = some a → ∃ b, real_.read (spot.1, spot.2 + i) = some b ∧ Stands turn inputs table a b)
    (small : amount.value turn < 2 ^ 64) : real_.word spot = some (.num (amount.value turn)) := by
  have bytes : real_.reads spot 8 = some ((List.range 8).map fun i => .num (byteOf (amount.value turn) i)) := by
    have own : ∀ l : List Nat, (∀ i ∈ l, i < 8) → l.mapM (fun k => real_.read (spot.1, spot.2 + k)) = some (l.map fun i => MByte.num (byteOf (amount.value turn) i)) := by
      intro l
      induction l with
      | nil => intro _; rfl
      | cons i l ih =>
        intro less
        have e := eq_of_beq (List.all_eq_true.mp h i (List.mem_range.mpr (less i (by simp))))
        obtain ⟨b, hb, sb⟩ := alike i _ e
        have sb : b = _ := sb
        rw [Nat.one_mul, Nat.mod_eq_of_lt small] at sb
        rw [List.mapM_cons, hb, ih fun k hk => less k (by simp [hk]), sb]
        rfl
    exact own _ fun i hi => List.mem_range.mp hi
  simp [Units.word, bytes, wordOf_num _ small]

/-! ### The turns -/

/-- What holds on the real machine at the start of the turn `j`. -/
structure LoopClaim.Before (claim : LoopClaim) (turn : Turn) (inputs : Nat → Nat → Nat) (head : Units SByte) (before : Units MByte) (j : Nat) (units : Units MByte) : Prop where
  registers : ∀ spot a, claim.visited spot.1 = false → head.read spot = some a →
    ∃ b, units.read spot = some b ∧ Stands (turn.at_ j) (inputs j) claim.one.table a b
  /-- The arrays of the later turns are the arrays of the caller. -/
  later : ∀ j', j ≤ j' → j' < turn.count → ∀ spot, claim.visited spot.1 = true → (claim.one.units.read spot).isSome = true →
    units.read (moved claim.visits (turn.at_ j') spot) = before.read (moved claim.visits (turn.at_ j') spot)
  /-- The arrays of the earlier turns hold the answers. -/
  right : ∀ j' < j, ∃ out, claim.one.Right (inputs j') (fun k => moved claim.visits (turn.at_ j') (claim.one.keyAt k)) units out
  beside : ∀ spot, claim.visited spot.1 = true →
    (∀ j' < j, ∀ own, claim.changes own = true → moved claim.visits (turn.at_ j') own ≠ spot) → units.read spot = before.read spot

theorem LoopClaim.visited_of_changes (claim : LoopClaim) {spot : Spot} (h : claim.changes spot = true) : claim.visited spot.1 = true := by
  unfold LoopClaim.changes at h
  unfold LoopClaim.visited
  split at h
  · rename_i e; rw [e]; rfl
  · cases h

/-- The bytes that a turn may change belong to no array of another turn that matters: to no byte of a later
array, and to no answer of an earlier turn. -/
theorem LoopClaim.apart_later (apart : ∀ row ∈ claim.visits, claim.changed row.1 ≤ turn.stride row.1)
    {j j' : Nat} (less : j < j') {own spot : Spot} (changes : claim.changes own = true) :
    moved claim.visits (turn.at_ j) own ≠ moved claim.visits (turn.at_ j') spot := by
  intro e
  have unit : own.1 = spot.1 := by have := congrArg Prod.fst e; rwa [moved_unit, moved_unit] at this
  obtain ⟨row, hr⟩ := Option.isSome_iff_exists.mp (claim.visited_of_changes changes)
  have small : own.2 < turn.stride row.1 * row.2 := by
    simp only [LoopClaim.changes, hr, decide_eq_true_eq] at changes
    exact Nat.lt_of_lt_of_le changes (Nat.mul_le_mul_right _ (apart row (Visits.mem_of_row hr)))
  have e := congrArg Prod.snd e
  rw [unit] at hr
  simp only [moved, unit, hr, Turn.at_, Nat.mul_assoc] at e
  generalize turn.stride row.1 * row.2 = size at *
  have : (j + 1) * size ≤ j' * size := Nat.mul_le_mul_right _ less
  rw [Nat.add_mul] at this
  omega

theorem Claim.Right.congr {one : Claim} {inputs : Nat → Nat} {place : Nat → Spot} {units units' : Units MByte} {out : Nat → Nat} (right : one.Right inputs place units out)
    (same : ∀ k < one.answers, ∀ i < one.width, units'.read ((place k).1, (place k).2 + i) = units.read ((place k).1, (place k).2 + i)) :
    one.Right inputs place units' out where
  inOrder := right.inOrder
  keys := right.keys
  holds k hk := by
    rw [← right.holds k hk]
    have : ∀ l : List Nat, (∀ i ∈ l, i < one.width) →
        l.mapM (fun i => units'.read ((place k).1, (place k).2 + i)) = l.mapM (fun i => units.read ((place k).1, (place k).2 + i)) := by
      intro l
      induction l with
      | nil => intro _; rfl
      | cons i l ih =>
        intro less
        rw [List.mapM_cons, List.mapM_cons, same k hk i (less i (by simp)), ih fun i hi => less i (by simp [hi])]
    exact this _ fun i hi => List.mem_range.mp hi

/-- A function that passes the check keeps the promise of the claim: for every count of arrays, every stride and
all keys, the real run ends, each array has the right answer, and the other bytes stay. -/
theorem LoopClaim.check_sound {program : Program} {fuel : Nat} {search : Search} {plan : LoopPlan}
    (h : claim.check program fuel search plan = true) (fits : ∀ turn, program.Fits (moved claim.visits turn))
    {before : Units MByte} (arrives : claim.Arrives turn inputs before) :
    ∃ steps after, real.run program none steps 0 before () = some (after, ()) ∧ claim.Done turn inputs before after := by
  simp only [LoopClaim.check, Bool.and_eq_true] at h
  obtain ⟨⟨⟨⟨sane, places⟩, size⟩, arrays⟩, h⟩ := h
  have size := of_decide_eq_true size
  split at h
  · cases h
  rename_i a b flag yes no first
  simp only [Bool.and_eq_true] at h
  obtain ⟨⟨⟨⟨⟨⟨last, holdsTurn⟩, holdsCount⟩, flags⟩, opening⟩, turning⟩, ending⟩ := h
  have last := eq_of_beq last
  have good : claim.one.table.Good := Claim.good_of_plain (by simp only [Claim.sane, Bool.and_eq_true] at sane; exact sane.1.1.2)
  have shared := arrives.shared
  -- The registers of the compare are no arrays.
  obtain ⟨flagOwn, aOwn, bOwn, aFlag, bFlag⟩ : flag.1 < arrayUnit ∧ a.1 < arrayUnit ∧ b.1 < arrayUnit ∧ a.1 ≠ flag.1 ∧ b.1 ≠ flag.1 := by
    unfold Program.compares at first
    split at first
    · split at first
      · split at first
        · rename_i own; cases first; exact ⟨own.2.1, own.2.2.1, own.2.2.2.1, own.2.2.2.2.1, own.2.2.2.2.2⟩
        · cases first
      · cases first
    · cases first
  have noArray {unit : Nat} (less : unit < arrayUnit) : claim.visited unit = false := by
    unfold LoopClaim.visited Visits.row; rw [ite_eq_right (by omega)]; rfl
  have noFlag {unit : Nat} (own : claim.visited unit = true) : unit ≠ flag.1 := fun e => by rw [e, noArray flagOwn] at own; cases own
  have small (j : Nat) (less : j ≤ turn.count) : (turn.at_ j).Small claim.visits := fun row hr => by
    have := arrives.rows row hr
    have : j * (turn.stride row.1 * row.2) ≤ turn.count * (turn.stride row.1 * row.2) := Nat.mul_le_mul_right _ less
    simp only [Turn.at_]
    rw [Nat.mul_assoc] at *
    omega
  -- The array of the plan is the array of the claim.
  have array {spot : Spot} (own : claim.visited spot.1 = true) : plan.head.read spot = claim.one.units.read spot := by
    by_cases less : spot.1 < plan.head.size
    · have := List.all_eq_true.mp arrays spot.1 (List.mem_range.mpr less)
      rw [own, Bool.not_true, Bool.false_or] at this
      simp only [Units.read]; rw [eq_of_beq this]
    · simp only [Units.read]
      rw [Array.getElem?_eq_none (by omega), Array.getElem?_eq_none (by omega)]
  -- The compare sends the run to the next turn while a turn is left.
  have compare {line : Nat} (compares : program.compares line = some (a, b, flag, yes, no)) {j : Nat} (less : j ≤ turn.count) {units : Units MByte}
      (holds : ∀ spot x, claim.visited spot.1 = false → plan.head.read spot = some x → ∃ y, units.read spot = some y ∧ Stands (turn.at_ j) (inputs j) claim.one.table x y) :
      ∃ after, (∀ fuel, real.run program none (fuel + 2) line units () = real.run program none fuel (if j < turn.count then yes else no) after ()) ∧
        (∀ spot, spot.1 ≠ flag.1 → after.read spot = units.read spot) ∧
        (∀ spot x, claim.visited spot.1 = false → plan.head.read spot = some x → ∃ y, after.read spot = some y ∧ Stands (turn.at_ j) (inputs j) claim.one.table x y) := by
    have count := arrives.count
    have wa : units.word a = some (.num j) := holdsAmount_word holdsTurn (fun i x hx => holds (a.1, a.2 + i) x (noArray aOwn) hx)
      (by simp only [Amount.value, Turn.at_, Bool.toNat_false]; omega)
    have wb : units.word b = some (.num turn.count) := holdsAmount_word (turn := turn.at_ j) holdsCount (fun i x hx => holds (b.1, b.2 + i) x (noArray bOwn) hx)
      (show turn.count < 2 ^ 64 by omega)
    have unknown (i : Nat) (hi : i < 3) : plan.head.read (flag.1, flag.2 + i) = some .unknown := eq_of_beq (List.all_eq_true.mp flags i (List.mem_range.mpr hi))
    obtain ⟨after, runs, same, stays⟩ := compares_run compares wa wb fun i hi => by
      obtain ⟨y, hy, _⟩ := holds (flag.1, flag.2 + i) _ (noArray flagOwn) (unknown i hi); exact ⟨y, hy⟩
    have e : (signed64 j < signed64 turn.count) = (j < turn.count) := by
      unfold signed64; rw [ite_eq_left (by omega), ite_eq_left (by omega)]; exact propext Int.ofNat_lt
    simp only [e] at runs
    refine ⟨after, runs, fun spot ne => same spot fun i _ e => ne (by rw [e]), fun spot x still hx => ?_⟩
    obtain ⟨y, hy, sy⟩ := holds spot x still hx
    by_cases three : ∃ i < 3, spot = (flag.1, flag.2 + i)
    · obtain ⟨i, hi, rfl⟩ := three
      rw [unknown i hi] at hx; cases hx
      obtain ⟨z, hz⟩ := stays _ _ hy
      exact ⟨z, hz, trivial⟩
    · exact ⟨y, by rw [same spot fun i hi e => three ⟨i, hi, e⟩]; exact hy, sy⟩
  -- The run from the start of a turn on, by the count of the turns that are left.
  have turns : ∀ left j units, j + left = turn.count → claim.Before turn inputs plan.head before j units →
      ∃ steps after, real.run program none steps (if j < turn.count then yes else no) units () = some (after, ()) ∧ claim.Done turn inputs before after := by
    intro left
    induction left with
    | zero =>
      intro j units e own
      have e : j = turn.count := by omega
      subst e
      -- No turn is left: the lines behind the loop give the kept registers back.
      split at ending
      · cases ending
      rename_i units' table' run
      have start : Alike (moved claim.visits (turn.at_ turn.count)) (Stands (turn.at_ turn.count) (inputs turn.count) claim.one.table) (claim.still plan.head) units := by
        intro spot x hx
        rw [LoopClaim.still_read] at hx
        split at hx
        · cases hx
        · rename_i still
          rw [LoopClaim.moved_still (by simpa using still)]
          exact own.registers spot x (by simpa using still) hx
      obtain ⟨after, hreal, alike, _, grows, _, beside⟩ := run_alike (symbolic_simulates (small _ (Nat.le_refl _)) _) (fits _) () good start run
      have arrays {spot : Spot} (visited : claim.visited spot.1 = true) : after.read spot = units.read spot := by
        refine beside spot fun own x hx e => ?_
        rw [LoopClaim.still_read] at hx
        have : own.1 = spot.1 := by rw [← moved_unit claim.visits (turn.at_ turn.count) own, e]
        rw [this, visited] at hx
        cases hx
      refine ⟨fuel, after, by rw [ite_eq_right (Nat.lt_irrefl _)]; exact hreal, ?_, ?_, ?_⟩
      · intro j less
        obtain ⟨out, right⟩ := own.right j less
        refine ⟨out, right.congr fun k hk i hi => arrays ?_⟩
        rw [moved_unit]
        exact claim.visited_of_changes (spot := ((claim.one.keyAt k).1, (claim.one.keyAt k).2 + i)) (List.all_eq_true.mp (List.all_eq_true.mp places k (List.mem_range.mpr hk)) i (List.mem_range.mpr hi))
      · intro spot hs still
        have := List.all_eq_true.mp ending spot hs
        rw [still, Bool.false_or] at this
        split at this
        · rename_i byte hb
          simp only [Bool.and_eq_true, beq_iff_eq] at this
          obtain ⟨fixed, hr⟩ := this
          obtain ⟨x, hx, sx⟩ := arrives.registers spot byte still hb
          obtain ⟨y, hy, sy⟩ := alike spot byte hr
          rw [LoopClaim.moved_still still] at hy
          have sy := claim.fixed_sound shared fixed grows 0 sy
          rw [hx, hy]
          -- Both bytes are the byte of one name.
          cases byte with
          | known => rw [show x = _ from sx, show y = _ from sy]
          | part => rw [sx.2, sy.2]
          | loop => rw [show x = _ from sx, show y = _ from sy]
          | any => cases fixed
          | unknown => cases fixed
        · cases this
      · intro spot visited free
        rw [arrays visited]
        exact own.beside spot visited free
    | succ left ih =>
      intro j units e own
      have less : j < turn.count := by omega
      rw [ite_eq_left less]
      split at turning
      · cases turning
      rename_i units' table' run
      simp only [Bool.and_eq_true] at turning
      obtain ⟨⟨back, kept⟩, answered⟩ := turning
      have start : Alike (moved claim.visits (turn.at_ j)) (Stands (turn.at_ j) (inputs j) claim.one.table) plan.head units := by
        intro spot x hx
        cases visited : claim.visited spot.1 with
        | false => rw [LoopClaim.moved_still visited]; exact own.registers spot x visited hx
        | true =>
          rw [array visited] at hx
          rw [own.later j (Nat.le_refl _) less spot visited (by rw [hx]; rfl)]
          exact arrives.arrays j less spot x visited hx
      obtain ⟨middle, hreal, alike, good', grows, _, beside⟩ := run_alike (symbolic_simulates (small j (by omega)) _) (fits _) () good start run
      have moves := moved_moves claim.visits (turn.at_ j)
      -- A byte of the arrays changes at the places that the turn may change alone.
      have arrays {spot : Spot} (visited : claim.visited spot.1 = true) (free : ∀ own, claim.changes own = true → moved claim.visits (turn.at_ j) own ≠ spot) :
          middle.read spot = units.read spot := by
        by_cases covered : ∃ own x, plan.head.read own = some x ∧ moved claim.visits (turn.at_ j) own = spot
        · obtain ⟨own', x, hx, rfl⟩ := covered
          rw [moved_unit] at visited
          rw [array visited] at hx
          -- The turn gives the byte back.
          have no : claim.changes own' = false := by
            cases c : claim.changes own' with
            | false => rfl
            | true => exact absurd rfl (free own' c)
          have startOne : Alike (moved claim.visits (turn.at_ j)) (fun (a : SByte) (b : MByte) => Stands (turn.at_ j) (inputs j) claim.one.table a b) plan.head units := start
          have hx' := hx
          simp only [Units.read, Option.bind_eq_bind, Option.bind_eq_some_iff] at hx'
          obtain ⟨bytes, h1, h2⟩ := hx'
          obtain ⟨hu, _⟩ := Array.getElem?_eq_some_iff.mp h1
          obtain ⟨hi, _⟩ := Array.getElem?_eq_some_iff.mp h2
          have := List.all_eq_true.mp kept own'.1 (List.mem_range.mpr hu)
          rw [visited, Bool.not_true, Bool.false_or] at this
          have := List.all_eq_true.mp this own'.2 (List.mem_range.mpr (by simpa [Array.getD_eq_getD_getElem?, h1] using hi))
          rw [no, Bool.false_or] at this
          have hs : own' ∈ [own'] := List.mem_singleton.mpr rfl
          have single : keeps [own'] plan.head units' = true := by
            simp only [keeps, List.all_cons, List.all_nil, Bool.and_true] at this ⊢
            rw [array visited]; exact this
          exact keeps_sound single grows startOne alike own' hs
        · exact beside spot fun own x hx e => covered ⟨own, x, hx, e⟩
      -- The registers at the end of the turn are the registers at the start of the next turn.
      have next : ∀ spot x, claim.visited spot.1 = false → plan.head.read spot = some x →
          ∃ y, middle.read spot = some y ∧ Stands (turn.at_ (j + 1)) (inputs (j + 1)) claim.one.table x y := by
        intro spot x still hx
        obtain ⟨now, hn, follows⟩ := claim.opens_sound back still hx
        obtain ⟨y, hy, sy⟩ := alike spot now hn
        rw [LoopClaim.moved_still still] at hy
        exact ⟨y, hy, claim.follows_sound shared follows grows (by simp) sy⟩
      obtain ⟨after, runs, same, registers⟩ := compare last (by omega) next
      have same {spot : Spot} (visited : claim.visited spot.1 = true) : after.read spot = middle.read spot := same spot (noFlag visited)
      have place (k : Nat) (hk : k < claim.one.answers) (i : Nat) (hi : i < claim.one.width) :
          claim.changes ((claim.one.keyAt k).1, (claim.one.keyAt k).2 + i) = true :=
        List.all_eq_true.mp (List.all_eq_true.mp places k (List.mem_range.mpr hk)) i (List.mem_range.mpr hi)
      have visitedPlace (k : Nat) (hk : k < claim.one.answers) (i : Nat) (hi : i < claim.one.width) : claim.visited (claim.one.keyAt k).1 = true :=
        claim.visited_of_changes (spot := ((claim.one.keyAt k).1, (claim.one.keyAt k).2 + i)) (place k hk i hi)
      obtain ⟨steps, final, hfinal, done⟩ := ih (j + 1) after (by omega) {
        registers := registers
        later := fun j' less' small' spot visited isSome => by
          rw [same (by rw [moved_unit]; exact visited), arrays (by rw [moved_unit]; exact visited) fun own' changes => LoopClaim.apart_later arrives.apart less' changes]
          exact own.later j' (by omega) small' spot visited isSome
        right := fun j' less' => by
          by_cases e' : j' = j
          · subst e'
            obtain ⟨out, right⟩ := Claim.answered_sound sane good' grows answered moves (inputs j') (arrives.promise j' less) alike
            exact ⟨out, right.congr fun k hk i hi => same (by rw [moved_unit]; exact visitedPlace k hk i hi)⟩
          · obtain ⟨out, right⟩ := own.right j' (by omega)
            refine ⟨out, right.congr fun k hk i hi => ?_⟩
            have visited : claim.visited ((moved claim.visits (turn.at_ j') (claim.one.keyAt k)).1, (moved claim.visits (turn.at_ j') (claim.one.keyAt k)).2 + i).1 = true := by
              rw [moved_unit]; exact visitedPlace k hk i hi
            rw [same visited, arrays visited]
            intro own' _ hit
            have moves' := moved_moves claim.visits (turn.at_ j')
            rw [← moves'.row] at hit
            exact LoopClaim.apart_later arrives.apart (show j' < j by omega) (place k hk i hi) hit.symm
        beside := fun spot visited free => by
          rw [same visited, arrays visited (free j (by omega))]
          exact own.beside spot visited fun j' less' => free j' (by omega) }
      exact ⟨fuel + (steps + 2), final, run_then hreal (by rw [runs]; exact hfinal), done⟩
  -- The lines before the loop.
  split at opening
  · cases opening
  rename_i units table run
  have start : Alike (moved claim.visits (turn.at_ 0)) (Stands (turn.at_ 0) (inputs 0) claim.one.table) (claim.still claim.one.units) before := by
    intro spot x hx
    rw [LoopClaim.still_read] at hx
    split at hx
    · cases hx
    · rename_i still
      rw [LoopClaim.moved_still (by simpa using still)]
      exact arrives.registers spot x (by simpa using still) hx
  obtain ⟨middle, hreal, alike, _, grows, _, beside⟩ := run_alike (symbolic_simulates (small 0 (by omega)) _) (fits _) () good start run
  have arrays {spot : Spot} (visited : claim.visited spot.1 = true) : middle.read spot = before.read spot := by
    refine beside spot fun own x hx e => ?_
    rw [LoopClaim.still_read] at hx
    have : own.1 = spot.1 := by rw [← moved_unit claim.visits (turn.at_ 0) own, e]
    rw [this, visited] at hx
    cases hx
  obtain ⟨after, runs, same, registers⟩ := compare first (Nat.zero_le _) fun spot x still hx => by
    obtain ⟨now, hn, follows⟩ := claim.opens_sound opening still hx
    obtain ⟨y, hy, sy⟩ := alike spot now hn
    rw [LoopClaim.moved_still still] at hy
    exact ⟨y, hy, claim.follows_sound shared follows grows (by simp) sy⟩
  obtain ⟨steps, final, hfinal, done⟩ := turns turn.count 0 after (by omega) {
    registers := registers
    later := fun j _ _ spot visited _ => by
      have visited : claim.visited (moved claim.visits (turn.at_ j) spot).1 = true := by rw [moved_unit]; exact visited
      rw [same _ (noFlag visited), arrays visited]
    right := fun j less => absurd less (Nat.not_lt_zero _)
    beside := fun spot visited _ => by rw [same _ (noFlag visited), arrays visited] }
  exact ⟨fuel + (steps + 2), final, run_then hreal (by rw [runs]; exact hfinal), done⟩

end Sortnet
#print axioms Sortnet.LoopClaim.check_sound
