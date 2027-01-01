import SortnetProofs.Machine

/-!
Two machines that work alike stay alike. The theorem of the page carries a run of one kind of machine
over to a run of another kind, from what the two kinds do with one source.

The bytes of the first machine can stand at other spots of the second machine: `move` gives the spots. A
function that visits one array after another has one proof about one array, and `move` puts the array of
the proof on each array in turn.
-/

namespace Sortnet

/-- The units hold related bytes: each byte of the first machine has a partner in the second machine. -/
def Alike (move : Spot → Spot) (R : A → B → Prop) (left : Units A) (right : Units B) : Prop :=
  ∀ spot a, left.read spot = some a → ∃ b, right.read (move spot) = some b ∧ R a b

/-- Every byte without a partner in the first machine stays. -/
def Beside (move : Spot → Spot) (left : Units A) (right right' : Units B) : Prop :=
  ∀ spot, (∀ own a, left.read own = some a → move own ≠ spot) → right'.read spot = right.read spot

/-- Two units with one shape. -/
def Shape (left left' : Units A) : Prop := ∀ spot, (left.read spot).isSome = (left'.read spot).isSome

/-- What the spots of the second machine must keep: the registers stay, and the bytes of a unit stay in a row. -/
structure Moves (move : Spot → Spot) : Prop where
  own : ∀ spot, spot.1 < arrayUnit → move spot = spot
  nowhere : move nowhere = nowhere
  row : ∀ spot k, move (spot.1, spot.2 + k) = ((move spot).1, (move spot).2 + k)
  apart : ∀ a b, move a = move b → a = b

/-- Every byte stands at the spot of the first machine. -/
theorem Moves.id : Moves id := ⟨fun _ _ => rfl, rfl, fun _ _ => rfl, fun _ _ h => h⟩

theorem Moves.named {move : Spot → Spot} (moves : Moves move) (memory spot : Spot) :
    move (Sortnet.named memory spot) = Sortnet.named (move memory) spot := by
  unfold Sortnet.named
  split
  · rename_i h; exact moves.own spot h
  · exact moves.row memory spot.2

/-- Lists of one length whose members stand in the relation. -/
inductive Each (R : A → B → Prop) : List A → List B → Prop
  | nil : Each R [] []
  | cons : R a b → Each R as bs → Each R (a :: as) (b :: bs)

theorem read_write {units units' : Units B} {spot : Spot} {byte : B} (h : units.write spot byte = some units') (at_ : Spot) :
    units'.read at_ = if at_ = spot then some byte else units.read at_ := by
  obtain ⟨u, i⟩ := spot
  obtain ⟨v, j⟩ := at_
  simp only [Units.write] at h
  split at h
  · rename_i hu
    split at h
    · rename_i hi
      cases h
      simp only [Units.read, Option.bind_eq_bind, Array.getElem?_modify, Prod.mk.injEq]
      by_cases e : u = v
      · subst e
        simp only [Array.getElem?_eq_getElem hu, ite_true, Option.map_some, Option.bind_some, Array.getElem?_setIfInBounds, true_and]
        by_cases e' : i = j
        · subst e'; simp [hi]
        · simp [e', Ne.symm e']
      · simp [e, Ne.symm e]
    · cases h
  · cases h

theorem write_some {units : Units B} {spot : Spot} {old : B} (h : units.read spot = some old) (byte : B) :
    ∃ units', units.write spot byte = some units' := by
  obtain ⟨u, i⟩ := spot
  simp only [Units.read, Option.bind_eq_bind, Option.bind_eq_some_iff] at h
  obtain ⟨unit, h1, h2⟩ := h
  obtain ⟨hu, e⟩ := Array.getElem?_eq_some_iff.mp h1
  obtain ⟨hi, _⟩ := Array.getElem?_eq_some_iff.mp h2
  subst e
  exact ⟨_, by simp only [Units.write, hu, hi, dite_eq_left, ite_eq_left]; rfl⟩

theorem write_read {units units' : Units B} {spot : Spot} {byte : B} (h : units.write spot byte = some units') :
    ∃ old, units.read spot = some old := by
  obtain ⟨u, i⟩ := spot
  simp only [Units.write] at h
  split at h
  · rename_i hu
    split at h
    · rename_i hi
      exact ⟨units[u][i], by simp [Units.read, hu, hi]⟩
    · cases h
  · cases h

variable {A B σ τ : Type} {R : A → B → Prop} {move : Spot → Spot}

theorem Shape.refl (units : Units A) : Shape units units := fun _ => rfl
theorem Shape.trans {a b c : Units A} (h : Shape a b) (k : Shape b c) : Shape a c := fun spot => (h spot).trans (k spot)
theorem Shape.write {units units' : Units A} {spot : Spot} {byte : A} (h : units.write spot byte = some units') : Shape units units' := by
  intro at_
  rw [read_write h]
  split
  · rename_i e; obtain ⟨old, ho⟩ := write_read h; rw [e, ho]; rfl
  · rfl

theorem Beside.refl (left : Units A) (right : Units B) : Beside move left right right := fun _ _ => rfl
theorem Beside.trans {left left' : Units A} {a b c : Units B} (shape : Shape left left') (h : Beside move left a b) (k : Beside move left' b c) :
    Beside move left a c := by
  intro spot free
  rw [k spot fun own x hx => ?_, h spot free]
  have := shape own
  rw [hx] at this
  obtain ⟨y, hy⟩ := Option.isSome_iff_exists.mp this
  exact free own y hy

/-- What a write on the first machine gives for the second machine. -/
theorem Alike.write (moves : Moves move) {left left' : Units A} {right : Units B} (alike : Alike move R left right) {spot : Spot} {a : A} {b : B}
    (r : R a b) (h : left.write spot a = some left') :
    ∃ right', right.write (move spot) b = some right' ∧ Alike move R left' right' ∧ Shape left left' ∧ Beside move left right right' := by
  obtain ⟨old, ho⟩ := write_read h
  obtain ⟨old', ho', _⟩ := alike spot old ho
  obtain ⟨right', hr⟩ := write_some ho' b
  refine ⟨right', hr, fun at_ x hx => ?_, .write h, fun at_ free => ?_⟩
  · rw [read_write h] at hx
    rw [read_write hr]
    split at hx
    · rename_i e; cases hx; subst e; exact ⟨b, by simp, r⟩
    · rename_i ne
      rw [ite_eq_right fun e => ne (moves.apart _ _ e)]
      exact alike at_ x hx
  · rw [read_write hr, ite_eq_right (Ne.symm (free spot old ho))]

theorem Alike.writes (moves : Moves move) {bs : List B} {as : List A} (each : Each R as bs) : ∀ {left left' : Units A} {right : Units B} {spot : Spot},
    Alike move R left right → left.writes spot as = some left' →
    ∃ right', right.writes (move spot) bs = some right' ∧ Alike move R left' right' ∧ Shape left left' ∧ Beside move left right right' := by
  induction each with
  | nil => intro left left' right spot alike h; cases h; exact ⟨right, rfl, alike, .refl _, .refl _ _⟩
  | cons r _ ih =>
    intro left left' right spot alike h
    simp only [Units.writes, Option.bind_eq_bind, Option.bind_eq_some_iff] at h
    obtain ⟨middle, h1, h2⟩ := h
    obtain ⟨middle', h1', alike', shape1, beside1⟩ := alike.write moves r h1
    obtain ⟨right', h2', alike'', shape2, beside2⟩ := ih alike' h2
    rw [moves.row spot 1] at h2'
    exact ⟨right', by simp [Units.writes, h1', h2'], alike'', shape1.trans shape2, beside1.trans shape1 beside2⟩

theorem Each.mapM {f : S → Option A} {g : S → Option B} (h : ∀ s a, f s = some a → ∃ b, g s = some b ∧ R a b) :
    ∀ {l : List S} {as : List A}, l.mapM f = some as → ∃ bs, l.mapM g = some bs ∧ Each R as bs
  | [], _, e => by simp at e; subst e; exact ⟨[], by simp, .nil⟩
  | s :: l, _, e => by
    simp only [List.mapM_cons, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def, Option.some.injEq] at e
    obtain ⟨a, ha, as, has, rfl⟩ := e
    obtain ⟨b, hb, r⟩ := h s a ha
    obtain ⟨bs, hbs, each⟩ := Each.mapM h has
    exact ⟨b :: bs, by simp [hb, hbs], .cons r each⟩

theorem Alike.reads (moves : Moves move) {left : Units A} {right : Units B} (alike : Alike move R left right) {spot : Spot} {count : Nat} {as : List A}
    (h : left.reads spot count = some as) : ∃ bs, right.reads (move spot) count = some bs ∧ Each R as bs := by
  refine Each.mapM (fun k a ha => ?_) h
  have := alike (spot.1, spot.2 + k) a ha
  rw [moves.row spot k] at this
  exact this

/-- What the simulation needs to know about two kinds of machines: `R s` relates the bytes while the
first machine has the store `s`, and `Grows` orders the stores of the first machine. -/
structure Simulates (move : Spot → Spot) (left : Kind A σ) (right : Kind B τ) (R : σ → A → B → Prop) (Good : σ → Prop)
    (Grows : σ → σ → Prop) : Prop where
  moves : Moves move
  refl : ∀ s, Grows s s
  trans : ∀ {a b c}, Grows a b → Grows b c → Grows a c
  keeps : ∀ {s s' a b}, Grows s s' → R s a b → R s' a b
  known : ∀ {s a b v}, R s a b → left.known a = some v → right.known b = some v
  place : ∀ {s units units' address spot}, Alike move (R s) units units' → left.place address units = some spot →
    right.place address units' = some (move spot)
  work : ∀ {s s' : σ} {source : Source} {units : Units A} {units' : Units B} {memory : Spot} {bytes : List A}, Good s → Alike move (R s) units units' →
    left.work (source.named memory) units s = some (bytes, s') → ∀ t, ∃ bytes', right.work (source.named (move memory)) units' t = some (bytes', t) ∧
      Each (R s') bytes bytes' ∧ Good s' ∧ Grows s s'

/-- Whether an instruction that may touch a place of the first machine may touch the place of the second one. -/
def Program.Fits (program : Program) (move : Spot → Spot) : Prop := ∀ at_ spot, program.fits at_ spot = true → program.fits at_ (move spot) = true

theorem Program.Fits.id (program : Program) : program.Fits id := fun _ _ h => h

section
variable {left : Kind A σ} {right : Kind B τ} {R : σ → A → B → Prop} {Good : σ → Prop} {Grows : σ → σ → Prop}

theorem Each.imp {R R' : A → B → Prop} (h : ∀ {a b}, R a b → R' a b) {as : List A} {bs : List B} (e : Each R as bs) : Each R' as bs := by
  induction e with
  | nil => exact .nil
  | cons r _ ih => exact .cons (h r) ih

theorem Alike.imp {R R' : A → B → Prop} (h : ∀ {a b}, R a b → R' a b) {l : Units A} {r : Units B} (e : Alike move R l r) : Alike move R' l r := by
  intro spot a ha
  obtain ⟨b, hb, rel⟩ := e spot a ha
  exact ⟨b, hb, h rel⟩

variable (sim : Simulates move left right R Good Grows)
include sim

theorem look_alike {s : σ} {units : Units A} {units' : Units B} (alike : Alike move (R s) units units') {memory spot : Spot} {v : MByte}
    (h : left.look units (named memory spot) = some v) : right.look units' (named (move memory) spot) = some v := by
  simp only [Kind.look, Option.bind_eq_bind, Option.bind_eq_some_iff] at h
  obtain ⟨a, ha, hk⟩ := h
  obtain ⟨b, hb, r⟩ := alike _ a ha
  rw [sim.moves.named] at hb
  simp [Kind.look, hb, sim.known r hk]

theorem looks_alike {s : σ} {units : Units A} {units' : Units B} (alike : Alike move (R s) units units') {memory : Spot} {spots : List Spot} {bytes : List MByte}
    (h : spots.mapM (fun spot => left.look units (named memory spot)) = some bytes) :
    spots.mapM (fun spot => right.look units' (named (move memory) spot)) = some bytes := by
  obtain ⟨bytes', h', each⟩ := Each.mapM (R := Eq) (g := fun spot => right.look units' (named (move memory) spot))
    (fun spot v hv => ⟨v, look_alike sim alike hv, rfl⟩) h
  have : bytes = bytes' := by
    clear h h'
    induction each with
    | nil => rfl
    | cons r _ ih => rw [r, ih]
  rw [h', this]

theorem operand_alike {program : Program} (fits : program.Fits move) {at_ : Nat} {s : σ} {units : Units A} {units' : Units B}
    (alike : Alike move (R s) units units') {memory : Spot} (h : left.operand program at_ units = some memory) :
    right.operand program at_ units' = some (move memory) := by
  unfold Kind.operand at h ⊢
  split at h
  · rename_i e; cases h; rw [sim.moves.nowhere]
  · rename_i address e
    simp only [Option.bind_eq_bind, Option.bind_eq_some_iff] at h ⊢
    obtain ⟨spot, h1, h2⟩ := h
    split at h2
    · rename_i own
      cases h2
      exact ⟨move memory, sim.place alike h1, by simp [fits _ _ own]⟩
    · cases h2

theorem goes_alike {s : σ} {units : Units A} {units' : Units B} (alike : Alike move (R s) units units') {memory : Spot} {next : Next} {out : Option Nat}
    (h : left.goes units memory next = some out) : right.goes units' (move memory) next = some out := by
  cases next with
  | done => exact h
  | line => exact h
  | choose flag yes no =>
    simp only [Kind.goes, Option.bind_eq_bind, Option.bind_eq_some_iff] at h ⊢
    obtain ⟨byte, h1, h2⟩ := h
    exact ⟨byte, look_alike sim alike h1, h2⟩

theorem works_alike {units : Units A} {units' : Units B} {memory : Spot} (t : τ) : ∀ {effects : List Effect} {s s' : σ} {writes : List (Spot × List A)},
    Good s → Alike move (R s) units units' → left.works units memory effects s = some (writes, s') →
    ∃ writes', right.works units' (move memory) effects t = some (writes', t) ∧
      Each (fun (a : Spot × List A) (b : Spot × List B) => b.1 = move a.1 ∧ Each (R s') a.2 b.2) writes writes' ∧ Good s' ∧ Grows s s'
  | [], s, s', writes, good, _, h => by
    simp only [Kind.works, Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    exact ⟨[], rfl, .nil, good, sim.refl _⟩
  | (spot, source) :: effects, s, s', writes, good, alike, h => by
    simp only [Kind.works, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def, Option.some.injEq, Prod.exists, Prod.mk.injEq] at h
    obtain ⟨bytes, s1, h1, rest, s2, h2, rfl, rfl⟩ := h
    obtain ⟨bytes', h1', each1, good1, grows1⟩ := sim.work good alike h1 t
    obtain ⟨rest', h2', each2, good2, grows2⟩ := works_alike t good1 (alike.imp (sim.keeps grows1)) h2
    refine ⟨(named (move memory) spot, bytes') :: rest', by simp [Kind.works, h1', h2'],
      .cons ⟨(sim.moves.named memory spot).symm, each1.imp (sim.keeps grows2)⟩ each2, good2, sim.trans grows1 grows2⟩

omit sim in
theorem writeAll_alike (moves : Moves move) {R : A → B → Prop} {writes : List (Spot × List A)} {writes' : List (Spot × List B)}
    (each : Each (fun (a : Spot × List A) (b : Spot × List B) => b.1 = move a.1 ∧ Each R a.2 b.2) writes writes') :
    ∀ {units out : Units A} {units' : Units B}, Alike move R units units' → writeAll units writes = some out →
    ∃ out', writeAll units' writes' = some out' ∧ Alike move R out out' ∧ Shape units out ∧ Beside move units units' out' := by
  induction each with
  | nil => intro units out units' alike h; cases h; exact ⟨units', rfl, alike, .refl _, .refl _ _⟩
  | @cons a b as bs r _ ih =>
    intro units out units' alike h
    obtain ⟨spot, bytes⟩ := a
    obtain ⟨spot', bytes'⟩ := b
    obtain ⟨rfl, r⟩ := r
    simp only [writeAll, Option.bind_eq_bind, Option.bind_eq_some_iff] at h
    obtain ⟨middle, h1, h2⟩ := h
    obtain ⟨middle', h1', alike', shape1, beside1⟩ := alike.writes moves r h1
    obtain ⟨out', h2', alike'', shape2, beside2⟩ := ih alike' h2
    exact ⟨out', by simp [writeAll, h1', h2'], alike'', shape1.trans shape2, beside1.trans shape1 beside2⟩

theorem step_alike {program : Program} (fits : program.Fits move) {at_ : Nat} {units out : Units A} {units' : Units B} {s s' : σ} {next : Option Nat} (t : τ)
    (good : Good s) (alike : Alike move (R s) units units') (h : left.step program at_ units s = some (next, out, s')) :
    ∃ out', right.step program at_ units' t = some (next, out', t) ∧ Alike move (R s') out out' ∧ Good s' ∧ Grows s s' ∧
      Shape units out ∧ Beside move units units' out' := by
  simp only [Kind.step, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def, Option.some.injEq, Prod.mk.injEq] at h
  obtain ⟨memory, h0, spots, h1, addresses, h2, spots', h3, patterns, h4, action, h5, next', hn, ⟨writes, s1⟩, h6, units1, h7, rfl, rfl, rfl⟩ := h
  have h0' := operand_alike sim fits alike h0
  have h2' := looks_alike sim alike h2
  have h4' := looks_alike sim alike h4
  have hn' := goes_alike sim alike hn
  obtain ⟨writes', h6', each, good', grows⟩ := works_alike sim t good alike h6
  obtain ⟨out', h7', alike', shape, beside⟩ := writeAll_alike sim.moves each (alike.imp (sim.keeps grows)) h7
  exact ⟨out', by simp [Kind.step, h0', h1, h2', h3, h4', h5, hn', h6', h7'], alike', good', grows, shape, beside⟩

/-- A run of the first machine that ends is a run of the second machine that ends alike. -/
theorem run_alike {program : Program} (fits : program.Fits move) {stop : Option Nat} (t : τ) : ∀ {fuel at_ : Nat} {units out : Units A} {units' : Units B} {s s' : σ},
    Good s → Alike move (R s) units units' → left.run program stop fuel at_ units s = some (out, s') →
    ∃ out', right.run program stop fuel at_ units' t = some (out', t) ∧ Alike move (R s') out out' ∧ Good s' ∧ Grows s s' ∧
      Shape units out ∧ Beside move units units' out'
  | 0, _, _, _, _, _, _, _, _, h => by cases h
  | fuel + 1, at_, units, out, units', s, s', good, alike, h => by
    unfold Kind.run at h ⊢
    split at h
    · rename_i e
      cases h
      exact ⟨units', by rw [ite_eq_left e], alike, good, sim.refl _, .refl _, .refl _ _⟩
    · rename_i e
      simp only [ite_eq_right e]
      simp only [Option.bind_eq_bind, Option.bind_eq_some_iff, Prod.exists] at h
      obtain ⟨next, middle, s1, h1, h2⟩ := h
      obtain ⟨middle', h1', alike1, good1, grows1, shape1, beside1⟩ := step_alike sim fits t good alike h1
      cases next with
      | none =>
        simp only at h2
        split at h2
        · rename_i e'
          cases h2
          exact ⟨middle', by simp [h1', e'], alike1, good1, grows1, shape1, beside1⟩
        · cases h2
      | some at' =>
        simp only at h2
        obtain ⟨out', h2', alike2, good2, grows2, shape2, beside2⟩ := run_alike fits t good1 alike1 h2
        exact ⟨out', by simp [h1', h2'], alike2, good2, sim.trans grows1 grows2, shape1.trans shape2, beside1.trans shape1 beside2⟩

end

end Sortnet
