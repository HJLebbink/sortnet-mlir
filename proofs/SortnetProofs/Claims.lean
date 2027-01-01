import SortnetProofs.Loop
import SortnetProofs.X86

/-!
The claims about the listings: what each function finds before a call, and what the function promises.
The page belongs to the statements of the theorems, so read the page as you read the meaning of the
instructions.
-/

namespace Sortnet.X86

/-- The bytes of the stack above the stack pointer at the call that the function must keep: the return address
comes first. The stack holds `stackBelow` bytes below. -/
def stackAbove : Nat := 64

/-- The registers of the first six arguments, in order: `rdi`, `rsi`, `rdx`, `rcx`, `r8` and `r9`. -/
def argumentRegisters : List Nat := [7, 6, 2, 1, 8, 9]

/-- What a function does with an array. -/
inductive Role where
  /-- The array holds keys, and takes the answer. -/
  | inPlace
  /-- The array holds keys, and the function must not change the array. -/
  | source
  /-- The array holds keys in the order of the answer, and the function must not change the array. -/
  | part
  /-- The array takes the answer. Nothing is known about the bytes before the call. -/
  | answer
  deriving DecidableEq, Repr

def Role.holdsKeys : Role → Bool
  | .inPlace | .source | .part => true
  | .answer => false

def Role.takesAnswer : Role → Bool
  | .inPlace | .answer => true
  | .source | .part => false

/-- An array of a call. -/
structure ArrayOf where
  /-- The count of the keys. -/
  count : Nat
  role : Role
  /-- Whether the array starts at a multiple of 64. Without the promise, the array can start at any address. -/
  aligned : Bool
  /-- Whether the function may read the bytes behind the array: from the last key to the end of the last block
  of 64 bytes, where the blocks count from the first key. Without the promise, the function may touch the keys alone. -/
  room : Bool := aligned

/-- An argument of a call. -/
inductive Argument where
  /-- The address of an array. -/
  | array (array : ArrayOf)
  /-- A number of 64 bits. -/
  | number (value : Nat)
  /-- A number of a call for many arrays: the count of the arrays, or a stride as a count of values. -/
  | amount (amount : Amount)

/-- The arrays of a call, in the order of the arguments. The first array holds the first keys. -/
abbrev Arrays := List ArrayOf

def arraysOf (arguments : List Argument) : Arrays := arguments.filterMap fun | .array array => some array | _ => none

/-- What is known about the first address of each unit: a rest, and the divisor that gives the rest. A caller
keeps the stack pointer 8 bytes above a multiple of 16 at the first instruction of a function, and
`stackBelow` is a multiple of 16. -/
def Arrays.residue (arrays : Arrays) (unit : Nat) : Option (Nat × Nat) :=
  if unit = stackUnit then some (8, 16) else if unit = constantUnit then some (0, 64)
  else if arrayUnit ≤ unit ∧ arrays[unit - arrayUnit]?.any (·.aligned) then some (0, 64) else none

/-- The count of the values behind an array that the function may read. -/
def ArrayOf.behind (array : ArrayOf) (width : Nat) : Nat := if array.room then ((64 - array.count * width % 64) % 64) / width else 0

/-- The place of the key `k` of the answer: the array, and the first byte of the key in the array. The
first array of the list is the unit `unit`. -/
def placeOfKey (width : Nat) : Arrays → Nat → Nat → Spot
  | [], unit, k => (unit, k * width)
  | array :: arrays, unit, k =>
    if !array.role.takesAnswer then placeOfKey width arrays (unit + 1) k
    else if k < array.count then (unit, k * width) else placeOfKey width arrays (unit + 1) (k - array.count)

/-- The keys in arrays before the call. -/
def Arrays.keys (arrays : Arrays) : Nat := (arrays.map fun array => if array.role.holdsKeys then array.count else 0).sum

/-- The count of the names for the bytes of the arrays. -/
def Arrays.names (arrays : Arrays) (width : Nat) : Nat := arrays.keys + (arrays.map (·.behind width)).sum

/-- The claim about a call of a listing: the argument registers hold the arguments. With `top = none`, the
answer holds the keys of all arrays in order. With `some k`, the answer holds the `k` last keys of the
order, in any order. The keys have the names below the count of all keys. The next names stand for the
bytes behind the arrays that the function may read. The last names stand for the numbers in the registers
that the function must keep, for the return address, and for the stack of the caller. The function must
give back everything that has a name and is no key, and every array that only holds keys. -/
def claimOfCall (listing : Listing) (arguments : List Argument) (width : Nat) (ranking : Ranking) (descending : Bool) (top : Option Nat) : Claim :=
  let arrays := arraysOf arguments
  let term (t width : Nat) := (List.range width).map (SByte.part t)
  let word (w : Word) := w.bytes.map SByte.known
  let count := arrays.keys
  -- For each array: the names of the keys, and the names of the bytes behind the keys.
  let room (array : ArrayOf) := array.behind width
  let keys (a : Nat) (array : ArrayOf) := (List.range array.count).map (Arrays.keys (arrays.take a) + ·)
  let behind (a : Nat) (array : ArrayOf) := (List.range (room array)).map (count + ((arrays.take a).map room).sum + ·)
  let bytes := arrays.zipIdx.map fun (array, a) =>
    (if array.role.holdsKeys then (keys a array).flatMap (term · width) else List.replicate (array.count * width) SByte.unknown)
      ++ (behind a array).flatMap (term · width)
  let all := arrays.names width
  let named := [3, 5, 12, 13, 14, 15]
  let general (r : Nat) : List SByte :=
    if r = stackPointer then word (.addr stackUnit stackBelow)
    else match argumentRegisters.idxOf? r, named.idxOf? r with
      | some a, _ => match arguments[a]? with
        | some (.array _) => word (.addr (arrayUnit + (arraysOf (arguments.take a)).length) 0)
        | some (.number value) => word (.num value)
        | some (.amount amount) => (List.range 8).map (.loop amount 1 ·)
        | none => List.replicate 8 .unknown
      | _, some k => term (all + k) 8
      | _, _ => List.replicate 8 .unknown
  let above := stackAbove / 8
  let stack := List.replicate stackBelow SByte.unknown ++ (List.range above).flatMap fun k => term (all + named.length + k) 8
  { count, width, ranking, descending, top
    parts := arrays.zipIdx.filterMap fun (array, a) => if array.role = .part then some (keys a array) else none
    keyAt := placeOfKey width arrays arrayUnit
    units := (List.replicate 32 (Array.replicate 64 SByte.unknown) ++ (List.range 16).map (fun r => (general r).toArray)
      ++ List.replicate 8 (Array.replicate 8 SByte.unknown)
      ++ [listing.constants.map fun byte => SByte.known (.num byte), stack.toArray, Array.replicate 3 .unknown, Array.replicate frameSize .unknown]
      ++ bytes.map List.toArray).toArray
    table := {
      nodes := ((List.range all).map fun k => Node.input k width).toArray
        ++ ((List.range (named.length + above)).map fun k => Node.input (all + k) 8).toArray
      index := ∅ }
    kept := keptRegisters.flatMap (fun r => (List.range 8).map fun i => (generalUnit r, i))
      ++ ((List.range stackAbove).map fun i => (stackUnit, stackBelow + i))
      ++ arrays.zipIdx.flatMap fun (array, a) =>
        let first := if array.role.takesAnswer then array.count * width else 0
        (List.range ((array.count + room array) * width - first)).map fun i => (arrayUnit + a, first + i) }

/-- The claim about a function that works on many arrays in one call. The claim of each turn is the claim about a
call for one array, where the registers hold what the function finds before the first turn. A turn may change
the answer alone, so the next answer starts behind the last one: the stride of a row of answers is at least the
count of the values of an answer. -/
def claimOfLoop (listing : Listing) (arguments : List Argument) (width : Nat) (ranking : Ranking) (descending : Bool) (top : Option Nat) : LoopClaim :=
  let arrays := arraysOf arguments
  { one := claimOfCall listing arguments width ranking descending top
    visits := (List.range arrays.length).map fun a => (a, width)
    own := arrays.names width
    changed := fun a => match arrays[a]? with | some array => if array.role.takesAnswer then array.count else 0 | none => 0 }

theorem program_touches {listing : Listing} {residue : Nat → Option (Nat × Nat)} {start : Nat} {own : Program} (h : program listing residue start = some own) :
    ∃ code residue' allowed, own.fits = mayTouch code residue' allowed ∧ (∀ unit, 60 ≤ unit → residue' unit = residue unit) ∧
      ∀ at_ unit, 60 ≤ unit → ∀ place count, allowed at_ unit place count = true := by
  unfold program at h
  simp only [Option.bind_eq_bind, Option.bind_eq_some_iff] at h
  obtain ⟨code, _, h⟩ := h
  split at h
  · cases h
  split at h
  · split at h
    · cases h
    cases h
    refine ⟨code, ?r, ?a, ?e, fun unit less => ?_, fun at_ unit less place count => ?_⟩
    case e => dsimp only; rfl
    · simp [frameUnit, show unit ≠ 59 by omega]
    · simp [frameUnit, stackUnit, show unit ≠ 59 by omega, show unit ≠ 57 by omega]
  · cases h
    refine ⟨code, ?r, ?a, ?e, fun unit less => ?_, fun at_ unit less place count => ?_⟩
    case e => dsimp only
    · simp [frameUnit, show unit ≠ 59 by omega]
    · simp [frameUnit, stackUnit, show unit ≠ 59 by omega, show unit ≠ 57 by omega]

/-- An instruction may touch an array of a later turn where the instruction may touch the array of the turn. The
reason: no array has a promise about the address. -/
theorem program_fits {listing : Listing} {residue : Nat → Option (Nat × Nat)} {start : Nat} {own : Program} (h : program listing residue start = some own)
    {visits : Visits} (free : ∀ unit, (visits.row unit).isSome = true → residue unit = none) (turn : Turn) : own.Fits (moved visits turn) := by
  intro at_ spot fits
  cases row : visits.row spot.1 with
  | none => simpa [moved, row] using fits
  | some own_ =>
    have less : arrayUnit ≤ spot.1 := by
      unfold Visits.row at row; split at row
      · rename_i e; exact e.1
      · cases row
    have place : moved visits turn spot = (spot.1, (moved visits turn spot).2) := by rw [← moved_unit visits turn spot]
    have still := free spot.1 (by rw [row]; rfl)
    generalize (moved visits turn spot).2 = at' at place
    rw [place]
    unfold arrayUnit at less
    -- The program reads the place of the operand in `mayTouch` alone.
    obtain ⟨code, residue', allowed, e, r, free'⟩ := program_touches h
    rw [e] at fits ⊢
    unfold mayTouch at fits ⊢
    split at fits
    · cases fits
    · simp only [r spot.1 (by omega), still, free' _ spot.1 (by omega)] at fits ⊢
      exact fits

/-- What a check of a function for many arrays proves: for every count of arrays, every stride and all keys, the
function ends, each array gets the right answer, and no other byte of the caller changes. -/
theorem loop_sound {listing : Listing} {arguments : List Argument} {width : Nat} {ranking : Ranking} {descending : Bool} {top : Option Nat}
    {own : Program} {fuel : Nat} {search : Search} {plan : LoopPlan} (free : (arraysOf arguments).all (!·.aligned) = true)
    (read : program listing (arraysOf arguments).residue = some own)
    (h : (claimOfLoop listing arguments width ranking descending top).check own fuel search plan = true)
    {turn : Turn} {inputs : Nat → Nat → Nat} {before : Units MByte}
    (arrives : (claimOfLoop listing arguments width ranking descending top).Arrives turn inputs before) :
    ∃ steps after, real.run own none steps 0 before () = some (after, ()) ∧
      (claimOfLoop listing arguments width ranking descending top).Done turn inputs before after := by
  refine LoopClaim.check_sound h (program_fits read fun unit visited => ?_) arrives
  have less : arrayUnit ≤ unit := by
    unfold Visits.row at visited; split at visited
    · rename_i e; exact e.1
    · cases visited
  unfold arrayUnit at less
  unfold Arrays.residue
  rw [ite_eq_right (by unfold stackUnit; omega), ite_eq_right (by unfold constantUnit; omega), ite_eq_right]
  rintro ⟨_, aligned⟩
  cases ha : (arraysOf arguments)[unit - 60]? with
  | none => simp [arrayUnit, ha] at aligned
  | some array =>
    have := List.all_eq_true.mp free array (List.mem_of_getElem? ha)
    simp only [arrayUnit, ha, Option.any_some] at aligned
    rw [aligned] at this; cases this

end Sortnet.X86
#print axioms Sortnet.X86.loop_sound
