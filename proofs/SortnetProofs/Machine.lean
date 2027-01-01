/-!
A machine that runs a listing.

The machine has units: every register is a unit, the stack is a unit, and so is every array of the
caller. A unit is a row of bytes. An instruction becomes a list of effects, and each effect writes
one lane from what the units held before the instruction.
-/

namespace Sortnet

/-- A byte of a unit: a number, or one byte of an address. An address names a unit and a place in
the unit, so two units never overlap. -/
inductive MByte where
  | num (value : UInt8)
  | addr (unit : Nat) (place : Int) (part : Nat)
  deriving DecidableEq, Repr, Inhabited

/-- The place of a byte: the unit, and the index in the unit. -/
abbrev Spot := Nat × Nat

/-- The number of the bytes `bytes`, the lowest byte first. -/
def ofBytes : List UInt8 → Nat
  | [] => 0
  | b :: bytes => b.toNat + 256 * ofBytes bytes

/-- The byte `i` of a number. -/
def byteOf (value i : Nat) : UInt8 := UInt8.ofNat (value / 256 ^ i % 256)

/-- `byteOf` with a shift in place of a division. The compiler uses the fast form. -/
def byteOfFast (value i : Nat) : UInt8 := UInt8.ofNat (value >>> (8 * i))

@[csimp] theorem byteOf_fast : @byteOf = @byteOfFast := by
  funext value i
  have e : 256 ^ i = 2 ^ (8 * i) := by rw [Nat.pow_mul]
  apply UInt8.toNat_inj.mp
  simp [byteOf, byteOfFast, Nat.shiftRight_eq_div_pow, e]

/-- The lowest `width` bytes of a number. -/
def toBytes (width value : Nat) : List UInt8 := (List.range width).map (byteOf value)

/-! ### Words -/

/-- The number of a byte that is no part of an address. -/
def MByte.number : MByte → Option UInt8
  | .num v => some v
  | .addr .. => none

/-- The number of a lane, where every byte is a number. -/
def laneOf (bytes : List MByte) : Option Nat := do return ofBytes (← bytes.mapM MByte.number)

/-- What eight bytes hold: a number, or an address. -/
inductive Word where
  | num (value : Nat)
  | addr (unit : Nat) (place : Int)
  deriving DecidableEq, Repr

def wordOf (bytes : List MByte) : Option Word :=
  match bytes with
  | .addr unit place 0 :: _ => if bytes = (List.range 8).map (.addr unit place) then some (.addr unit place) else none
  | bytes => return .num (← laneOf bytes)

/-- The eight bytes of a word. -/
def Word.bytes : Word → List MByte
  | .num value => (toBytes 8 value).map .num
  | .addr unit place => (List.range 8).map (.addr unit place)

/-- A number of 64 bits as a signed number. -/
def signed64 (value : Nat) : Int := if value < 2 ^ 63 then value else (value : Int) - 2 ^ 64

/-- An operation on two words of 64 bits. -/
inductive WordOp where
  | add
  | sub
  | and
  | times
  /-- A move of the bits to the left. -/
  | left
  deriving DecidableEq, Repr

/-- Arithmetic on words. An address plus or minus a number is an address of the unit. -/
def arithmetic (op : WordOp) (a b : Word) : Option Word :=
  match op, a, b with
  | .add, .num a, .num b => some (.num ((a + b) % 2 ^ 64))
  | .add, .addr unit place, .num b | .add, .num b, .addr unit place => some (.addr unit (place + signed64 b))
  | .sub, .num a, .num b => some (.num ((a + 2 ^ 64 - b) % 2 ^ 64))
  | .sub, .addr unit place, .num b => some (.addr unit (place - signed64 b))
  | .and, .num a, .num b => some (.num (a &&& b))
  | .times, .num a, .num b => some (.num (a * b % 2 ^ 64))
  | .left, .num a, .num b => if b < 64 then some (.num (a * 2 ^ b % 2 ^ 64)) else none
  | _, _, _ => none

/-- The answer of a compare of two numbers of 64 bits: three bytes that hold one or zero. The first byte says
whether `a` is less as a signed number, the second byte whether both are equal, and the third byte whether `a`
is less as a number without a sign. -/
def comparison (a b : Nat) : List MByte :=
  let flag (yes : Bool) : MByte := .num (if yes then 1 else 0)
  [flag (signed64 a < signed64 b), flag (a = b), flag (a < b)]

/-! ### The place of the memory operand -/

/-- The first unit of an array of the caller. Every register, the constants and the stack have a lower number. -/
def arrayUnit : Nat := 60

/-- A name for the place of the memory operand of an instruction. An instruction touches the memory of one
operand at most. -/
def memoryUnit : Nat := 1002

/-- A place that no machine holds: the memory operand of an instruction without one. -/
def nowhere : Spot := (1000, 0)

/-- The spot behind a name: a register stands for the register, and every other name for a byte of the memory
operand, which starts at `memory`. So an instruction reaches an array by the address of the operand alone. -/
def named (memory spot : Spot) : Spot := if spot.1 < arrayUnit then spot else (memory.1, memory.2 + spot.2)

/-- The address of a memory operand: a register, a second register times a scale, and a distance, or a place
in the constants and a distance. A register has the number of the unit. -/
structure Address where
  base : Option Nat := none
  index : Option (Nat × Nat) := none
  constant : Option Spot := none
  distance : Int := 0
  deriving Repr

/-- The place of an address, from the words in the two registers. -/
def Address.spot (address : Address) (base index : Option Word) : Option Spot := do
  let (unit, start) : Nat × Int ← match address.constant, address.base, address.index with
    | some (unit, place), none, none => some (unit, (place : Int))
    | none, some _, none => match base with
      | some (.addr unit place) => some (unit, place)
      | _ => none
    -- One of the two registers holds the address, and the other one a count of bytes or of values.
    | none, some _, some (_, scale) => match base, index with
      | some (.addr unit place), some (.num value) => some (unit, place + signed64 value * scale)
      | some (.num value), some (.addr unit place) => if scale = 1 then some (unit, place + signed64 value) else none
      | _, _ => none
    | _, _, _ => none
  let place := start + address.distance
  if place < 0 then none else some (unit, place.toNat)

/-! ### What a lane computes -/

/-- The order of the lanes of a type. -/
inductive Ranking where
  | signed
  | unsigned
  deriving DecidableEq, Repr, Hashable

/-- The rank of a lane of `width` bytes. -/
def Ranking.rank (r : Ranking) (width value : Nat) : Int :=
  match r with
  | .unsigned => value
  | .signed => if 2 * value < 256 ^ width then value else (value : Int) - ((256 ^ width : Nat) : Int)

/-- The value of the lower rank. -/
def lower (r : Ranking) (width a b : Nat) : Nat := if r.rank width b < r.rank width a then b else a

/-- The value of the higher rank. -/
def higher (r : Ranking) (width a b : Nat) : Nat := if r.rank width b < r.rank width a then a else b

/-- An operation on two lanes. -/
inductive Op where
  /-- The value of the lower rank. -/
  | lower (r : Ranking)
  /-- The value of the higher rank. -/
  | higher (r : Ranking)
  /-- Ones in every bit where the first value ranks above the second value, and zeros elsewhere. -/
  | above (r : Ranking)
  deriving DecidableEq, Repr, Hashable

/-- The answer of an operation on two lanes of `width` bytes. -/
def Op.eval (op : Op) (width a b : Nat) : Nat :=
  match op with
  | .lower r => Sortnet.lower r width a b
  | .higher r => Sortnet.higher r width a b
  | .above r => if r.rank width b < r.rank width a then 256 ^ width - 1 else 0

/-- An operation on the bits of two bytes. -/
inductive Bitwise where
  | and
  | or
  | xor
  /-- The bits of the second byte where the first byte has zeros. -/
  | andNot
  deriving DecidableEq, Repr

def Bitwise.eval : Bitwise → UInt8 → UInt8 → UInt8
  | .and, a, b => a &&& b
  | .or, a, b => a ||| b
  | .xor, a, b => a ^^^ b
  | .andNot, a, b => ~~~a &&& b

/-- The second source of an operation on words: a register, or a number in the text of the instruction. -/
inductive Input where
  | at_ (spot : Spot)
  | number (value : Nat)
  deriving DecidableEq, Repr

/-- What an effect writes. -/
inductive Source where
  /-- `count` bytes in a row. -/
  | copy (from_ : Spot) (count : Nat)
  /-- Bytes that the instruction fixes. -/
  | fill (bytes : List MByte)
  /-- An operation on two lanes of `width` bytes. -/
  | two (op : Op) (width : Nat) (a b : Spot)
  /-- `width` bytes: the bytes at `yes` where the highest bit of the byte at `mask` is one, and the
  bytes at `no` elsewhere. -/
  | pick (width : Nat) (mask yes no : Spot)
  /-- One byte: an operation on the bits of two bytes. -/
  | bits (op : Bitwise) (a b : Spot)
  /-- Eight bytes: arithmetic on two words. -/
  | word (op : WordOp) (a : Spot) (b : Input)
  /-- Three bytes: the `comparison` of two numbers of 64 bits. -/
  | compare (a : Spot) (b : Input)
  /-- Bytes worked out from rows of bytes that do not depend on the keys. -/
  | compute (function : List (List MByte) → Option (List MByte)) (inputs : List (Spot × Nat))

/-- One effect: where the lane starts, and what the lane becomes. -/
abbrev Effect := Spot × Source

/-- The input with the place of the memory operand. -/
def Input.named (memory : Spot) : Input → Input
  | .at_ spot => .at_ (Sortnet.named memory spot)
  | .number value => .number value

/-- The source with the place of the memory operand. -/
def Source.named (memory : Spot) : Source → Source
  | .copy from_ count => .copy (Sortnet.named memory from_) count
  | .fill bytes => .fill bytes
  | .two op width a b => .two op width (Sortnet.named memory a) (Sortnet.named memory b)
  | .pick width mask yes no => .pick width (Sortnet.named memory mask) (Sortnet.named memory yes) (Sortnet.named memory no)
  | .bits op a b => .bits op (Sortnet.named memory a) (Sortnet.named memory b)
  | .word op a b => .word op (Sortnet.named memory a) (b.named memory)
  | .compare a b => .compare (Sortnet.named memory a) (b.named memory)
  | .compute function inputs => .compute function (inputs.map fun (spot, count) => (Sortnet.named memory spot, count))

/-- Where a run goes after an instruction. -/
inductive Next where
  /-- The function returns. -/
  | done
  | line (number : Nat)
  /-- The line `yes` where the byte at `flag` is one, and the line `no` where the byte is zero. -/
  | choose (flag : Spot) (yes no : Nat)
  deriving DecidableEq, Repr

/-- What an instruction does: the effects, and the next instruction. -/
structure Action where
  effects : List Effect
  next : Next

/-! ### The units -/

/-- The units of a machine whose bytes have the type `B`. -/
abbrev Units (B : Type) := Array (Array B)

/-- The byte at a spot. -/
def Units.read (units : Units B) (spot : Spot) : Option B := do (← units[spot.1]?)[spot.2]?

/-- `count` bytes in a row. -/
def Units.reads (units : Units B) (spot : Spot) (count : Nat) : Option (List B) :=
  (List.range count).mapM fun k => units.read (spot.1, spot.2 + k)

/-- The units with another byte at a spot, or nothing where no unit has the spot. -/
def Units.write (units : Units B) (spot : Spot) (byte : B) : Option (Units B) :=
  if h : spot.1 < units.size then
    if spot.2 < units[spot.1].size then
      some (units.modify spot.1 (·.setIfInBounds spot.2 byte))
    else none
  else none

/-- The units with other bytes from a spot on. -/
def Units.writes (units : Units B) (spot : Spot) : List B → Option (Units B)
  | [] => some units
  | b :: bytes => do (← units.write spot b).writes (spot.1, spot.2 + 1) bytes

/-! ### A run -/

/-- How a machine with bytes of the type `B` and a store of the type `σ` works out a source. -/
structure Kind (B σ : Type) where
  /-- The byte, where the machine knows the byte. -/
  known : B → Option MByte
  /-- The place of an address. -/
  place : Address → Units B → Option Spot
  /-- The bytes that a source gives. -/
  work : Source → Units B → σ → Option (List B × σ)

/-- A program: what each instruction is. The functions are the table that says what the instructions of a
processor mean. Every spot in an answer is a register or a name of the memory operand (`named`). -/
structure Program where
  /-- The address of the memory operand. -/
  memory : Nat → Option Address
  /-- Whether the instruction may touch the place of the memory operand. -/
  fits : Nat → Spot → Bool
  /-- The bytes that the instruction reads as an address without a memory operand. -/
  addresses : Nat → Option (List Spot)
  /-- The bytes that the instruction reads as a fixed pattern of lanes. -/
  patterns : Nat → Option (List Spot)
  /-- What the instruction does, from the bytes of the addresses and of the patterns. -/
  action : Nat → List MByte → List MByte → Option Action

variable {B σ : Type}

/-- The known byte at a spot. -/
def Kind.look (kind : Kind B σ) (units : Units B) (spot : Spot) : Option MByte := do
  kind.known (← units.read spot)

/-- The place of the memory operand of an instruction. -/
def Kind.operand (kind : Kind B σ) (program : Program) (at_ : Nat) (units : Units B) : Option Spot :=
  match program.memory at_ with
  | none => some nowhere
  | some address => do
    let spot ← kind.place address units
    if program.fits at_ spot then some spot else none

/-- What every effect of one instruction writes, from the units before the instruction. -/
def Kind.works (kind : Kind B σ) (units : Units B) (memory : Spot) : List Effect → σ → Option (List (Spot × List B) × σ)
  | [], s => some ([], s)
  | (spot, source) :: effects, s => do
    let (bytes, s) ← kind.work (source.named memory) units s
    let (rest, s) ← kind.works units memory effects s
    return ((named memory spot, bytes) :: rest, s)

/-- The units after the writes of one instruction. -/
def writeAll (units : Units B) : List (Spot × List B) → Option (Units B)
  | [] => some units
  | (spot, bytes) :: rest => do writeAll (← units.writes spot bytes) rest

/-- The number of the next line, or nothing for a return. -/
def Kind.goes (kind : Kind B σ) (units : Units B) (memory : Spot) : Next → Option (Option Nat)
  | .done => some none
  | .line number => some (some number)
  | .choose flag yes no => do
    let byte ← kind.look units (named memory flag)
    if byte = .num 1 then some (some yes) else if byte = .num 0 then some (some no) else none

/-- One instruction. -/
def Kind.step (kind : Kind B σ) (program : Program) (at_ : Nat) (units : Units B) (s : σ) :
    Option (Option Nat × Units B × σ) := do
  let memory ← kind.operand program at_ units
  let addresses ← (← program.addresses at_).mapM fun spot => kind.look units (named memory spot)
  let patterns ← (← program.patterns at_).mapM fun spot => kind.look units (named memory spot)
  let action ← program.action at_ addresses patterns
  let next ← kind.goes units memory action.next
  let (writes, s) ← kind.works units memory action.effects s
  return (next, ← writeAll units writes, s)

/-- At most `fuel` instructions from the line `at_`, up to the return. With `stop = some line`, the run ends in
front of the line, and a return before the line is a failure. -/
def Kind.run (kind : Kind B σ) (program : Program) (stop : Option Nat) : Nat → Nat → Units B → σ → Option (Units B × σ)
  | 0, _, _, _ => none
  | fuel + 1, at_, units, s =>
    if stop = some at_ then some (units, s) else do
      let (next, units, s) ← kind.step program at_ units s
      match next with
      | none => if stop = none then some (units, s) else none
      | some at_ => kind.run program stop fuel at_ units s

/-! ### The real machine -/

/-- The word in a register. -/
def Units.word (units : Units MByte) (spot : Spot) : Option Word := do wordOf (← units.reads spot 8)

def Units.input (units : Units MByte) : Input → Option Word
  | .at_ spot => units.word spot
  | .number value => some (.num value)

/-- The bytes that a source gives on the real machine. -/
def realWork (source : Source) (units : Units MByte) : Option (List MByte) :=
  match source with
  | .copy from_ count => units.reads from_ count
  | .fill bytes => some bytes
  | .two op width a b => do
    let a ← laneOf (← units.reads a width)
    let b ← laneOf (← units.reads b width)
    return (toBytes width (op.eval width a b)).map .num
  | .pick width mask yes no => do
    let mask ← (← units.read mask).number
    let yes ← units.reads yes width
    let no ← units.reads no width
    return if 128 ≤ mask.toNat then yes else no
  | .bits op a b => do return [.num (op.eval (← (← units.read a).number) (← (← units.read b).number))]
  | .word op a b => do return (← arithmetic op (← units.word a) (← units.input b)).bytes
  | .compare a b => do
    match ← units.word a, ← units.input b with
    | .num a, .num b => some (comparison a b)
    | _, _ => none
  | .compute function inputs => do
    function (← inputs.mapM fun (spot, count) => units.reads spot count)

/-- The real machine: every byte is known. -/
def real : Kind MByte Unit where
  known := some
  place address units := address.spot (address.base.bind fun unit => units.word (unit, 0)) (address.index.bind fun own => units.word (own.1, 0))
  work source units _ := do return (← realWork source units, ())

end Sortnet
