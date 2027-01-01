import SortnetProofs.Machine
import SortnetProofs.Text

/-!
What the x86-64 instructions of the listings mean.

No theorem checks the page. A wrong entry here makes the theorem about a listing speak of another
processor, so read the page beside the manual of the processor. An instruction or a form
that the page does not name has no meaning, and a listing with such an instruction never passes.
-/

namespace Sortnet.X86

/-! ### The units -/

/-- The unit of the vector register with the number. A vector register has 64 bytes. -/
def vectorUnit (register : Nat) : Nat := register
/-- The unit of the general register with the number, in the order of the encoding. -/
def generalUnit (register : Nat) : Nat := 32 + register
/-- The unit of the mask register with the number: 64 bits. Bit `k` says whether an instruction changes the lane `k`. -/
def maskUnit (register : Nat) : Nat := 48 + register
/-- The constants of the listing. -/
def constantUnit : Nat := 56
/-- The stack of the function and of the caller. -/
def stackUnit : Nat := 57
/-- The answer of the last `cmp`: three bytes that hold one or zero. The first byte says whether the first
operand is less as a signed number, the second byte whether both operands are equal, and the third byte
whether the first operand is less as a number without a sign. -/
def flagUnit : Nat := 58
/-- The frame of a function that moves the stack pointer to a multiple of 32 or 64. Such a function saves
registers, reserves room with `sub rsp`, and then runs `and rsp, -64`. A caller keeps the stack pointer 8 above
a multiple of 16, so nobody knows how far the instruction moves the pointer. But the reserved bytes from the
new pointer on lie below the saved registers in every case. The bytes are a unit of their own, and the place 0
of the unit is a multiple of 32 or 64. -/
def frameUnit : Nat := 59
def frameSize : Nat := 16384
/-- The place of the stack pointer at the first instruction of a function. -/
def stackBelow : Nat := 8192
/-- The code. No machine holds the unit, so no listing can read the code: the unit names return addresses. The arrays
of the caller stand between the frame and the code, from `arrayUnit` on. -/
def codeUnit : Nat := 1000
/-- A name for a value in memory that the instruction repeats in every lane. No machine holds the unit:
`repeated` puts the memory operand in the place of the name. -/
def repeatedUnit : Nat := 1001
/-- The number of the stack pointer. -/
def stackPointer : Nat := 4

/-! ### Operands -/

inductive Operand where
  | vector (register bytes : Nat)
  | general (register bytes : Nat)
  | mask (register : Nat)
  | memory (bytes : Nat) (base : Option Nat) (index : Option (Nat × Nat)) (distance : Int) (label : Option String)
  | number (value : Int)
  | label (name : String)
  deriving Repr, Inhabited

private def generalNames : List (List String) :=
  [["rax", "eax", "ax", "al"], ["rcx", "ecx", "cx", "cl"], ["rdx", "edx", "dx", "dl"], ["rbx", "ebx", "bx", "bl"],
   ["rsp", "esp", "sp", "spl"], ["rbp", "ebp", "bp", "bpl"], ["rsi", "esi", "si", "sil"], ["rdi", "edi", "di", "dil"],
   ["r8", "r8d", "r8w", "r8b"], ["r9", "r9d", "r9w", "r9b"], ["r10", "r10d", "r10w", "r10b"], ["r11", "r11d", "r11w", "r11b"],
   ["r12", "r12d", "r12w", "r12b"], ["r13", "r13d", "r13w", "r13b"], ["r14", "r14d", "r14w", "r14b"], ["r15", "r15d", "r15w", "r15b"]]

/-- The number and the bytes of a general register. -/
def general (name : String) : Option (Nat × Nat) := do
  let register ← generalNames.findIdx? (·.contains name)
  let at_ ← (← generalNames[register]?).idxOf? name
  return (register, 8 / 2 ^ at_)

/-- The number and the bytes of a vector register. -/
def vector (name : String) : Option (Nat × Nat) := do
  let bytes ← [("xmm", 16), ("ymm", 32), ("zmm", 64)].findSome? fun (start, bytes) => if name.startsWith start then some bytes else none
  let register ← (name.drop 3).toString.toNat?
  if register < 32 then return (register, bytes) else none

/-- The number of a mask register. -/
def maskRegister (name : String) : Option Nat := ["k0", "k1", "k2", "k3", "k4", "k5", "k6", "k7"].idxOf? name

/-- The address between the brackets: `rip + .Lname`, or a base, an index times a scale, and distances. -/
private def address (bytes : Nat) (text : String) : Option Operand := do
  let mut base := none
  let mut index := none
  let mut distance : Int := 0
  let mut label := none
  let mut negative := false
  for part in text.splitOn " " do
    if part == "" || part == "+" then negative := negative && part == ""
    else if part == "-" then negative := true
    else if part == "rip" then pure ()
    else if part.startsWith "." then
      match part.splitOn "+" with
      | [name] => label := some name
      | [name, more] => label := some name; distance := distance + (← integer more)
      | _ => none
    else if let some value := integer part then distance := distance + (if negative then -value else value)
    else match part.splitOn "*" with
      | [name] =>
        let (register, 8) ← general name | none
        if base.isNone then base := some register
        else if index.isNone then index := some (register, 1) else none
      | [scale, name] =>
        let (scale, name) := if scale.toNat?.isSome then (scale, name) else (name, scale)
        let (register, 8) ← general name | none
        if index.isSome then none
        index := some (register, ← scale.toNat?)
      | _ => none
  return .memory bytes base index distance label

/-- Reads one operand. -/
def operand (text : String) : Option Operand := do
  if let some (register, bytes) := general text then return .general register bytes
  if let some (register, bytes) := vector text then return .vector register bytes
  if let some register := maskRegister text then return .mask register
  if let some value := integer text then return .number value
  match text.splitOn "[" with
  | [size, rest] =>
    let bytes ← match size.trimAscii.toString with
      | "" => some 0 | "byte ptr" => some 1 | "word ptr" => some 2 | "dword ptr" => some 4 | "qword ptr" => some 8
      | "xmmword ptr" => some 16 | "ymmword ptr" => some 32 | "zmmword ptr" => some 64 | _ => none
    if !rest.endsWith "]" then none
    address bytes (rest.dropEnd 1).toString
  | [_] => return .label text
  | _ => none

/-! ### Addresses -/

/-- The spots of the registers that an operand reads for the address. -/
def Operand.addressSpots : Operand → List Spot
  | .memory _ base index _ _ => (base.toList ++ (index.map Prod.fst).toList).flatMap fun register =>
      (List.range 8).map fun i => (generalUnit register, i)
  | _ => []

/-- An operand with the address worked out: a place with a count of bytes, or a number. -/
inductive Place where
  | at_ (spot : Spot) (bytes : Nat) (memory : Bool)
  | number (value : Int)
  | label (name : String)

/-- The address of a memory operand. A label that the listing does not hold gives an address without a place. -/
def Operand.address (labels : List (String × Nat × Nat)) : Operand → Option Address
  | .memory _ base index distance symbol => some {
      base := base.map generalUnit
      index := index.map fun (register, scale) => (generalUnit register, scale)
      constant := (symbol.bind fun name => labels.lookup name).map fun own => (constantUnit, own.1)
      distance }
  | _ => none

/-- The place of an operand. The memory operand has the name `memoryUnit`. -/
def Operand.place : Operand → Place
  | .vector register count => .at_ (vectorUnit register, 0) count false
  | .general register count => .at_ (generalUnit register, 0) count false
  | .mask register => .at_ (maskUnit register, 0) 8 false
  | .number value => .number value
  | .label name => .label name
  | .memory count .. => .at_ (memoryUnit, 0) count true

/-! ### The meaning of an instruction -/

/-- The lanes of `width` bytes of a register of `bytes` bytes, each copied from a spot. -/
def lanes (target : Spot) (bytes width : Nat) (from_ : Nat → Spot) : List Effect :=
  (List.range (bytes / width)).map fun k => ((target.1, target.2 + k * width), .copy (from_ k) width)

/-- An operation on the lanes of two registers. -/
def operate (op : Op) (target : Spot) (bytes width : Nat) (a b : Spot) : List Effect :=
  (List.range (bytes / width)).map fun k =>
    ((target.1, target.2 + k * width), .two op width (a.1, a.2 + k * width) (b.1, b.2 + k * width))

/-- Zeros at the bytes `from_` to `to` of a register. -/
def zeros (register from_ to : Nat) : Effect := ((vectorUnit register, from_), .fill (List.replicate (to - from_) (.num 0)))

/-- Bits `at_` to `at_ + count` of a number. -/
def bits (value at_ count : Nat) : Nat := value / 2 ^ at_ % 2 ^ count

/-- The minimum and the maximum of integers, by name. -/
def extreme (stem : String) : Option (Op × Nat) := do
  let largest ← if stem.startsWith "pmax" then some true else if stem.startsWith "pmin" then some false else none
  let (ranking, width) ← match (stem.drop 4).toString with
    | "sb" => some (Ranking.signed, 1) | "sw" => some (.signed, 2) | "sd" => some (.signed, 4) | "sq" => some (.signed, 8)
    | "ub" => some (.unsigned, 1) | "uw" => some (.unsigned, 2) | "ud" => some (.unsigned, 4) | "uq" => some (.unsigned, 8)
    | _ => none
  return (if largest then .higher ranking else .lower ranking, width)

/-- Whether the instruction reads a source as a pattern of lanes. The answer is the number of the
source. -/
def patternSource (stem : String) (sources : List Place) : Option Nat :=
  match stem, sources with
  | "pshufb", [_, _] => some 1
  | "permd", [_, _] | "permps", [_, _] | "permw", [_, _] | "permb", [_, _] | "permq", [_, .at_ ..] | "permpd", [_, .at_ ..] => some 0
  | "permt2b", [_, _, _] | "permt2w", [_, _, _] | "permt2d", [_, _, _] | "permt2q", [_, _, _] | "permt2ps", [_, _, _] | "permt2pd", [_, _, _] => some 1
  | "permi2b", [_, _, _] | "permi2w", [_, _, _] | "permi2d", [_, _, _] | "permi2q", [_, _, _] | "permi2ps", [_, _, _] | "permi2pd", [_, _, _] => some 0
  | "permilps", [_, .at_ ..] | "permilpd", [_, .at_ ..] => some 1
  | _, _ => none

/-- A number that the listing writes, as a number of 64 bits. -/
def unsigned64 (value : Int) : Nat := (value % (2 ^ 64 : Nat)).toNat

/-- The write of an instruction that changes the flags in another way than `cmp`: bytes that are no numbers,
so that a later read of the flags has no meaning. -/
def flagsLost : Effect := ((flagUnit, 0), .fill (List.replicate 3 (.addr codeUnit 0 0)))

/-- The effects of an instruction on general registers. A move takes any bytes, also the bytes of a
key. An addition works on numbers and addresses that do not depend on the keys. A write of four bytes
clears the upper half. -/
def generalMeaning (name : String) (places : List Place) : Option (List Effect) := do
  let input (place : Place) : Option Input := match place with
    | .at_ spot 8 _ => some (.at_ spot)
    | .number value => some (.number (unsigned64 value))
    | _ => none
  match name, places with
  | "mov", [.at_ target 8 _, .at_ source 8 _] => return [(target, .copy source 8)]
  | "mov", [.at_ target 8 _, .number value] | "movabs", [.at_ target 8 false, .number value] => return [(target, .fill (Word.num (unsigned64 value)).bytes)]
  | "mov", [.at_ target 4 false, .number value] =>
    return [(target, .fill (Word.num (unsigned64 value % 2 ^ 32)).bytes)]
  -- A write of one or two bytes keeps the rest of the register.
  | "mov", [.at_ target n false, .number value] =>
    if n < 4 then return [(target, .fill ((Word.num (unsigned64 value)).bytes.take n))] else none
  -- A load of fewer than eight bytes into a register clears the rest. The bytes may belong to a key.
  | "mov", [.at_ target 4 false, .at_ source 4 _] => return [(target, .copy source 4), ((target.1, 4), .fill (List.replicate 4 (.num 0)))]
  | "movzx", [.at_ target _ false, .at_ source n _] =>
    if n < 4 then return [(target, .copy source n), ((target.1, n), .fill (List.replicate (8 - n) (.num 0)))] else none
  | "xor", [.at_ a 4 false, .at_ b 4 false] => if a = b then return [(a, .fill (Word.num 0).bytes), flagsLost] else none
  | "cmp", [.at_ first 8 _, source] => return [((flagUnit, 0), .compare first (← input source))]
  -- A sum of four bytes clears the upper half.
  | "add", [.at_ target 4 false, .number value] =>
    return [(target, .compute (fun rows => do
      let own := ofBytes (← (← rows.head?).mapM MByte.number)
      return (Word.num ((own + unsigned64 value) % 2 ^ 32)).bytes) [(target, 4)]), flagsLost]
  | "add", [.at_ target 8 _, source] => return [(target, .word .add target (← input source)), flagsLost]
  | "sub", [.at_ target 8 _, source] => return [(target, .word .sub target (← input source)), flagsLost]
  | "and", [.at_ target 8 _, source] => return [(target, .word .and target (← input source)), flagsLost]
  | "inc", [.at_ target 8 false] => return [(target, .word .add target (.number 1)), flagsLost]
  | "imul", [.at_ target 8 false, .at_ source 8 _] => return [(target, .word .times target (.at_ source)), flagsLost]
  -- A move by zero bits keeps the flags, so the form has no meaning here.
  | "shl", [.at_ target 8 false, .number value] =>
    if 0 < value ∧ value < 64 then return [(target, .word .left target (.number value.toNat)), flagsLost] else none
  | _, _ => none

/-- The bytes that an instruction on mask registers reads and writes, from the last letter of the name. -/
def maskBytes (stem : String) : Option Nat :=
  match (stem.toList.getLast?) with | some 'b' => some 1 | some 'w' => some 2 | some 'd' => some 4 | some 'q' => some 8 | _ => none

/-- The effects of an instruction on mask registers. A write clears the rest of a register. -/
def maskMeaning (stem : String) (places : List Place) : Option (List Effect) := do
  let n ← maskBytes stem
  let written (target : Spot) (memory : Bool) (source : Source) : List Effect :=
    (target, source) :: if memory || n = 8 then [] else [((target.1, target.2 + n), .fill (List.replicate (8 - n) (.num 0)))]
  match places with
  | [.at_ target _ memory, .at_ source _ _] => if stem.startsWith "kmov" then return written target memory (.copy source n) else none
  -- The lower half of the answer comes from the last source.
  | [.at_ target _ false, .at_ a _ false, .at_ b _ false] =>
    let rest := (written target false (.copy b n)).tail
    if stem.startsWith "kunpck" then return (target, .copy b (n / 2)) :: ((target.1, target.2 + n / 2), .copy a (n / 2)) :: rest
    else if stem.startsWith "kand" && !stem.startsWith "kandn" then
      return (List.range n).map (fun k => ((target.1, target.2 + k), .bits .and (a.1, a.2 + k) (b.1, b.2 + k))) ++ rest
    -- Two times one register: every bit is equal.
    else if a ≠ b then none
    else if stem.startsWith "kxnor" then return written target false (.fill (List.replicate n (.num 255)))
    else if stem.startsWith "kxor" then return written target false (.fill (List.replicate n (.num 0)))
    else none
  | [.at_ target _ false, .at_ a _ false, .number imm] =>
    let left ← if stem.startsWith "kshiftl" then some true else if stem.startsWith "kshiftr" then some false else none
    let count := imm.toNat
    return written target false (.compute (fun rows => do
      let value := ofBytes (← (← rows.head?).mapM MByte.number)
      return (toBytes n (if left then value * 2 ^ count else value / 2 ^ count)).map .num) [(a, n)])
  | _ => none

/-- The effects of an instruction on vectors: `target` has `n` bytes, and `pattern` holds the bytes of
the source that `patternSource` names. A shuffle that stays inside the 128-bit halves repeats for
each half, and `half k` is the first lane of the half of the lane `k`. -/
def vectorMeaning (stem : String) (target : Spot) (n : Nat) (sources : List Place) (pattern : List UInt8) : Option (List Effect) := do
  let lane (s : Spot) (width k : Nat) : Spot := (s.1, s.2 + k * width)
  if let some (op, width) := extreme stem then
    let [.at_ a _ _, .at_ b _ _] := sources | none
    return operate op target n width a b
  match stem, sources with
  | "movdqa", [.at_ a _ _] | "movdqu", [.at_ a _ _] | "movaps", [.at_ a _ _] | "movups", [.at_ a _ _]
  | "movapd", [.at_ a _ _] | "movupd", [.at_ a _ _] | "movdqa32", [.at_ a _ _] | "movdqa64", [.at_ a _ _]
  | "movdqu8", [.at_ a _ _] | "movdqu16", [.at_ a _ _] | "movdqu32", [.at_ a _ _] | "movdqu64", [.at_ a _ _] => return [(target, .copy a n)]
  | "pshufd", [.at_ a _ _, .number imm] | "permilps", [.at_ a _ _, .number imm] =>
    return lanes target n 4 fun k => lane a 4 (k / 4 * 4 + bits imm.toNat (2 * (k % 4)) 2)
  | "permilpd", [.at_ a _ _, .number imm] =>
    return lanes target n 8 fun k => lane a 8 (k / 2 * 2 + bits imm.toNat k 1)
  | "pshuflw", [.at_ a _ _, .number imm] =>
    return lanes target n 2 fun k => lane a 2 (if k % 8 < 4 then k / 8 * 8 + bits imm.toNat (2 * (k % 8)) 2 else k)
  | "pshufhw", [.at_ a _ _, .number imm] =>
    return lanes target n 2 fun k => lane a 2 (if k % 8 < 4 then k else k / 8 * 8 + 4 + bits imm.toNat (2 * (k % 8 - 4)) 2)
  | "permq", [.at_ a _ _, .number imm] | "permpd", [.at_ a _ _, .number imm] =>
    return lanes target n 8 fun k => lane a 8 (k / 4 * 4 + bits imm.toNat (2 * (k % 4)) 2)
  | "shufps", [.at_ a _ _, .at_ b _ _, .number imm] =>
    return lanes target n 4 fun k => lane (if k % 4 < 2 then a else b) 4 (k / 4 * 4 + bits imm.toNat (2 * (k % 4)) 2)
  | "shufpd", [.at_ a _ _, .at_ b _ _, .number imm] =>
    return lanes target n 8 fun k => lane (if k % 2 = 0 then a else b) 8 (k / 2 * 2 + bits imm.toNat k 1)
  | "pblendd", [.at_ a _ _, .at_ b _ _, .number imm] | "blendps", [.at_ a _ _, .at_ b _ _, .number imm] =>
    return lanes target n 4 fun k => lane (if bits imm.toNat k 1 = 1 then b else a) 4 k
  | "blendpd", [.at_ a _ _, .at_ b _ _, .number imm] =>
    return lanes target n 8 fun k => lane (if bits imm.toNat k 1 = 1 then b else a) 8 k
  | "pblendw", [.at_ a _ _, .at_ b _ _, .number imm] =>
    return lanes target n 2 fun k => lane (if bits imm.toNat (k % 8) 1 = 1 then b else a) 2 k
  | "perm2i128", [.at_ a _ _, .at_ b _ _, .number imm] | "perm2f128", [.at_ a _ _, .at_ b _ _, .number imm] =>
    if bits imm.toNat 3 1 = 1 ∨ bits imm.toNat 7 1 = 1 then none
    return lanes target n 16 fun k => lane (if bits imm.toNat (4 * k + 1) 1 = 1 then b else a) 16 (bits imm.toNat (4 * k) 1)
  | "inserti128", [.at_ a _ _, .at_ b 16 _, .number imm] | "insertf128", [.at_ a _ _, .at_ b 16 _, .number imm] =>
    return lanes target n 16 fun k => if k = bits imm.toNat 0 1 then b else lane a 16 k
  | "inserti32x4", [.at_ a _ _, .at_ b 16 _, .number imm] | "insertf32x4", [.at_ a _ _, .at_ b 16 _, .number imm]
  | "inserti64x2", [.at_ a _ _, .at_ b 16 _, .number imm] | "insertf64x2", [.at_ a _ _, .at_ b 16 _, .number imm] =>
    return lanes target n 16 fun k => if k = imm.toNat % (n / 16) then b else lane a 16 k
  | "inserti32x8", [.at_ a _ _, .at_ b 32 _, .number imm]
  | "inserti64x4", [.at_ a _ _, .at_ b 32 _, .number imm] | "insertf64x4", [.at_ a _ _, .at_ b 32 _, .number imm] =>
    return lanes target n 32 fun k => if k = bits imm.toNat 0 1 then b else lane a 32 k
  -- Blocks of 16 bytes: the lower half of the answer comes from `a`, and the upper half from `b`.
  | "shufi64x2", [.at_ a _ _, .at_ b _ _, .number imm] | "shufi32x4", [.at_ a _ _, .at_ b _ _, .number imm]
  | "shuff64x2", [.at_ a _ _, .at_ b _ _, .number imm] | "shuff32x4", [.at_ a _ _, .at_ b _ _, .number imm] =>
    let blocks := n / 16
    return lanes target n 8 fun k =>
      let block := if blocks = 4 then bits imm.toNat (2 * (k / 2)) 2 else bits imm.toNat (k / 2) 1
      lane (if k / 2 < blocks / 2 then a else b) 8 (2 * block + k % 2)
  -- The lanes of `b` and then the lanes of `a`, moved down.
  | "alignd", [.at_ a _ _, .at_ b _ _, .number imm] | "alignq", [.at_ a _ _, .at_ b _ _, .number imm] =>
    let width := if stem = "alignd" then 4 else 8
    let count := n / width
    return lanes target n width fun k =>
      let from_ := k + imm.toNat % count
      if from_ < count then lane b width from_ else lane a width (from_ - count)
  -- The 16 bytes of `b` and then the 16 bytes of `a`, moved down. Zeros follow behind `a`.
  | "palignr", [.at_ a _ _, .at_ b _ _, .number imm] =>
    return (List.range n).map fun k =>
      let half := k / 16 * 16
      let from_ := k % 16 + imm.toNat
      ((target.1, target.2 + k),
        if from_ < 16 then .copy (lane b 1 (half + from_)) 1
        else if from_ < 32 then .copy (lane a 1 (half + (from_ - 16))) 1
        else .fill [.num 0])
  | "punpcklbw", s | "punpcklwd", s | "punpckldq", s | "punpcklqdq", s | "unpcklps", s | "unpcklpd", s
  | "punpckhbw", s | "punpckhwd", s | "punpckhdq", s | "punpckhqdq", s | "unpckhps", s | "unpckhpd", s =>
    let [.at_ a _ _, .at_ b _ _] := s | none
    let width := if stem.endsWith "bw" then 1 else if stem.endsWith "wd" then 2 else if stem.endsWith "qdq" || stem.endsWith "pd" then 8 else 4
    let count := 16 / width
    let start := if stem.startsWith "punpckh" || stem.startsWith "unpckh" then count / 2 else 0
    return lanes target n width fun k => lane (if k % 2 = 0 then a else b) width (k / count * count + start + k % count / 2)
  | "pshufb", [.at_ a _ _, .at_ _ _ _] =>
    return (List.range n).map fun k =>
      let control := (pattern.getD k 0).toNat
      ((target.1, target.2 + k), if control < 128 then .copy (lane a 1 (k / 16 * 16 + control % 16)) 1 else .fill [.num 0])
  | "permb", [.at_ _ _ _, .at_ b _ _] => return picked target n 1 b b pattern
  | "permw", [.at_ _ _ _, .at_ b _ _] => return picked target n 2 b b pattern
  | "permd", [.at_ _ _ _, .at_ b _ _] | "permps", [.at_ _ _ _, .at_ b _ _] => return picked target n 4 b b pattern
  | "permq", [.at_ _ _ _, .at_ b _ _] | "permpd", [.at_ _ _ _, .at_ b _ _] => return picked target n 8 b b pattern
  -- Two sources: `permt2` writes over the first source, and `permi2` writes over the pattern.
  | "permt2b", [.at_ a _ _, _, .at_ b _ _] | "permi2b", [_, .at_ a _ _, .at_ b _ _] => return picked target n 1 a b pattern
  | "permt2w", [.at_ a _ _, _, .at_ b _ _] | "permi2w", [_, .at_ a _ _, .at_ b _ _] => return picked target n 2 a b pattern
  | "permt2d", [.at_ a _ _, _, .at_ b _ _] | "permi2d", [_, .at_ a _ _, .at_ b _ _]
  | "permt2ps", [.at_ a _ _, _, .at_ b _ _] | "permi2ps", [_, .at_ a _ _, .at_ b _ _] => return picked target n 4 a b pattern
  | "permt2q", [.at_ a _ _, _, .at_ b _ _] | "permi2q", [_, .at_ a _ _, .at_ b _ _]
  | "permt2pd", [.at_ a _ _, _, .at_ b _ _] | "permi2pd", [_, .at_ a _ _, .at_ b _ _] => return picked target n 8 a b pattern
  | "permilps", [.at_ a _ _, .at_ _ _ _] =>
    return lanes target n 4 fun k => lane a 4 (k / 4 * 4 + (pattern.getD (4 * k) 0).toNat % 4)
  | "permilpd", [.at_ a _ _, .at_ _ _ _] =>
    return lanes target n 8 fun k => lane a 8 (k / 2 * 2 + (pattern.getD (8 * k) 0).toNat / 2 % 2)
  -- A move of one value clears the rest of a register, and writes only the value to the memory.
  | "movd", [.at_ a _ _] => single target n 4 a
  | "movq", [.at_ a _ _] => single target n 8 a
  | "movsd", [.at_ a _ true] => single target n 8 a
  | "movss", [.at_ a _ true] => single target n 4 a
  | "movlps", [.at_ a _ false] | "movlpd", [.at_ a _ false] => return [(target, .copy a 8)]
  | "movhps", [.at_ a _ false] | "movhpd", [.at_ a _ false] => return [(target, .copy (a.1, a.2 + 8) 8)]
  | "movlps", [.at_ a _ _, .at_ b _ true] | "movlpd", [.at_ a _ _, .at_ b _ true] => return inserted target n 8 a b 0
  | "movhps", [.at_ a _ _, .at_ b _ true] | "movhpd", [.at_ a _ _, .at_ b _ true] => return inserted target n 8 a b 1
  | "pinsrb", [.at_ a _ _, .at_ b _ _, .number imm] => return inserted target n 1 a b (imm.toNat % 16)
  | "pinsrw", [.at_ a _ _, .at_ b _ _, .number imm] => return inserted target n 2 a b (imm.toNat % 8)
  | "pinsrd", [.at_ a _ _, .at_ b _ _, .number imm] => return inserted target n 4 a b (imm.toNat % 4)
  | "pinsrq", [.at_ a _ _, .at_ b _ _, .number imm] => return inserted target n 8 a b (imm.toNat % 2)
  | "pextrb", [.at_ a _ _, .number imm] => if n = 1 then return [(target, .copy (lane a 1 (imm.toNat % 16)) 1)] else none
  | "pextrw", [.at_ a _ _, .number imm] => if n = 2 then return [(target, .copy (lane a 2 (imm.toNat % 8)) 2)] else none
  | "pextrd", [.at_ a _ _, .number imm] => if n = 4 then return toGeneral target 4 (lane a 4 (imm.toNat % 4)) else none
  | "pextrq", [.at_ a _ _, .number imm] => if n = 8 then return [(target, .copy (lane a 8 (imm.toNat % 2)) 8)] else none
  | "extractps", [.at_ a _ _, .number imm] => if n = 4 then return toGeneral target 4 (lane a 4 (imm.toNat % 4)) else none
  | "pand", [.at_ a _ _, .at_ b _ _] | "pandd", [.at_ a _ _, .at_ b _ _] | "pandq", [.at_ a _ _, .at_ b _ _] | "andps", [.at_ a _ _, .at_ b _ _] | "andpd", [.at_ a _ _, .at_ b _ _] => return bitwise .and target n a b
  | "por", [.at_ a _ _, .at_ b _ _] | "pord", [.at_ a _ _, .at_ b _ _] | "porq", [.at_ a _ _, .at_ b _ _] | "orps", [.at_ a _ _, .at_ b _ _] | "orpd", [.at_ a _ _, .at_ b _ _] => return bitwise .or target n a b
  | "pandn", [.at_ a _ _, .at_ b _ _] | "pandnd", [.at_ a _ _, .at_ b _ _] | "pandnq", [.at_ a _ _, .at_ b _ _] | "andnps", [.at_ a _ _, .at_ b _ _] | "andnpd", [.at_ a _ _, .at_ b _ _] => return bitwise .andNot target n a b
  | "broadcasti128", [.at_ a _ _] | "broadcastf128", [.at_ a _ _] | "broadcasti32x4", [.at_ a _ _] | "broadcastf32x4", [.at_ a _ _]
  | "broadcasti64x2", [.at_ a _ _] | "broadcastf64x2", [.at_ a _ _] => return lanes target n 16 fun _ => a
  | "broadcasti64x4", [.at_ a _ _] | "broadcastf64x4", [.at_ a _ _] => return lanes target n 32 fun _ => a
  | "pbroadcastb", [.at_ a _ _] => return lanes target n 1 fun _ => a
  | "pbroadcastw", [.at_ a _ _] => return lanes target n 2 fun _ => a
  | "pbroadcastd", [.at_ a _ _] | "broadcastss", [.at_ a _ _] => return lanes target n 4 fun _ => a
  | "pbroadcastq", [.at_ a _ _] | "broadcastsd", [.at_ a _ _] => return lanes target n 8 fun _ => a
  | "movddup", [.at_ a _ _] => return lanes target n 8 fun k => lane a 8 (k / 2 * 2)
  | "extracti128", [.at_ a _ _, .number imm] | "extractf128", [.at_ a _ _, .number imm] =>
    return [(target, .copy (lane a 16 (bits imm.toNat 0 1)) 16)]
  | "extracti32x4", [.at_ a m _, .number imm] | "extractf32x4", [.at_ a m _, .number imm]
  | "extracti64x2", [.at_ a m _, .number imm] | "extractf64x2", [.at_ a m _, .number imm] =>
    return [(target, .copy (lane a 16 (imm.toNat % (m / 16))) 16)]
  | "extracti64x4", [.at_ a _ _, .number imm] | "extractf64x4", [.at_ a _ _, .number imm] =>
    return [(target, .copy (lane a 32 (bits imm.toNat 0 1)) 32)]
  -- A turn of a lane to the left by whole bytes.
  | "prold", [.at_ a _ _, .number imm] => turned target n 4 a imm.toNat
  | "prolq", [.at_ a _ _, .number imm] => turned target n 8 a imm.toNat
  -- The number holds the answer for each group of three bits, one bit of each source: 255 is always one.
  | "pternlogd", [.at_ _ _ _, .at_ _ _ _, .number 255] | "pternlogq", [.at_ _ _ _, .at_ _ _ _, .number 255] =>
    return [(target, .fill (List.replicate n (.num 255)))]
  -- A shift of a lane by whole bytes moves the bytes.
  | "psrlw", [.at_ a _ _, .number imm] => shifted target n 2 a imm.toNat false
  | "psrld", [.at_ a _ _, .number imm] => shifted target n 4 a imm.toNat false
  | "psrlq", [.at_ a _ _, .number imm] => shifted target n 8 a imm.toNat false
  | "psllw", [.at_ a _ _, .number imm] => shifted target n 2 a imm.toNat true
  | "pslld", [.at_ a _ _, .number imm] => shifted target n 4 a imm.toNat true
  | "psllq", [.at_ a _ _, .number imm] => shifted target n 8 a imm.toNat true
  | "pslldq", [.at_ a _ _, .number imm] =>
    return (List.range n).map fun k => ((target.1, target.2 + k),
      if k % 16 < imm.toNat then .fill [.num 0] else .copy (a.1, a.2 + k - imm.toNat) 1)
  | "psrldq", [.at_ a _ _, .number imm] =>
    return (List.range n).map fun k => ((target.1, target.2 + k),
      if 16 ≤ k % 16 + imm.toNat then .fill [.num 0] else .copy (a.1, a.2 + k + imm.toNat) 1)
  -- An exclusive or of a register with the register is zero, and a register equals the register.
  | "pxor", [.at_ a _ false, .at_ b _ false] | "xorps", [.at_ a _ false, .at_ b _ false] | "xorpd", [.at_ a _ false, .at_ b _ false]
  | "pxord", [.at_ a _ false, .at_ b _ false] | "pxorq", [.at_ a _ false, .at_ b _ false] =>
    if a = b then return [(target, .fill (List.replicate n (.num 0)))] else return bitwise .xor target n a b
  | "pxor", [.at_ a _ _, .at_ b _ _] | "xorps", [.at_ a _ _, .at_ b _ _] | "xorpd", [.at_ a _ _, .at_ b _ _] => return bitwise .xor target n a b
  | "pcmpeqb", [.at_ a _ false, .at_ b _ false] | "pcmpeqw", [.at_ a _ false, .at_ b _ false]
  | "pcmpeqd", [.at_ a _ false, .at_ b _ false] | "pcmpeqq", [.at_ a _ false, .at_ b _ false] =>
    if a = b then return [(target, .fill (List.replicate n (.num 255)))] else none
  -- Sums of numbers that do not depend on the keys, such as the lengths behind the first register.
  | "paddb", [.at_ a _ _, .at_ b _ _] => return added target n 1 a b
  | "paddw", [.at_ a _ _, .at_ b _ _] => return added target n 2 a b
  | "paddd", [.at_ a _ _, .at_ b _ _] => return added target n 4 a b
  | "paddq", [.at_ a _ _, .at_ b _ _] => return added target n 8 a b
  | "pcmpgtb", [.at_ a _ _, .at_ b _ _] => return operate (.above .signed) target n 1 a b
  | "pcmpgtw", [.at_ a _ _, .at_ b _ _] => return operate (.above .signed) target n 2 a b
  | "pcmpgtd", [.at_ a _ _, .at_ b _ _] => return operate (.above .signed) target n 4 a b
  | "pcmpgtq", [.at_ a _ _, .at_ b _ _] => return operate (.above .signed) target n 8 a b
  | "blendvpd", [.at_ a _ _, .at_ b _ _, .at_ m _ _] => return blended target n 8 a b m
  | "blendvps", [.at_ a _ _, .at_ b _ _, .at_ m _ _] => return blended target n 4 a b m
  | "pblendvb", [.at_ a _ _, .at_ b _ _, .at_ m _ _] => return blended target n 1 a b m
  | _, _ => none
where
  /-- The sum of each lane of two rows of numbers. -/
  added (target : Spot) (n width : Nat) (a b : Spot) : List Effect :=
    [(target, .compute (fun rows => do
      let [a, b] ← rows.mapM (·.mapM MByte.number) | none
      return (List.range (n / width)).flatMap fun k =>
        let lane (bytes : List UInt8) := ofBytes ((bytes.drop (k * width)).take width)
        (toBytes width (lane a + lane b)).map .num) [(a, n), (b, n)])]
  /-- One value of `width` bytes in the lowest lane of a register, or in the memory. -/
  single (target : Spot) (n width : Nat) (a : Spot) : Option (List Effect) :=
    if target.1 < 32 then some [(target, .copy a width), ((target.1, target.2 + width), .fill (List.replicate (16 - width) (.num 0)))]
    else if n = width then some (toGeneral target width a) else none
  /-- `width` bytes, to the memory or to a general register. A write of four bytes to a register clears the
  upper half. -/
  toGeneral (target : Spot) (width : Nat) (a : Spot) : List Effect :=
    (target, .copy a width) :: if target.1 < constantUnit ∧ width = 4 then [((target.1, 4), .fill (List.replicate 4 (.num 0)))] else []
  /-- Every lane of `width` bytes, moved by a count of bits that is a multiple of eight. -/
  shifted (target : Spot) (n width : Nat) (a : Spot) (count : Nat) (up : Bool) : Option (List Effect) :=
    if count % 8 ≠ 0 then none else
    let bytes := count / 8
    some <| (List.range n).map fun k => ((target.1, target.2 + k),
      let stays := if up then bytes ≤ k % width else k % width + bytes < width
      if stays then .copy (a.1, if up then a.2 + k - bytes else a.2 + k + bytes) 1 else .fill [.num 0])
  /-- Every lane of `width` bytes, turned to the left by a count of bits that is a multiple of eight. -/
  turned (target : Spot) (n width : Nat) (a : Spot) (count : Nat) : Option (List Effect) :=
    if count % 8 ≠ 0 then none else
    some <| (List.range n).map fun k => ((target.1, target.2 + k),
      .copy (a.1, a.2 + k / width * width + (k % width + width - count / 8 % width) % width) 1)
  /-- Each lane from the lanes of `a` and then of `b`, by the lowest bits of the lane of the pattern. With one
  source, `a` and `b` are equal. -/
  picked (target : Spot) (n width : Nat) (a b : Spot) (pattern : List UInt8) : List Effect :=
    let pattern := pattern.toArray
    let count := n / width
    lanes target n width fun k =>
      let from_ := (pattern.getD (width * k) 0).toNat % (2 * count)
      if from_ < count then (a.1, a.2 + from_ * width) else (b.1, b.2 + (from_ - count) * width)
  /-- The register `a` with the value `b` in one lane. -/
  inserted (target : Spot) (n width : Nat) (a b : Spot) (at_ : Nat) : List Effect :=
    (List.range (n / width)).map fun k => ((target.1, target.2 + k * width), .copy (if k = at_ then b else (a.1, a.2 + k * width)) width)
  bitwise (op : Bitwise) (target : Spot) (n : Nat) (a b : Spot) : List Effect :=
    (List.range n).map fun k => ((target.1, target.2 + k), .bits op (a.1, a.2 + k) (b.1, b.2 + k))
  /-- The lane of `b` where the highest bit of the lane of `m` is one, and the lane of `a` elsewhere. -/
  blended (target : Spot) (n width : Nat) (a b m : Spot) : List Effect :=
    (List.range (n / width)).map fun k => ((target.1, target.2 + k * width),
      .pick width (m.1, m.2 + k * width + (width - 1)) (b.1, b.2 + k * width) (a.1, a.2 + k * width))

/-- Whether the instruction needs an address that is a multiple of the bytes of an operand of 16 bytes or
more. The instructions without a leading `v` need such an address, except for the moves with a `u`. -/
def needsAligned (stem : String) (vex : Bool) : Bool :=
  ["movdqa", "movaps", "movapd", "movdqa32", "movdqa64"].contains stem || (!vex && !["movdqu", "movups", "movupd"].contains stem)

/-! ### Forms with a mask, and forms that repeat a value -/

/-- The bytes of the lanes that a mask chooses, for the instructions with a masked form. -/
def maskedWidth (stem : String) : Option Nat :=
  match extreme stem with
  | some (_, width) => some width
  | none => [("movdqu8", 1), ("movdqu16", 2), ("movdqa32", 4), ("movdqu32", 4), ("movdqa64", 8), ("movdqu64", 8),
      ("movaps", 4), ("movups", 4), ("movapd", 8), ("movupd", 8), ("pbroadcastb", 1), ("pbroadcastw", 2), ("pbroadcastd", 4),
      ("pbroadcastq", 8), ("pblendmb", 1), ("pblendmw", 2), ("pblendmd", 4), ("pblendmq", 8), ("blendmps", 4), ("blendmpd", 8),
      ("inserti32x4", 4), ("inserti32x8", 4), ("inserti64x2", 8), ("inserti64x4", 8)].lookup stem

/-- The count of bytes that a source gives. -/
def sizeOf_ : Source → Nat
  | .copy _ count => count
  | .fill bytes => bytes.length
  | .two _ width _ _ | .pick width _ _ _ => width
  | .bits .. => 1
  | .word .. => 8
  | .compare .. => 3
  | .compute .. => 0

/-- A copy of many bytes as copies of `width` bytes. -/
def split_ (width : Nat) : Effect → List Effect
  | (spot, .copy from_ count) =>
    if width < count ∧ count % width = 0 then
      (List.range (count / width)).map fun k => ((spot.1, spot.2 + k * width), .copy (from_.1, from_.2 + k * width) width)
    else [(spot, .copy from_ count)]
  | effect => [effect]

/-- The effects on the lanes whose bit of `mask` is one. Every other lane stays, or becomes zero with
`zeroing`. An effect on more than one lane has no meaning here. -/
def masked (target : Spot) (width mask : Nat) (zeroing : Bool) (effects : List Effect) : Option (List Effect) := do
  let parts ← (effects.flatMap (split_ width)).mapM fun (spot, source) =>
    let at_ := spot.2 - target.2
    let size := sizeOf_ source
    if spot.1 = target.1 ∧ target.2 ≤ spot.2 ∧ 0 < size ∧ at_ % width + size ≤ width then
      some (if mask.testBit (at_ / width) then [(spot, source)]
        else if zeroing then [(spot, .fill (List.replicate size (.num 0)))] else [])
    else none
  return parts.flatten

/-- Puts the place of a value of `width` bytes in the place of the name `repeatedUnit`. An effect that reads
more than one copy of the value at once has no meaning here. -/
def repeated (value : Spot) (width : Nat) (effects : List Effect) : Option (List Effect) :=
  let own (size : Nat) (spot : Spot) : Option Spot :=
    if spot.1 = repeatedUnit then if spot.2 % width + size ≤ width then some (value.1, value.2 + spot.2 % width) else none else some spot
  effects.mapM fun (spot, source) => do
    let source : Source ← match source with
      | .copy from_ count => (own count from_).map (.copy · count)
      | .fill bytes => some (.fill bytes)
      | .two op size a b => do pure (.two op size (← own size a) (← own size b))
      | .bits op a b => do pure (.bits op (← own 1 a) (← own 1 b))
      | .pick .. | .compute .. | .word .. | .compare .. => none
    return (spot, source)

/-- One line with the operands read. -/
structure Instruction where
  /-- The name without a leading `v`. -/
  stem : String
  /-- Whether the name has a leading `v`: the form with a separate target, which clears the rest of
  the register. -/
  vex : Bool
  operands : List Operand
  /-- The mask register behind the target, and whether the lanes without a one become zero. -/
  mask : Option (Nat × Bool) := none
  /-- How many copies of the value in memory the instruction reads: `{1to8}` gives 8. -/
  copies : Option Nat := none
  deriving Inhabited

def instruction (line : Line) : Option Instruction := do
  let (texts, mask) ← match line.operands with
    | [] => some ([], none)
    | first :: rest => match first.splitOn " {" with
      | [_] => some (first :: rest, none)
      | [first, mask] => (maskRegister (mask.dropEnd 1).toString).map fun k => (first :: rest, some (k, false))
      | [first, mask, "z}"] => (maskRegister (mask.dropEnd 1).toString).map fun k => (first :: rest, some (k, true))
      | _ => none
  -- No form names `k0` as the mask of the lanes.
  if let some (0, _) := mask then none
  let mut copies := none
  let mut operands := []
  for text in texts.reverse do
    match text.splitOn "]{1to" with
    | [_] => operands := (← operand text) :: operands
    | [text, count] =>
      if copies.isSome then none
      copies := some (← (count.dropEnd 1).toString.toNat?)
      operands := (← operand (text ++ "]")) :: operands
    | _ => none
  -- No instruction of the listings has two memory operands, and the meaning has a name for one alone.
  if (operands.filter fun | .memory .. => true | _ => false).length > 1 then none
  if line.name.startsWith "v" then return { stem := (line.name.drop 1).toString, vex := true, operands, mask, copies }
  else return { stem := line.name, vex := false, operands, mask, copies }

/-- The places of the operands. -/
def Instruction.places (own : Instruction) : List Place := own.operands.map Operand.place

/-- The memory operand, the count of the bytes, and whether the operand comes first. An instruction writes
no other operand than the first one. -/
def Instruction.memory (own : Instruction) : Option (Operand × Nat × Bool) :=
  own.operands.zipIdx.findSome? fun | (.memory count base index distance label, k) => some (.memory count base index distance label, count, k = 0) | _ => none

/-- The line behind a label. -/
def lineOf (labels : List (String × Nat × Nat)) (operands : List Operand) : Option Nat :=
  match operands with
  | [.label name] => (labels.lookup name).map Prod.snd
  | _ => none

/-- The sources of a vector instruction: without the leading `v`, an instruction with two inputs also
reads the target. -/
def Instruction.sources (own : Instruction) (places : List Place) : List Place :=
  let store := match places with | .at_ _ _ true :: _ => true | _ => false
  let moves := (own.stem.startsWith "mov" && (store || !["movhps", "movhpd", "movlps", "movlpd"].contains own.stem)) ||
    own.stem.startsWith "pextr" || ["pshufd", "pshuflw", "pshufhw", "extractps"].contains own.stem
  if own.stem.startsWith "permt2" || own.stem.startsWith "permi2" then places
  else if own.vex || moves then places.tail else places

/-- The spots that hold the pattern of a shuffle. -/
def Instruction.shuffle (own : Instruction) (places : List Place) : Option (List Spot) :=
  let sources := own.sources places
  match patternSource own.stem sources with
  | none => some []
  | some k => match sources[k]? with
    | some (.at_ spot count _) => some ((List.range count).map fun i => (spot.1, spot.2 + i))
    | _ => none

/-- A compare of numbers that do not depend on the keys, into a mask register: bit `k` says whether the lane
`k` of the first source is above the lane of the second source, as signed numbers. A mask behind the target
clears the bits of the other lanes. -/
def Instruction.maskCompare (own : Instruction) (places : List Place) : Option (List Effect) := do
  let width ← [("pcmpgtb", 1), ("pcmpgtw", 2), ("pcmpgtd", 4), ("pcmpgtq", 8)].lookup own.stem
  let .mask _ :: _ := own.operands | none
  let [.at_ target _ _, .at_ a n _, .at_ b m _] := places | none
  if n ≠ m ∨ own.copies.isSome then none
  let chosen ← match own.mask with
    | none => some []
    | some (register, false) => some [((maskUnit register, 0), 8)]
    | some (_, true) => none
  return [(target, .compute (fun rows => do
    let a :: b :: chosen ← rows.mapM (·.mapM MByte.number) | none
    let rank (bytes : List UInt8) (k : Nat) := Ranking.signed.rank width (ofBytes ((bytes.drop (k * width)).take width))
    let lanes := (List.range (n / width)).filter fun k => rank b k < rank a k && chosen.all fun mask => (ofBytes mask).testBit k
    return (toBytes 8 ((lanes.map (2 ^ ·)).sum)).map .num) ((a, n) :: (b, n) :: chosen))]

/-- The spots that hold the mask: the bytes with one bit for each lane. -/
def Instruction.maskSpots (own : Instruction) (places : List Place) : Option (List Spot) :=
  if own.stem.startsWith "pcmpgt" then some [] else
  match own.mask, places with
  | none, _ => some []
  | some (register, _), .at_ _ n _ :: _ => do
    let width ← maskedWidth own.stem
    return (List.range ((n / width + 7) / 8)).map fun i => (maskUnit register, i)
  | _, _ => none

/-- The spots of the flags that a move with a condition reads. -/
def Instruction.flagSpots (own : Instruction) : List Spot :=
  if own.stem.startsWith "cmov" then (List.range 3).map fun i => (flagUnit, i) else []

/-- The multiple that an instruction `and rsp, -64` or `and rsp, -32` moves the stack pointer to. -/
def Instruction.alignment (own : Instruction) : Option Nat :=
  match own.stem, own.vex, own.operands with
  | "and", false, [.general register 8, .number value] =>
    if register = stackPointer ∧ [-16, -32, -64].contains value then some value.natAbs else none
  | _, _, _ => none

/-- The bytes that instructions reserve with `sub rsp`. The size of a large frame comes from `eax`. -/
def reserved (code : Array Instruction) : Nat := (code.foldl (fun (total, eax) own =>
  match own.stem, own.operands with
  | "mov", [.general 0 4, .number value] => (total, value.toNat)
  | "sub", [.general 4 8, .number value] => (total + value.toNat, eax)
  | "sub", [.general 4 8, .general 0 8] => (total + eax, eax)
  | _, _ => (total, eax)) (0, 0)).1

/-- Whether the instruction at a line may touch the place `spot` with the memory operand. `allowed` says which bytes of
the stack the line may touch. -/
def mayTouch (code : Array Instruction) (residue : Nat → Option (Nat × Nat)) (allowed : Nat → Nat → Int → Nat → Bool) (at_ : Nat) (spot : Spot) : Bool :=
  match (code[at_]?).bind fun own => own.memory.map (own, ·) with
  | none => false
  | some (own, _, count, first) =>
    -- The constants stand in memory that no program can write.
    !(first && spot.1 = constantUnit) && allowed at_ spot.1 spot.2 count && (count < 16 || !needsAligned own.stem own.vex ||
      (residue spot.1).any fun (rest, step) => step % count = 0 ∧ (rest + spot.2) % count = 0)

/-- What the instruction at a line does, from the bytes of `addresses` and of `patterns`. `floor` is the place of the last
register that the function saved on the stack, and `room` is the count of the reserved bytes of the frame. -/
def act (code : Array Instruction) (labels : List (String × Nat × Nat)) (allowed : Nat → Nat → Int → Nat → Bool) (floor : Int) (room : Nat)
    (at_ : Nat) (bytes pattern : List MByte) : Option Action := do
  let own ← code[at_]?
  let next := .line (at_ + 1)
  -- The unit and the place of the stack pointer.
  let stackAt : Option (Nat × Int) := match wordOf (bytes.take 8) with
    | some (.addr unit place) => if (unit = stackUnit ∨ unit = frameUnit) ∧ 8 ≤ place then some (unit, place) else none
    | _ => none
  match own.stem, own.vex, own.operands with
  | "ret", false, [] => return { effects := [], next := .done }
  -- The jumps after a compare of numbers with a sign: where the first number is less, and where the first number is not less.
  | "jl", false, operands => return { effects := [], next := .choose (flagUnit, 0) (← lineOf labels operands) (at_ + 1) }
  | "jge", false, operands => return { effects := [], next := .choose (flagUnit, 0) (at_ + 1) (← lineOf labels operands) }
  | "and", false, [.general _ 8, .number _] => do
    let (unit, place) ← stackAt
    if own.alignment.isNone ∨ unit ≠ stackUnit ∨ place + room ≠ floor then none
    return { effects := [((generalUnit stackPointer, 0), .fill (Word.addr frameUnit 0).bytes), flagsLost], next }
  | "push", false, [.general register 8] => do
    let (unit, place) ← stackAt
    if !allowed at_ unit (place - 8) 8 then none
    return { effects := [((unit, (place - 8).toNat), .copy (generalUnit register, 0) 8),
      ((generalUnit stackPointer, 0), .fill (Word.addr unit (place - 8)).bytes)], next }
  | "pop", false, [.general register 8] => do
    let (unit, place) ← stackAt
    if !allowed at_ unit place 8 then none
    return { effects := [((generalUnit stackPointer, 0), .fill (Word.addr unit (place + 8)).bytes),
      ((generalUnit register, 0), .copy (unit, place.toNat) 8)], next }
  -- The helper touches each page of a frame of `rax` bytes, and keeps every register. The call and the
  -- helper write the return address, `rcx` and `rax` below the stack pointer.
  | "call", false, [.label "__chkstk"] => do
    let (unit, place) ← stackAt
    let .num size ← wordOf (bytes.drop 8) | none
    if place < 24 ∨ place < size ∨ !allowed at_ unit (place - 24) 24 then none
    return { effects := [((unit, (place - 8).toNat), .fill (Word.addr codeUnit (at_ + 1)).bytes),
      ((unit, (place - 16).toNat), .copy (generalUnit 1, 0) 8), ((unit, (place - 24).toNat), .copy (generalUnit 0, 0) 8), flagsLost], next }
  -- An address, or a sum of numbers. A target of four bytes takes the lower half of a sum.
  | "lea", false, [.general register size, .memory _ base index distance symbol] => do
    let first := if base.isSome then wordOf (bytes.take 8) else none
    let second := if index.isSome then wordOf ((bytes.drop (8 * base.toList.length)).take 8) else none
    match (← (Operand.memory 1 base index distance symbol).address labels).spot first second with
    | some spot =>
      if size = 8 then return { effects := [((generalUnit register, 0), .fill (Word.addr spot.1 spot.2).bytes)], next } else none
    | none =>
      if symbol.isSome ∨ size < 4 then none
      let number (word : Option Word) : Option Int := match word with | some (.num value) => some value | _ => none
      let first ← if base.isSome then number first else some 0
      let second ← match index with
        | some (_, scale) => (number second).map (· * (scale : Int))
        | none => some 0
      let sum := ((first + second + distance) % ((256 ^ size : Nat) : Int)).toNat
      return { effects := [((generalUnit register, 0), .fill (Word.num sum).bytes)], next }
  | "cmovl", false, [.general target 8, .general source 8] => match pattern with
    | [.num 1, _, _] => return { effects := [((generalUnit target, 0), .copy (generalUnit source, 0) 8)], next }
    | [.num 0, _, _] => return { effects := [], next }
    | _ => none
  | "zeroupper", true, [] => return { effects := (List.range 16).map fun r => zeros r 16 64, next }
  | _, _, _ =>
    let places := own.places
    -- Without the leading `v`, a choice by a mask reads the mask from `xmm0` alone.
    match own.vex, own.operands with
    | false, [_, _, .vector (_ + 1) _] => none
    | _, _ => pure ()
    let plain := own.mask.isNone && own.copies.isNone
    if plain then
      if let some effects := generalMeaning own.stem places then return { effects, next }
      if own.stem.startsWith "k" then return { effects := ← maskMeaning own.stem places, next }
    if let some effects := own.maskCompare places then return { effects, next }
    -- Every other vector instruction with a mask register among the operands is another instruction than the
    -- form with vectors alone.
    if own.operands.any fun | .mask _ => true | _ => false then none
    let pattern ← pattern.mapM MByte.number
    let .at_ target n memory :: _ := places | none
    let shuffle ← own.shuffle places
    -- A value that the instruction repeats gets a name, so that each lane finds a copy.
    let value := places.findSome? fun | .at_ spot count true => some (spot, count) | _ => none
    let named := if own.copies.isNone then places else places.map fun
      | .at_ _ _ true => .at_ (repeatedUnit, 0) n true
      | place => place
    let mask := ofBytes (pattern.drop shuffle.length)
    let effects ← match own.stem.startsWith "pblendm" || own.stem.startsWith "blendm", own.mask, own.sources named with
      -- The lane of `b` where the bit of the mask is one, and the lane of `a` elsewhere.
      | true, some (_, false), [.at_ a _ _, .at_ b _ _] => do
        let width ← maskedWidth own.stem
        pure (lanes target n width fun k =>
          let own := if mask.testBit k then b else a
          (own.1, own.2 + k * width))
      | true, _, _ => none
      | false, _, sources => vectorMeaning own.stem target n sources (pattern.take shuffle.length)
    let effects ← match own.copies, value with
      | none, _ => some effects
      | some copies, some (spot, width) => if copies * width = n ∧ !memory then repeated spot width effects else none
      | _, _ => none
    let effects ← match own.mask with
      | some (_, zeroing) =>
        if own.stem.startsWith "pblendm" || own.stem.startsWith "blendm" then some effects
        else (maskedWidth own.stem).bind fun width => masked target width mask zeroing effects
      | none => some effects
    let rest := if own.vex && !memory && target.1 < 32 then [zeros target.1 n 64] else []
    return { effects := effects ++ rest, next }

/-- The program of a listing. For the first address of a unit, `residue` gives a rest and a divisor, or
nothing where the address can be any address. An instruction that needs an aligned address then has no
meaning. `start` is the place of the stack pointer at the first instruction. -/
def program (listing : Listing) (residue : Nat → Option (Nat × Nat)) (start : Nat := stackBelow) : Option Program := do
  let code ← listing.lines.mapM instruction
  let labels := listing.labels
  -- One instruction can move the stack pointer to the frame. After that, the function may touch the reserved
  -- bytes of the frame, and may not touch the stack below `floor`, the last register that the function saved.
  let aligning := code.findIdx? (·.alignment.isSome)
  if (code.filter (·.alignment.isSome)).size > 1 then none
  let jumps := code.toList.zipIdx.filter fun (own, _) => own.stem.startsWith "j"
  -- A jump over the instruction that moves the stack pointer would break the order that `allowed` reads.
  if let some moves := aligning then
    if !jumps.all fun (own, at_) => moves < at_ && (lineOf labels own.operands).any (moves < ·) then none
  let floor : Int := match aligning with
    | some at_ => start - 8 * ((code.extract 0 at_).filter (·.stem = "push")).size
    | none => 0
  let room := (aligning.map fun at_ => reserved (code.extract 0 at_)).getD 0
  let residue (unit : Nat) : Option (Nat × Nat) :=
    if unit = frameUnit then aligning.bind fun at_ => (code[at_]?.bind (·.alignment)).map fun step => (0, step) else residue unit
  let allowed (at_ unit : Nat) (place : Int) (count : Nat) : Bool :=
    if unit = frameUnit then decide (place + count ≤ room)
    else unit ≠ stackUnit || aligning.any (at_ < ·) || floor ≤ place
  return {
    -- `lea` works out an address and touches no memory.
    memory := fun at_ => do
      let own ← code[at_]?
      if own.stem = "lea" then none
      let (operand, _) ← own.memory
      operand.address labels
    fits := mayTouch code residue allowed
    addresses := fun at_ => do
      let own ← code[at_]?
      -- An instruction that moves the stack pointer reads the stack pointer as an address.
      let stack := if ["push", "pop", "ret", "call"].contains own.stem || own.alignment.isSome then (List.range 8).map fun i => (generalUnit stackPointer, i) else []
      -- The helper `__chkstk` reads the size of the frame from `rax`.
      let size := if own.stem = "call" then (List.range 8).map fun i => (generalUnit 0, i) else []
      return stack ++ size ++ if own.stem = "lea" then own.operands.flatMap Operand.addressSpots else []
    patterns := fun at_ => do
      let own ← code[at_]?
      if own.stem = "lea" then return []
      let places := own.places
      return (← own.shuffle places) ++ (← own.maskSpots places) ++ own.flagSpots
    action := act code labels allowed floor room }

/-! ### The state before a call -/

/-- The registers that a function gives back to the caller: `rbx`, `rsp`, `rbp` and `r12` to `r15`. -/
def keptRegisters : List Nat := [3, 4, 5, 12, 13, 14, 15]

end Sortnet.X86
