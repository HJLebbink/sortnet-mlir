import SortnetProofs.X86
import Std.Data.HashMap

/-!
Compares the meaning of the instructions with a processor.

A test program runs every instruction form of the listings on a processor and writes what each run
changed. Here the machine `real` runs the instruction from equal registers and memory, and every
byte must agree. The page is a test of `X86.lean`, not a proof: the inputs are random.
-/

namespace Sortnet.X86

private def digit (c : UInt8) : UInt8 := if c < 58 then c - 48 else c - 87

/-- The bytes behind two digits each. -/
private def bytesOf (text : String) : ByteArray := Id.run do
  let digits := text.toUTF8
  let mut out := ByteArray.emptyWithCapacity (digits.size / 2)
  for k in [0:digits.size / 2] do out := out.push (digit digits[2 * k]! * 16 + digit digits[2 * k + 1]!)
  return out

private def numbers (bytes : ByteArray) (from_ to : Nat) : Array MByte := (bytes.extract from_ to).data.map .num

/-- The registers and the memory before a test. -/
structure Before where
  vectors : Array (Array MByte)
  masks : Array (Array MByte)
  numbers : Array (Array MByte)
  stack : Array MByte
  array : Array MByte
  /-- The three bytes of `flagUnit`. -/
  flags : Array MByte

/-- Where the stack, the array and the code of the tests start, and the places of the stack pointer and of
every address before a test. -/
structure Bases where
  stack : Nat
  array : Nat
  code : Nat
  stackPlace : Nat
  arrayPlace : Nat
  deriving Inhabited

/-- The lowest byte of the frame unit, where `step` is the multiple that the test moves the stack pointer to. -/
private def Bases.frame (bases : Bases) (step : Nat) : Int := ((bases.stack + bases.stackPlace) / step * step : Nat)

private def Bases.value (bases : Bases) (step : Nat) : MByte → UInt8
  | .num value => value
  | .addr unit place part => 
    let base : Int := if unit = stackUnit then bases.stack else if unit = codeUnit then bases.code else if unit = frameUnit then bases.frame step else bases.array
    byteOf ((base + place : Int) % (2 ^ 64 : Nat)).toNat part

/-- The units before a test. A role says what a general register holds. -/
private def unitsOf (bases : Bases) (before : Before) (roles : String) (small : Nat) : Units MByte :=
  let general := roles.toList.toArray.mapIdx fun r role =>
    match role with
    | 'S' => (Word.addr stackUnit bases.stackPlace).bytes.toArray
    | 'A' => (Word.addr arrayUnit bases.arrayPlace).bytes.toArray
    | 'I' | 'F' => (Word.num small).bytes.toArray
    | _ => before.numbers.getD r #[]
  before.vectors ++ general ++ before.masks ++ #[#[], before.stack, before.flags, Array.replicate frameSize (.num 0), before.array]

/-- The answer of a test: no meaning in the table, every byte equal, or the first difference. -/
inductive Verdict where
  | unknown
  | equal
  | differs (what : String)

/-- Runs one instruction, and compares with the line that the processor gave. -/
private def judge (bases : Bases) (step : Nat) (states : Array Before) (roles : String) (program : Program) (line : String) : Verdict := Id.run do
  let state :: small :: changes := line.splitOn " " | return .differs "unreadable line"
  let some before := states[state.toNat!]? | return .differs "unknown state"
  let units := unitsOf bases before roles small.toNat!
  let some (_, after, _) := real.step program 0 units () | return .unknown
  -- What the processor gave: the bytes before, with the changes.
  let mut changed : Array (List (Nat × ByteArray)) := Array.replicate units.size []
  for change in changes do
    let [unit, place, bytes] := change.splitOn ":" | return .differs "unreadable change"
    changed := changed.modify unit.toNat! ((place.toNat!, bytesOf bytes) :: ·)
  for unit in [0:units.size] do
    let first := units.getD unit #[]
    let last := after.getD unit #[]
    let ranges := changed.getD unit []
    -- Most units stay, and two names of one array need no look at the bytes.
    -- After an instruction that loses the flags, the table says nothing about the flags.
    let open_ := unit = flagUnit && last.any (·.number.isNone)
    if !open_ && !(ranges.isEmpty && withPtrEq first last (fun _ => first == last) (by simp)) then
      let mut expected := first.map (bases.value step)
      for (place, bytes) in ranges do
        for k in [0:bytes.size] do expected := expected.setIfInBounds (place + k) bytes[k]!
      let own := last.map (bases.value step)
      if let some k := (List.range (max own.size expected.size)).find? fun k => own[k]? != expected[k]? then
        return .differs s!"state {state}, unit {unit}, byte {k}: the table gives {own[k]?}, the processor {expected[k]?}"
  return .equal

/-- One instruction with the lines of the runs. -/
structure Test where
  roles : String
  text : String
  runs : List String

private def Test.judge (test : Test) (bases : Bases) (states : Array Before) : Verdict := Id.run do
  let some listing := readListing "#" s!"\t{test.text}\n" | return .unknown
  let step := if test.text.endsWith "-32" then 32 else 64
  let some program := X86.program listing (fun _ => some (0, 64)) bases.stackPlace | return .unknown
  for run in test.runs do
    match X86.judge bases step states test.roles program run with
    | .equal => pure ()
    | verdict => return verdict
  return .equal

/-- Compares every test of a file. The answer is whether the table agrees with the processor. -/
def compareWithProcessor (file : String) : IO Bool := do
  let mut bases : Bases := default
  let mut states : Array Before := #[]
  let mut tests : Array Test := #[]
  for line in (← IO.FS.readFile file).splitOn "\n" do
    if line.startsWith "test " then
      let roles :: name := (line.drop 5).toString.splitOn " " | throw (.userError line)
      tests := tests.push { roles, text := " ".intercalate name, runs := [] }
    else if line.startsWith "state " then
      let [_, _, vectors, masks, general, stack, array, flags] := line.splitOn " " | throw (.userError "state")
      let vectors := bytesOf vectors
      let masks := bytesOf masks
      let general := bytesOf general
      let stack := bytesOf stack
      let array := bytesOf array
      states := states.push {
        vectors := (Array.range 32).map fun r => numbers vectors (64 * r) (64 * r + 64)
        masks := (Array.range 8).map fun r => numbers masks (8 * r) (8 * r + 8)
        numbers := (Array.range 16).map fun r => numbers general (8 * r) (8 * r + 8)
        stack := numbers stack 0 stack.size, array := numbers array 0 array.size, flags := numbers (bytesOf flags) 0 3 }
    else if line.startsWith "bases " then
      let [stack, array, code, stackPlace, arrayPlace] := (line.drop 6).toString.splitOn " " |>.map String.toNat! | throw (.userError "bases")
      bases := { stack, array, code, stackPlace, arrayPlace }
    else if line != "" then tests := tests.modify (tests.size - 1) fun test => { test with runs := line :: test.runs }
  let size := 256
  let tasks := (List.range (tests.size / size + 1)).map fun k => Task.spawn fun _ =>
    (tests.extract (k * size) (k * size + size)).map fun test => (test.text, test.judge bases states)
  let mut equal : Std.HashMap String Nat := ∅
  let mut unknown : Std.HashMap String (Nat × String) := ∅
  let mut wrong : Std.HashMap String Nat := ∅
  for task in tasks do
    for (text, verdict) in task.get do
      let name := (text.splitOn " ").headD ""
      match verdict with
      | .equal => equal := equal.insert name (equal.getD name 0 + 1)
      | .unknown => unknown := unknown.insert name ((unknown.getD name (0, text)).1 + 1, text)
      | .differs what =>
        if !wrong.contains name then IO.println s!"WRONG {text}: {what}"
        wrong := wrong.insert name (wrong.getD name 0 + 1)
  let count := equal.fold (fun n _ k => n + k) 0
  IO.println s!"{states.size} states, {tests.size} tests: {count} equal, {wrong.fold (fun n _ k => n + k) 0} wrong, {unknown.fold (fun n _ k => n + k.1) 0} without a meaning"
  if !wrong.isEmpty then IO.println s!"wrong: {", ".intercalate ((wrong.toList.map fun (name, k) => s!"{name} {k}").mergeSort)}"
  IO.println s!"equal: {", ".intercalate ((equal.toList.map fun (name, k) => s!"{name} {k}").mergeSort)}"
  IO.println s!"without a meaning: {"; ".intercalate ((unknown.toList.map fun (name, k, text) => s!"{name} {k} ({text})").mergeSort)}"
  return wrong.isEmpty

end Sortnet.X86
