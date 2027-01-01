/-!
Reads the text of an assembly listing: the instructions, the constants and the labels.
-/

namespace Sortnet

/-- One line of code: the name of the instruction, and the texts of the operands. -/
structure Line where
  name : String
  operands : List String
  deriving Repr, Inhabited

/-- A listing: the instructions, the bytes of the constants, and where each label stands, as the
number of the next constant byte and the number of the next instruction. -/
structure Listing where
  lines : Array Line := #[]
  constants : Array UInt8 := #[]
  labels : List (String × Nat × Nat) := []

/-- A number in decimal or in hexadecimal digits. -/
def integer (text : String) : Option Int := do
  let (negative, digits) := if text.startsWith "-" then (true, (text.drop 1).toString) else (false, text)
  let value ← if digits.startsWith "0x" then
      let digits := (digits.drop 2).toString.toList
      if digits.isEmpty then none else
      digits.foldlM (init := 0) fun value c => do
        let digit ← if c.isDigit then some (c.toNat - '0'.toNat)
          else if 'a' ≤ c ∧ c ≤ 'f' then some (c.toNat - 'a'.toNat + 10)
          else if 'A' ≤ c ∧ c ≤ 'F' then some (c.toNat - 'A'.toNat + 10) else none
        return 16 * value + digit
    else digits.toNat?
  return if negative then -value else value

/-- The operands of an instruction: the parts between the commas outside every bracket. -/
def splitOperands (text : String) : List String := Id.run do
  let mut depth := 0
  let mut own := ""
  let mut out := #[]
  for c in text.toList do
    if c == '[' || c == '{' then depth := depth + 1
    if c == ']' || c == '}' then depth := depth - 1
    if c == ',' && depth == 0 then
      out := out.push own.trimAscii.toString; own := ""
    else own := own.push c
  out := out.push own.trimAscii.toString
  return (out.filter (· != "")).toList

/-- The number of a constant, as `width` bytes. -/
private def constantBytes (width : Nat) (value : Int) : List UInt8 :=
  let value := (value % (256 ^ width : Nat)).toNat
  (List.range width).map fun i => UInt8.ofNat (value / 256 ^ i % 256)

/-- A line that starts with a point. A line that writes no constant changes nothing. -/
private def directive (listing : Listing) (name : String) (values : List String) : Option Listing := do
  let write (width : Nat) : Option Listing := do
    let bytes ← values.mapM fun value => do return constantBytes width (← integer value)
    return { listing with constants := listing.constants ++ bytes.flatten.toArray }
  match name with
  | ".byte" => write 1
  | ".short" | ".hword" => write 2
  | ".long" | ".word" => write 4
  | ".quad" | ".xword" => write 8
  | ".p2align" =>
    -- The constants start at a multiple of 64 bytes, so the place of a constant shows the alignment.
    let size := 2 ^ (← integer (← values.head?)).toNat
    let more := (size - listing.constants.size % size) % size
    return { listing with constants := listing.constants ++ Array.replicate more 0 }
  | ".zero" =>
    let count := (← integer (← values.head?)).toNat
    let fill ← match values.tail with | [] => some 0 | value :: _ => integer value
    return { listing with constants := listing.constants ++ Array.replicate count (UInt8.ofNat (fill % 256).toNat) }
  | _ => return listing

/-- Reads a listing whose comments start with `comment`. -/
def readListing (comment : String) (text : String) : Option Listing := do
  let mut listing : Listing := {}
  for line in text.splitOn "\n" do
    if line.startsWith "#" then continue
    let code := ((line.splitOn comment).headD "").trimAscii.toString
    if code == "" then continue
    if code.endsWith ":" then
      let label := (code.dropEnd 1).toString
      listing := { listing with labels := (label, listing.constants.size, listing.lines.size) :: listing.labels }
    else
      let name := (code.takeWhile fun c => !c.isWhitespace).toString
      let rest := (code.drop name.length).toString
      if name.startsWith "." then
        listing ← directive listing name (splitOperands rest)
      else
        listing := { listing with lines := listing.lines.push { name, operands := splitOperands rest } }
  return listing

end Sortnet
