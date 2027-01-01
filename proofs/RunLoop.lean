import SortnetProofs
open Sortnet X86

/-!
Runs whole functions for many arrays on the machine `real`, and compares each answer with a sort of Lean:
`lake env lean --run RunLoop.lean <folder of the listings>`.
-/

/-- Whether a function for many arrays puts each array in order on the machine `real`, and leaves every other byte. -/
def runLoop (file : String) (width count many stride : Nat) (signed descending : Bool) : IO Bool := do
  let some listing := readListing "#" (← IO.FS.readFile file) | throw (.userError "unreadable")
  let arguments := [Argument.array { count, role := .inPlace, aligned := false, room := true }, .amount .count, .amount (.stride 0)]
  let some own := program listing (arraysOf arguments).residue | throw (.userError "no program")
  let size := (many * stride + count) * width + 64
  let byte (i : Nat) : UInt8 := UInt8.ofNat ((i * i * 2654435761 + i * 40503 + 12345) / 65536)
  let memory := (Array.range size).map byte
  let general (r : Nat) : Word := if r = 4 then .addr stackUnit stackBelow else if r = 7 then .addr arrayUnit 0 else if r = 6 then .num many else if r = 2 then .num stride else .num (r * 1234567891234567)
  let units : Units MByte := (Array.range 32).map (fun r => (Array.range 64).map fun i => .num (byte (r * 64 + i + 777)))
    ++ (Array.range 16).map (fun r => (general r).bytes.toArray) ++ (Array.range 8).map (fun _ => (Word.num 99).bytes.toArray)
    ++ #[listing.constants.map .num, (Array.range (stackBelow + 64)).map fun i => .num (byte (i + 5)), Array.replicate 3 (.num 9), Array.replicate frameSize (.num 3), memory.map .num]
  let some (after, _) := real.run own none 1000000 0 units () | throw (.userError s!"{file}: the real run fails")
  let rank (bytes : List UInt8) : Int := (if signed then Ranking.signed else .unsigned).rank width (ofBytes bytes)
  let mut want := memory
  for a in [0:many] do
    let values := (List.range count).map fun k => ((memory.extract ((a * stride + k) * width) ((a * stride + k + 1) * width)).toList)
    let order := values.mergeSort fun x y => if descending then rank y ≤ rank x else rank x ≤ rank y
    for (value, k) in order.zipIdx do
      for (b, i) in value.zipIdx do want := want.setIfInBounds ((a * stride + k) * width + i) b
  let good := after.getD arrayUnit #[] == want.map .num
  let kept := (keptRegisters.all fun r => after.getD (generalUnit r) #[] == units.getD (generalUnit r) #[])
  IO.println s!"{((file.splitOn "/").getLastD "")}: {many} arrays, stride {stride}: {if good && kept then "right" else "WRONG"}"
  return good && kept

def main (args : List String) : IO UInt32 := do
  let [folder] := args | IO.eprintln "usage: lake env lean --run RunLoop.lean <folder of the listings>"; return 2
  let mut right := true
  for (many, stride) in [(0, 16), (1, 16), (3, 16), (4, 21)] do
    right := (← runLoop (folder ++ "/avx2/sortnet_sort_i32_16_asc_multi_avx2.s") 4 16 many stride true false) && right
    right := (← runLoop (folder ++ "/avx512/sortnet_sort_u8_12_desc_multi_avx512.s") 1 12 many stride false true) && right
    right := (← runLoop (folder ++ "/sse42/sortnet_sort_i16_10_asc_multi_sse42.s") 2 10 many stride true false) && right
  right := (← runLoop (folder ++ "/avx2/sortnet_sort_i64_512_asc_multi_avx2.s") 8 512 2 515 true false) && right
  right := (← runLoop (folder ++ "/sse42/sortnet_sort_u32_512_desc_multi_sse42.s") 4 512 3 512 false true) && right
  return if right then 0 else 1
