import SortnetProofs
open Sortnet

/-!
Checks listings and networks. The theorems of `SortnetProofs` say what an answer "proved" means.

    check <file.s>...      proves that each listing keeps the promise of the name of the function
    check @<list>          reads the names of the files from a list; a claim in words can follow a name
    check <file.txt>...    proves that each network of a data file sorts
    check passed <file>... names each listing that passes; a file `.bundle` holds many listings
    check table <file>     compares the meaning of the instructions with the runs of a processor
-/

/-- The compares of a data file: `[(0,1),(2,3)]`, one layer on a line. -/
def readNetwork (text : String) : List Compare := Id.run do
  let mut out := #[]
  for line in text.splitOn "\n" do
    if line.startsWith "[(" then
      let mut rest := (line.map fun c => if c.isDigit then c else ' ').splitOn " " |>.filterMap String.toNat?
      for _ in [0:rest.length / 2] do
        match rest with
        | a :: b :: more => out := out.push (a, b); rest := more
        | _ => pure ()
  return out.toList

/-- Checks the networks of data files. -/
def networks (files : List String) : IO UInt32 := do
  let keys : List Key ← files.mapM fun (file : String) => do
    let cs := readNetwork (← IO.FS.readFile file)
    return { count := cs.foldl (fun n c => max n (max c.1 c.2 + 1)) 0, compares := cs }
  let known := proveAll keys
  let mut failed := 0
  for (file, key) in files.zip keys do
    let ok := known.contains key
    if !ok then failed := failed + 1
    IO.println s!"{file}: {key.count} inputs, {key.compares.length} compares, {if ok then "proved" else "NOT proved"}"
  return if failed == 0 then 0 else 1

/-- A call of a function, with the claim about the call. A claim holds every byte of the stack, and a function can have
thousands of calls, so each check builds the claim and drops the claim again. -/
structure Call where
  arrays : X86.Arrays
  claim : Unit → Claim
  /-- The claim about many arrays, where the function has a loop. -/
  loop : Option (Unit → LoopClaim) := none

/-- The claims in words, one for each call. An order is `asc` or `desc`:

    sort <type> <count> <order> aligned          a sort of one aligned array
    sort <type> <count> <order> parts <front>    a sort of an array of `front` keys and an array with the other keys
    sort <type> <count> <order> ptr <least>      a sort of an array of `least` to `count` keys, and the count as a number
    sort <type> <count> <order> multi            a sort of each of many arrays at a stride, with the count of the arrays and the stride as numbers
    merge <type> <left>x<right> <order> aligned  a merge of two aligned arrays into a third one
    topk <type> <count> k<k> <order>             the `k` last keys of the order, from an aligned array, in any order
    topk <type> <count> k<k> <order> ptr         the `k` last keys of the order, from an array of `k` to `count` keys, and the count as a number
    topk <type> <count> k<k> <order> multi       the `k` last keys of the order, from each of many arrays at a stride, with the answers at a second stride

The first call of a function for many counts has the most keys. -/
def callsOf (words : List String) (listing : Listing) : Option (List Call) := do
  let verb :: type :: counts :: form := words | none
  let counts ← (counts.splitOn "x").mapM String.toNat?
  let bits ← (type.drop 1).toString.toNat?
  let ranking ← if type.startsWith "i" then some Ranking.signed else if type.startsWith "u" then some .unsigned else none
  let selected (k : String) : Option Nat := if k.startsWith "k" then (k.drop 1).toString.toNat? else none
  let fewer (count least : Nat) : List Nat := (List.range (count + 1 - least)).map (count - ·)
  let array (count : Nat) (role : X86.Role) (aligned : Bool) := X86.Argument.array { count, role, aligned }
  let amount (own : Amount) := X86.Argument.amount own
  let (order, top, calls) : String × Option Nat × List (List X86.Argument) ← match verb, counts, form with
    | "sort", [count], [order, "multi"] =>
      some (order, none, [[.array { count, role := .inPlace, aligned := false, room := true }, amount .count, amount (.stride 0)]])
    | "topk", [count], [k, order, "multi"] => do
      let k ← selected k
      some (order, some k, [[array count .source false, amount .count, amount (.stride 0), array k .answer false, amount (.stride 1)]])
    | "sort", [count], [order, "aligned"] => some (order, none, [[array count .inPlace true]])
    | "sort", [count], [order, "parts", front] => do
      let front ← front.toNat?
      if front < count then some (order, none, [[array front .inPlace false, array (count - front) .inPlace false]]) else none
    | "sort", [count], [order, "ptr", least] => do
      some (order, none, (fewer count (← least.toNat?)).map fun own => [array own .inPlace false, .number own])
    | "merge", [left, right], [order, "aligned"] =>
      some (order, none, [[array left .part true, array right .part true, array (left + right) .answer true]])
    | "topk", [count], [k, order] => do
      let k ← selected k
      some (order, some k, [[array count .source true, array k .answer false]])
    | "topk", [count], [k, order, "ptr"] => do
      let k ← selected k
      some (order, some k, (fewer count k).map fun own => [array own .source false, .number own, array k .answer false])
    | _, _, _ => none
  let descending ← match order with | "asc" => some false | "desc" => some true | _ => none
  if calls.isEmpty then none
  return calls.map fun arguments => {
    arrays := X86.arraysOf arguments
    claim := fun _ => X86.claimOfCall listing arguments (bits / 8) ranking descending top
    loop := if form.contains "multi" then some fun _ => X86.claimOfLoop listing arguments (bits / 8) ranking descending top else none }

/-- The claim in the name of a function: `sortnet_sort_<type>_<count>_<order>_<feature set>` for the
aligned form of a sort, `sortnet_merge_<type>_<left>x<right>_<order>_<feature set>` for a merge, and
`sortnet_topk_<type>_<count>_k<k>_<feature set>` for a selection, with `_desc` behind `k` for the lowest
keys. -/
def wordsOf (name : String) : List String :=
  match name.splitOn "_" with
  | ["sortnet", "topk", type, count, k, _] => ["topk", type, count, k, "asc"]
  | ["sortnet", "topk", type, count, k, "desc", _] => ["topk", type, count, k, "desc"]
  | ["sortnet", "topk", type, count, k, "ptr", _] => ["topk", type, count, k, "asc", "ptr"]
  | ["sortnet", "topk", type, count, k, "desc", "ptr", _] => ["topk", type, count, k, "desc", "ptr"]
  | ["sortnet", "topk", type, count, k, "multi", _] => ["topk", type, count, k, "asc", "multi"]
  | ["sortnet", "topk", type, count, k, "desc", "multi", _] => ["topk", type, count, k, "desc", "multi"]
  | ["sortnet", "sort", type, count, order, "multi", _] => ["sort", type, count, order, "multi"]
  | ["sortnet", verb, type, counts, order, _] => [verb, type, counts, order, "aligned"]
  | _ => []

/-- Why a listing fails: how far the symbolic run comes. -/
def reason (claim : Claim) (listing : Listing) (program : Program) (known : Std.HashMap Key Sorter) : String := Id.run do
  let mut at_ := 0
  let mut units := claim.units
  let mut table := claim.table
  for _ in [0:100000] do
    match (symbolic []).step program at_ units table with
    | none =>
      let line := s!"no meaning: {(listing.lines[at_]?.map fun l => s!"{l.name} {l.operands}").getD "end"}"
      -- The first effect that the symbolic machine cannot work out, with the bytes that the effect reads.
      let some memory := (symbolic []).operand program at_ units | return line ++ " (place)"
      let look (spot : Spot) := (symbolic []).look units (named memory spot)
      let some addresses := (program.addresses at_).bind (·.mapM look) | return line ++ " (address)"
      let some patterns := (program.patterns at_).bind (·.mapM look) | return line ++ " (pattern)"
      let some action := program.action at_ addresses patterns | return line ++ " (instruction)"
      for (_, source) in action.effects do
        let source := source.named memory
        if (symbolicWork source units table).isNone then
          let show_ (s : Spot) (n : Nat) := s!"{repr (units.reads s n)}"
          let bytes := match source with
            | .bits _ a b => show_ a 1 ++ " | " ++ show_ b 1
            | .two _ w a b => show_ a w ++ " | " ++ show_ b w
            | .pick w m a b => show_ m 1 ++ " ? " ++ show_ a w ++ " : " ++ show_ b w
            | .copy a n => show_ a n
            | _ => ""
          return s!"{line} ({bytes})"
      return line
    | some (none, u, t) =>
      let some answer := claim.answer u t | return "the array holds no terms"
      let (order, key) := networkBehind claim t answer
      if !order.isPerm (List.range claim.count) then return s!"the wires {order}"
      let some sorter := known[key]? | return s!"no proof for the network of {key.compares.length} compares"
      let some (wires, _) := compareTerms claim.low claim.high claim.width sorter.compares (claim.start order 0) t | return "no terms for the network"
      if !(List.range claim.answers).all (fun k => wires[k]? == answer[k]?) then return "the network gives other terms"
      return "the run ends, a kept byte changes"
    | some (some next, u, t) => at_ := next; units := u; table := t
  return "no end"

/-- One listing with the calls, and the network and the order of the wires that a first run of the first
call shows. -/
structure Item where
  name : String
  listing : Listing
  calls : List Call
  network : Key
  order : List Nat

/-- The name, the claim and the text of each listing of the files. The claim stands behind the name of the
file, or the name of the function holds the claim. A bundle holds many listings, each behind a line
`@@ <name of the function> <any words>`. A claim in words can stand at the end of the line, behind `##`. -/
def textsOf (files : List String) : IO (List (String × List String × String)) := do
  let mut out := []
  for file in files do
    let file :: words := file.splitOn " " | continue
    let text ← IO.FS.readFile file
    if file.endsWith ".bundle" then
      for part in (text.splitOn "@@ ").tail do
        let name := (part.takeWhile (· != '\n')).toString
        let words := match name.splitOn " ## " with
          | [_, words] => words.splitOn " "
          | _ => wordsOf ((name.splitOn " ").headD "")
        out := (name, words, (part.drop (name.length + 1)).toString) :: out
    else
      let name := (((file.splitOn "/").getLastD "").dropEnd 2).toString
      out := (name, if words.isEmpty then wordsOf name else words, text) :: out
  return out.reverse

/-- Parts of a list, each of at most `size` items. -/
def chunks (size : Nat) (items : List α) : List (List α) :=
  (List.range ((items.length + size - 1) / size)).map fun k => (items.drop (k * size)).take size

/-- Checks listings. With `passed`, the answer names every listing that passes. -/
def listings (files : List String) (passed : Bool := false) : IO UInt32 := do
  let start ← IO.monoMsNow
  let texts ← textsOf files
  let items := inParallel texts fun (name, words, text) => (Id.run do
    let some listing := readListing "#" text | return Except.error s!"{name}: unreadable"
    let some calls := callsOf words listing | return .error s!"{name}: no claim"
    let some { arrays, claim, loop } := calls.head? | return .error s!"{name}: no claim"
    let claim := claim ()
    let some program := X86.program listing arrays.residue | return .error s!"{name}: unreadable operand"
    if let some loop := loop then
      let loop := loop ()
      match loopPlan loop program listing.lines.size with
      | .error why => return .error s!"{name}: {why}"
      | .ok (_, units, table) =>
        let some answer := loop.one.answer units table | return .error s!"{name}: the array holds no terms after a turn"
        let (order, network) := networkBehind loop.one table answer
        return .ok { name, listing, calls, network, order }
    let none_ : List Nat × Key := ([], { count := claim.count, compares := [] })
    let (order, network) := match (symbolic []).run program none (listing.lines.size + 1) 0 claim.units claim.table with
      | some (units, table) => match claim.answer units table with
        | some answer => networkBehind claim table answer
        | none => none_
      | none => none_
    return .ok { name, listing, calls, network, order } : Except String Item)
  let mut failed := 0
  let mut own : List Item := []
  for item in items do
    match item with
    | .ok item => own := item :: own
    | .error why => failed := failed + 1; IO.println why
  -- Each network once.
  let mut seen : Std.HashMap Key Unit := ∅
  for item in own do seen := seen.insertIfNew item.network ()
  let known := proveAll seen.keys
  let middle ← IO.monoMsNow
  -- The calls of a function for many counts take several parts, so that every core has work.
  let parts := own.zipIdx.flatMap fun (item, own) => (chunks 8 item.calls).map fun calls => (own, item, calls)
  let wrongs := inParallel parts fun (own, item, calls) =>
    -- The network of the first call serves every call.
    let search : Search := fun _ _ => return (item.order, ← known[item.network]?)
    let holds (call : Call) : Bool :=
      match X86.program item.listing call.arrays.residue with
        | some program => match call.loop with
          -- The start of a turn holds every byte of the stack too, so each check works the start out again.
          | some loop => match loopPlan (loop ()) program item.listing.lines.size with
            | .ok (plan, _) => call.arrays.all (!·.aligned) && (loop ()).check program (item.listing.lines.size + 1) search plan
            | .error _ => false
          | none => (call.claim ()).check program (item.listing.lines.size + 1) search
        | none => false
    (own, calls.find? (!holds ·))
  let mut wrongCall : Std.HashMap Nat Call := ∅
  for (at_, wrong) in wrongs do
    if let some call := wrong then wrongCall := wrongCall.insertIfNew at_ call
  let mut proved := 0
  let mut shown := 0
  for (item, at_) in own.zipIdx do
    match wrongCall[at_]? with
    | none =>
      proved := proved + 1
      if passed then IO.println s!"PROVED {item.name}"
    | some call =>
      failed := failed + 1
      shown := shown + 1
      if shown ≤ 12 then
        if let some program := X86.program item.listing call.arrays.residue then
          let claim := call.claim ()
          if call.loop.isSome then IO.println s!"{item.name}: the check of the loop fails, the network {if known.contains item.network then "is proved" else "has no proof"}"
          else IO.println s!"{item.name}, {claim.count} keys: {reason claim item.listing program known}"
  let calls := own.foldl (fun n item => n + item.calls.length) 0
  IO.println s!"{proved} listings proved, {failed} not proved, {calls} calls, {seen.size} networks; networks {middle - start} ms, listings {(← IO.monoMsNow) - middle} ms"
  return if failed == 0 then 0 else 1

/-- The arguments, where `@<file>` stands for the lines of the file. -/
def filesOf (args : List String) : IO (List String) := do
  let mut out := #[]
  for arg in args do
    if arg.startsWith "@" then
      out := out ++ (((← IO.FS.readFile (arg.drop 1).toString).splitOn "\n").map fun line => line.trimAscii.toString).filter (· != "")
    else out := out.push arg
  return out.toList

def main (args : List String) : IO UInt32 := do
  if let "passed" :: files := args then return ← listings (← filesOf files) (passed := true)
  if let ["table", file] := args then return if ← X86.compareWithProcessor file then 0 else 1
  let files ← filesOf args
  if files.all (·.endsWith ".txt") then networks files else listings files
