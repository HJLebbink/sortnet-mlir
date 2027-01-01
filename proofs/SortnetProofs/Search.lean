import SortnetProofs.Loop
import SortnetProofs.Schedule

/-!
Finds the network behind the terms of a listing, and the order of the steps that prove a network.
Nothing here needs trust: a check reads each answer as a proposal.
-/

namespace Sortnet

/-- The compares behind the terms `answer`, on the wires of the keys, and the term of each wire at the end.
A wire has no term where the answer does not read the wire. -/
private def networkOf (claim : Claim) (table : Table) (answer : List Nat) : Array Compare × Array (Option Nat) := Id.run do
  let size := table.nodes.size
  -- The terms that the answer reads.
  let mut live := answer.foldl (fun live t => live.setIfInBounds t true) (Array.replicate size false)
  for back in [0:size] do
    let t := size - 1 - back
    if live.getD t false then
      if let some (.two _ _ a b) := table.nodes[t]? then live := (live.setIfInBounds a true).setIfInBounds b true
  -- The minimum and the maximum of two terms are the two sides of one compare.
  let mut lows : Std.HashMap (Nat × Nat) Nat := ∅
  let mut highs : Std.HashMap (Nat × Nat) Nat := ∅
  for t in [0:size] do
    if live.getD t false then
      if let some (.two op _ a b) := table.nodes[t]? then
        if op == claim.low then lows := lows.insert (a, b) t
        if op == claim.high then highs := highs.insert (a, b) t
  let mut wireOf : Std.HashMap Nat Nat := ∅
  let mut wires := (Array.range claim.count).map some
  for k in [0:claim.count] do wireOf := wireOf.insert k k
  let mut out := #[]
  for t in [0:size] do
    if live.getD t false then
      if let some (.two _ _ a b) := table.nodes[t]? then
        -- The compare runs where the table holds the first of the two sides. The second side finds no
        -- wire any more, and so does a compare of bytes that belong to no key.
        -- The lower side goes to the wire of the earlier key, so that the network does not depend on the
        -- order in which a listing computes the two sides.
        if let (some x, some y) := (wireOf[a]?, wireOf[b]?) then
          let (x, y) := (min x y, max x y)
          out := out.push (x, y)
          wireOf := (wireOf.erase a).erase b
          for (wire, term) in [(x, lows[(a, b)]?), (y, highs[(a, b)]?)] do
            wires := wires.setIfInBounds wire term
            if let some term := term then wireOf := wireOf.insert term wire
  return (out, wires)

/-- The compares in one order for every listing of the network: layer by layer, and by wire. -/
private def layered (count : Nat) (compares : Array Compare) : List Compare := Id.run do
  let mut depth := Array.replicate count 0
  let mut keyed := #[]
  for c in compares do
    let own := max (depth.getD c.1 0) (depth.getD c.2 0) + 1
    depth := (depth.setIfInBounds c.1 own).setIfInBounds c.2 own
    keyed := keyed.push (own, c)
  let sorted := keyed.toList.mergeSort fun a b => a.1 < b.1 || (a.1 == b.1 && a.2.1 ≤ b.2.1)
  return sorted.map Prod.snd

/-- A network by the count of the wires, the count of the wires that take the highest values where the
network selects, the wires that arrive in order, and the compares. -/
structure Key where
  count : Nat
  top : Option Nat := none
  parts : List (List Nat) := []
  compares : List Compare
  deriving BEq, Hashable

/-- The order of the keys and the network behind the terms `answer`. Each wire has the number of the place
in the answer, and the wires that the answer leaves out have the next numbers. -/
def networkBehind (claim : Claim) (table : Table) (answer : List Nat) : List Nat × Key := Id.run do
  let count := claim.count
  let (compares, wires) := networkOf claim table answer
  let mut placeOf : Std.HashMap Nat Nat := ∅
  for (t, k) in answer.zipIdx do placeOf := placeOf.insert t k
  -- The new name of each old wire.
  let mut names := #[]
  let mut next := answer.length
  for term in wires do
    match term.bind (placeOf[·]?) with
    | some k => names := names.push k
    | none =>
      names := names.push next
      next := next + 1
  let mut order := Array.replicate count 0
  for k in [0:count] do order := order.setIfInBounds (names.getD k 0) k
  let compares := layered count (compares.map fun c => (names.getD c.1 0, names.getD c.2 0))
  return (order.toList, { count, top := claim.top, parts := claim.parts.map (·.map (names.getD · 0)), compares })

/-! ### Parts of a network that sort -/

/-- How to prove a network: first the parts that sort, each with the names of the wires in order, and
then the compares that remain. -/
structure Plan where
  key : Key
  parts : List (List Nat × Key)
  rest : List Compare

/-- The wires in the order after the compares, if the compares seem to sort the wires. Three random
orders of the wires show the answer: with `k` ones, the last `k` wires must end with a one. -/
private def orderAfter (count : Nat) (wires : List Nat) (cs : List Compare) : Option (List Nat) := Id.run do
  let size := wires.length
  let mut columns := Array.replicate count 0
  for turn in [0:3] do
    let shuffled := (wires.map fun w => (hash (turn, w), w)).mergeSort fun a b => a.1 ≤ b.1
    for ((_, w), k) in shuffled.zipIdx do
      -- The wire holds a one in each row with more than `k` ones.
      columns := columns.modify w (· ||| (2 ^ (size + 1) - 2 ^ (k + 1)) <<< (turn * (size + 1)))
  let after := compareColumns cs columns
  let counted := (wires.map fun w => (countOnes (after.getD w 0), w)).mergeSort fun a b => a.1 ≤ b.1
  if counted.zipIdx.all fun ((ones, _), k) => ones == 3 * (k + 1) then return some (counted.map Prod.snd) else return none

/-- The parts of at most `limit` wires that the first compares join, and that sort the wires. -/
private def partsUpTo (key : Key) (limit : Nat) : Plan := Id.run do
  let { count, compares, .. } := key
  let mut own := Array.range count
  let mut wires := (Array.range count).map fun w => [w]
  let mut closed := Array.replicate count false
  let mut taken : Array (Option Nat) := #[]
  for c in compares do
    let a := own.getD c.1 0
    let b := own.getD c.2 0
    let size := (wires.getD a []).length + (wires.getD b []).length
    if closed.getD c.1 true || closed.getD c.2 true || (a != b && size > limit) then
      -- A later compare of one of the wires has to wait for the present compare.
      closed := (closed.setIfInBounds c.1 true).setIfInBounds c.2 true
      taken := taken.push none
    else
      if a != b then
        for w in wires.getD b [] do own := own.setIfInBounds w a
        wires := (wires.setIfInBounds a (wires.getD a [] ++ wires.getD b [])).setIfInBounds b []
      taken := taken.push (some c.1)
  -- The compares of each part.
  let mut inside : Array (List Compare) := Array.replicate count []
  for (c, w) in compares.zip taken.toList do
    if let some w := w then inside := inside.modify (own.getD w 0) (c :: ·)
  let mut parts := []
  let mut good := Array.replicate count false
  for a in [0:count] do
    if (wires.getD a []).length ≥ 16 then
      let cs := (inside.getD a []).reverse
      if let some places := orderAfter count (wires.getD a []) cs then
        let names := places.zipIdx.foldl (fun out (w, k) => out.setIfInBounds w k) (Array.replicate count 0)
        let compares := layered places.length (cs.map fun c => (names.getD c.1 0, names.getD c.2 0)).toArray
        parts := (places, { count := places.length, compares }) :: parts
        good := good.setIfInBounds a true
  let rest := (compares.zip taken.toList).filterMap fun (c, w) => match w with
    | some w => if good.getD (own.getD w 0) false then none else some c
    | none => some c
  return { key, parts, rest }

/-- A plan for a network: the largest parts that sort most of the wires. A network with wires that arrive
in order needs no parts, because few rows are possible, and neither does a selection, which forgets most
of the wires. -/
def planOf (key : Key) : Plan := Id.run do
  let mut best : Plan := { key, parts := [], rest := key.compares }
  if !key.parts.isEmpty || key.top.isSome then return best
  let mut most := 0
  for limit in [512, 384, 256, 192, 128, 96, 64, 48, 32] do
    if limit < key.count && 2 * limit ≤ key.count + 64 then
      let plan := partsUpTo key limit
      let covered : Nat := plan.parts.foldl (fun n part => n + part.1.length) 0
      if covered > most then
        best := plan
        most := covered
  return best

/-- The plans of the networks, and of every part of a plan. -/
partial def plansOf (keys : List Key) (known : Std.HashMap Key Plan := ∅) : Std.HashMap Key Plan :=
  match keys with
  | [] => known
  | key :: keys =>
    if known.contains key then plansOf keys known else
    let plan := planOf key
    plansOf (plan.parts.map Prod.snd ++ keys) (known.insert key plan)

/-- Whether a trial shows that the network breaks the promise. The trial runs eight random orders of the wires,
each with every count of ones. A wrong network would otherwise cost all the rows up to the limit. -/
private def refuted (key : Key) : Bool := Id.run do
  let size := key.count
  let turns := 8
  let mut columns := Array.replicate size 0
  for turn in [0:turns] do
    let shuffled := ((List.range size).map fun w => (hash (turn, w), w)).mergeSort fun a b => a.1 ≤ b.1
    for ((_, w), k) in shuffled.zipIdx do
      -- The wire holds a one in each row with more than `k` ones.
      columns := columns.modify w (· ||| (2 ^ (size + 1) - 2 ^ (k + 1)) <<< (turn * (size + 1)))
  let after := compareColumns key.compares columns
  let within_ (low high : Nat) : Bool := low ||| high == high
  match key.top with
  | none => return !(List.range (size - 1)).all fun w => within_ (after.getD w 0) (after.getD (w + 1) 0)
  | some k =>
    let least := (after.extract 0 k).foldl (· &&& ·) (2 ^ (turns * (size + 1)) - 1)
    return !within_ ((after.extract k size).foldl (· ||| ·) 0) least

/-- Proves a network from the networks of `known`. -/
def Plan.prove (plan : Plan) (known : Std.HashMap Key Sorter) : Option Sorter := do
  let { count, top, parts := arrive, compares } := plan.key
  if arrive.isEmpty && refuted plan.key then none
  let start := starts count arrive
  let parts := plan.parts.filterMap fun (places, key) => known[key]?.map fun sorter => Block.sort sorter places
  if parts.length = plan.parts.length then
    if let some groups := runBlocks start parts then
      return ← sorterOf count top arrive (parts ++ schedule groups plan.rest count top)
  sorterOf count top arrive (schedule start compares count top)

/-- Works on every item, on several cores. -/
def inParallel (items : List α) (work : α → β) : List β := (items.map fun item => Task.spawn fun _ => work item).map Task.get

/-- Proves every network that sorts, and each part once: the small networks first. -/
def proveAll (keys : List Key) : Std.HashMap Key Sorter := Id.run do
  let plans := (plansOf keys).toList.map Prod.snd
  let mut known := ∅
  for count in (plans.map (·.key.count)).eraseDups.mergeSort do
    let table := known
    for (key, sorter) in inParallel (plans.filter (·.key.count == count)) fun plan => (plan.key, plan.prove table) do
      if let some sorter := sorter then known := known.insert key sorter
  return known

/-! ### The loop of a function for many arrays -/

/-- The line where a run up to the line `stop` ends without an answer. -/
def stuckAt (machine : Kind SByte Table) (program : Program) (stop : Nat) : Nat → Nat → Units SByte → Table → Nat
  | 0, at_, _, _ => at_
  | fuel + 1, at_, units, table =>
    if at_ = stop then at_ else match machine.step program at_ units table with
    | some (some next, units, table) => stuckAt machine program stop fuel next units table
    | _ => at_

/-- What the loop finds at the start of every turn, and the units and the terms at the end of one turn.
`size` is the count of the lines. The number of the turn starts at zero and rises by one. A register that starts
at zero and rises by a stride holds an offset. A byte that changes in another way gets no meaning. -/
def loopPlan (claim : LoopClaim) (program : Program) (size : Nat) : Except String (LoopPlan × Units SByte × Table) := do
  let machine := symbolic claim.visits
  let (first, last) ← match (List.range size).filter fun at_ => (program.compares at_).isSome with
    | [first, last] => pure (first, last)
    | found => .error s!"{found.length} compares with a jump"
  let some (turn, count, flag, yes, _) := program.compares first | .error "no compare"
  let some (before, _) := machine.run program (some first) (size + 1) 0 (claim.still claim.one.units) claim.one.table | .error s!"the lines before the loop have no meaning at the instruction {stuckAt machine program first (size + 1) 0 (claim.still claim.one.units) claim.one.table}"
  let put (units : Units SByte) (spot : Spot) (bytes : List SByte) : Units SByte := (units.writes spot bytes).getD units
  let loopBytes (amount : Amount) (factor : Nat) : List SByte := (List.range 8).map (.loop amount factor ·)
  let mut head := before.mapIdx fun unit bytes => if claim.visited unit then claim.one.units.getD unit #[] else bytes
  head := put (put (put head turn (loopBytes (.turn false) 1)) count (loopBytes .count 1)) flag (List.replicate 3 .unknown)
  for at_ in [first:last] do
    if let some { effects := (target, .word .add own (.at_ step)) :: _, .. } := program.action at_ [] [] then
      if target = own && before.reads own 8 == some (List.replicate 8 (.known (.num 0))) then
        if let some (.loop (.stride array) factor) := symbolicWord before step then head := put head target (loopBytes (.offset array false) factor)
  for _ in [0:4] do
    let some (after, table) := machine.run program (some last) (size + 1) yes head claim.one.table | .error s!"a turn has no meaning at the instruction {stuckAt machine program last (size + 1) yes head claim.one.table}"
    -- The bytes that a turn finds as the turn before found them.
    let next := head.mapIdx fun unit bytes =>
      if claim.visited unit then bytes else
      let start := before.getD unit #[]
      let stop := after.getD unit #[]
      bytes.mapIdx fun i byte =>
        if claim.follows true byte (start.getD i .unknown) && claim.follows false byte (stop.getD i .unknown) then byte else .unknown
    if next == head then return ({ first, last, head }, after, table)
    head := next
  .error "the start of a turn changes with every turn"

end Sortnet
