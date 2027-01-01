import SortnetProofs.Parts

/-!
Puts the compares of a network into blocks. Nothing here needs trust: a check of `Sorts.lean` reads
the blocks, and a bad order makes the check slow or makes the check fail, and proves nothing wrong.
-/

namespace Sortnet

/-- The compares that wait, in a queue for each wire. A compare may run when the compare stands first
in the queues of both wires. -/
private structure Waiting where
  compares : Array Compare
  /-- The numbers of the compares of each wire, in order. -/
  queues : Array (Array Nat)
  /-- How many compares of each queue have run. -/
  done : Array Nat

private def Waiting.first (waiting : Waiting) (wire : Nat) : Option Nat :=
  (waiting.queues.getD wire #[])[waiting.done.getD wire 0]?

/-- The first compare of the wire, where the compare may run. -/
private def Waiting.ready (waiting : Waiting) (wire : Nat) : Option (Nat × Compare) := do
  let own ← waiting.first wire
  let c ← waiting.compares[own]?
  if waiting.first c.1 == some own && waiting.first c.2 == some own then some (own, c) else none

private def Waiting.of (cs : List Compare) (n : Nat) : Waiting := Id.run do
  let mut queues := Array.replicate n #[]
  let compares := cs.toArray
  for own in [0:compares.size] do
    let c := compares.getD own (0, 0)
    queues := queues.modify c.1 (·.push own)
    queues := queues.modify c.2 (·.push own)
  return { compares, queues, done := Array.replicate n 0 }

/-- Takes every compare that can run inside the wires `inside`. -/
private partial def Waiting.take (waiting : Waiting) (inside : Array Bool) (wires : List Nat) (out : Array Compare) : Waiting × Array Compare :=
  match wires with
  | [] => (waiting, out)
  | wire :: rest => match waiting.ready wire with
    | some (_, c) =>
      if inside.getD c.1 false && inside.getD c.2 false then
        let done := (waiting.done.modify c.1 (· + 1)).modify c.2 (· + 1)
        Waiting.take { waiting with done } inside (c.1 :: c.2 :: rest) (out.push c)
      else Waiting.take waiting inside rest out
    | none => Waiting.take waiting inside rest out

/-- Whether every compare of the wire has run. -/
private def Waiting.isDone (waiting : Waiting) (wire : Nat) : Bool := (waiting.first wire).isNone

/-- Blocks for `cs` from `groups` on: the join with the fewest rows first, with every compare that
the join makes possible. A selection forgets each wire behind the first `k` after the last compare of the
wire. -/
partial def schedule (groups : List Group) (cs : List Compare) (n : Nat) (top : Option Nat) : List Block :=
  let groupOf := groups.zipIdx.foldl (fun out (g, own) => g.wires.foldl (fun out w => out.setIfInBounds w own) out) (Array.replicate n 0)
  go groups (Waiting.of cs n) groupOf (groups.toArray.map (·.wires)) (groups.toArray.map fun g => g.rows.size) #[]
where
  go (groups : List Group) (waiting : Waiting) (groupOf : Array Nat) (wiresOf : Array (List Nat)) (sizes : Array Nat) (blocks : Array Block) : List Block :=
    let best := Id.run do
      let mut best : Option (Nat × Compare) := none
      for w in [0:n] do
        if let some (_, c) := waiting.ready w then
          if c.1 == w then
            let cost := sizes.getD (groupOf.getD c.1 0) 0 * sizes.getD (groupOf.getD c.2 0) 0
            if best.all (cost < ·.1) then best := some (cost, c)
      if best.isNone then
        -- Every compare has run, so the groups that remain join in any order.
        if let some w := (List.range n).find? fun w => groupOf.getD w 0 != groupOf.getD 0 0 then best := some (0, (0, w))
      return best
    match best with
    | none => blocks.toList
    | some (_, (left, right)) =>
      let a := groupOf.getD left 0
      let b := groupOf.getD right 0
      let wires := if a == b then wiresOf.getD a [] else wiresOf.getD a [] ++ wiresOf.getD b []
      let inside := wires.foldl (fun out w => out.setIfInBounds w true) (Array.replicate n false)
      let (waiting, now) := waiting.take inside wires #[]
      -- The numbers of the wires in the joined group.
      let number := wires.zipIdx.foldl (fun out (w, p) => out.setIfInBounds w p) (Array.replicate n 0)
      let compares := now.toList.map fun c => (number.getD c.1 0, number.getD c.2 0)
      let drop := match top with
        | none => []
        | some k => wires.zipIdx.filterMap fun (w, p) => if k ≤ w && waiting.isDone w then some p else none
      let block := Block.join left right wires compares drop
      match runBlock groups block with
      | some (g :: groups) =>
        let groupOf := wires.foldl (fun out w => out.setIfInBounds w a) groupOf
        let wiresOf := (wiresOf.setIfInBounds b []).setIfInBounds a g.wires
        go (g :: groups) waiting groupOf wiresOf (sizes.setIfInBounds a g.rows.size) (blocks.push block)
      | _ => blocks.toList

end Sortnet
