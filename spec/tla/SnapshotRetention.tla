------------------------- MODULE SnapshotRetention -------------------------
(***************************************************************************)
(* How long may a reader keep using an old snapshot (manifest generation)? *)
(*                                                                         *)
(* A reader pins the current generation and may read its objects for up   *)
(* to Lifetime ticks (the query deadline, or the TTL of a pagination       *)
(* token that carries the read cut). Compaction publishes a new generation *)
(* and records when the old one was retired. Reclaim deletes a retired     *)
(* generation's objects once Grace ticks have passed by its own clock,     *)
(* which may run up to Skew ticks ahead of the readers' clocks. There is   *)
(* no pin registry: safety comes only from the timing rule.                *)
(***************************************************************************)
EXTENDS Naturals

CONSTANTS Readers, MaxTime, MaxGen, Lifetime, Grace, Skew

VARIABLES now, gen, retiredAt, deleted, pin, pinnedAt, badRead

vars == <<now, gen, retiredAt, deleted, pin, pinnedAt, badRead>>

Gens == 1..MaxGen

Init ==
  /\ now = 0
  /\ gen = 1
  /\ retiredAt = [g \in Gens |-> 0]
  /\ deleted = {}
  /\ pin = [r \in Readers |-> 0]
  /\ pinnedAt = [r \in Readers |-> 0]
  /\ badRead = FALSE

Tick ==
  /\ now < MaxTime
  /\ now' = now + 1
  /\ UNCHANGED <<gen, retiredAt, deleted, pin, pinnedAt, badRead>>

Publish ==
  /\ gen < MaxGen
  /\ gen' = gen + 1
  /\ retiredAt' = [retiredAt EXCEPT ![gen] = now]
  /\ UNCHANGED <<now, deleted, pin, pinnedAt, badRead>>

Reclaim(g) ==
  /\ g < gen /\ g \notin deleted
  /\ now + Skew >= retiredAt[g] + Grace
  /\ deleted' = deleted \cup {g}
  /\ UNCHANGED <<now, gen, retiredAt, pin, pinnedAt, badRead>>

Pin(r) ==
  /\ pin[r] = 0
  /\ pin' = [pin EXCEPT ![r] = gen]
  /\ pinnedAt' = [pinnedAt EXCEPT ![r] = now]
  /\ UNCHANGED <<now, gen, retiredAt, deleted, badRead>>

(* A read within the reader's lifetime; it fails if the objects are gone. *)
Read(r) ==
  /\ pin[r] # 0
  /\ now <= pinnedAt[r] + Lifetime
  /\ badRead' = (badRead \/ pin[r] \in deleted)
  /\ UNCHANGED <<now, gen, retiredAt, deleted, pin, pinnedAt>>

Release(r) ==
  /\ pin[r] # 0
  /\ pin' = [pin EXCEPT ![r] = 0]
  /\ UNCHANGED <<now, gen, retiredAt, deleted, pinnedAt, badRead>>

Next ==
  \/ Tick \/ Publish
  \/ \E g \in Gens : Reclaim(g)
  \/ \E r \in Readers : Pin(r) \/ Read(r) \/ Release(r)

Spec == Init /\ [][Next]_vars

(* No reader ever reads a generation whose objects were deleted. *)
NoReadOfDeleted == ~badRead
=============================================================================
