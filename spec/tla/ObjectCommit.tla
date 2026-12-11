--------------------------- MODULE ObjectCommit ---------------------------
(***************************************************************************)
(* Commit protocol for S3 Vectors on DigitalOcean Spaces (RFC target).     *)
(*                                                                         *)
(* Each WAL slot is an object created with If-None-Match: *, so at most    *)
(* one PUT per slot wins and a PUT to a taken slot is a no-op. A new       *)
(* writer takes over by scanning for the first empty slot and creating a   *)
(* fence record there with a higher epoch. Readers keep a data record only *)
(* if its epoch equals the epoch of the nearest fence below it.            *)
(*                                                                         *)
(* The model covers:                                                       *)
(*  - pipelined appends (several PUTs in flight per writer),               *)
(*  - lost PUT responses (writers read the slot back to learn the result), *)
(*  - a writer that crashes with PUTs still in flight; those PUTs may land *)
(*    much later or never,                                                 *)
(*  - two acknowledgement rules: "eager" acks a slot as soon as the writer *)
(*    reads back its own record; "checked" also requires every earlier     *)
(*    slot of its tenure to have been read back and found not to be a      *)
(*    newer fence.                                                         *)
(***************************************************************************)
EXTENDS Naturals, FiniteSets

CONSTANTS Writers, Crasher, Survivor, MaxSlot, MaxEpoch, Pipeline, AckRule

ASSUME /\ Crasher \in Writers /\ Survivor \in Writers /\ Crasher # Survivor
       /\ AckRule \in {"checked", "eager"}
       /\ Pipeline \in 1..MaxSlot

Slots == 1..MaxSlot
NoObj == [kind |-> "none", epoch |-> 0, by |-> "nobody"]
Fence(e, w) == [kind |-> "fence", epoch |-> e, by |-> w]
Data(e, w) == [kind |-> "data", epoch |-> e, by |-> w]
Max(S) == CHOOSE x \in S : \A y \in S : y <= x

VARIABLES
  wal,        \* wal[s]: object in WAL slot s
  pending,    \* PUTs sent but not yet applied by storage
  nextEpoch,  \* source of unique writer epochs
  role,       \* "idle", "claiming", "owner" or "displaced"
  epoch,      \* epoch of the writer's claim or tenure
  next,       \* next slot the writer will try
  claimAt,    \* slot of the writer's fence PUT while claiming, 0 if none
  start,      \* first data slot of the writer's tenure
  issued,     \* data slots sent and not yet read back
  seen,       \* tenure slots read back and found not to be a fence
  mine,       \* slots confirmed as the writer's own data, not yet acked
  acked,      \* <<writer, slot>> pairs acknowledged to clients
  alive

vars == <<wal, pending, nextEpoch, role, epoch, next, claimAt, start,
          issued, seen, mine, acked, alive>>

Objs == {NoObj} \cup {Fence(e, w) : e \in 1..MaxEpoch, w \in Writers}
                \cup {Data(e, w) : e \in 1..MaxEpoch, w \in Writers}

TypeOK ==
  /\ wal \in [Slots -> Objs]
  /\ pending \subseteq [slot : Slots, obj : Objs]
  /\ role \in [Writers -> {"idle", "claiming", "owner", "displaced"}]
  /\ acked \subseteq Writers \X Slots

Init ==
  /\ wal = [s \in Slots |-> NoObj]
  /\ pending = {}
  /\ nextEpoch = 1
  /\ role = [w \in Writers |-> "idle"]
  /\ epoch = [w \in Writers |-> 0]
  /\ next = [w \in Writers |-> 1]
  /\ claimAt = [w \in Writers |-> 0]
  /\ start = [w \in Writers |-> 0]
  /\ issued = [w \in Writers |-> {}]
  /\ seen = [w \in Writers |-> {}]
  /\ mine = [w \in Writers |-> {}]
  /\ acked = {}
  /\ alive = [w \in Writers |-> TRUE]

InFlight(w, s) == \E p \in pending : p.slot = s /\ p.obj.by = w

(* Storage applies a PUT. If-None-Match: * makes it a no-op on a taken slot. *)
Land(p) ==
  /\ pending' = pending \ {p}
  /\ wal' = IF wal[p.slot] = NoObj THEN [wal EXCEPT ![p.slot] = p.obj] ELSE wal
  /\ UNCHANGED <<nextEpoch, role, epoch, next, claimAt, start, issued, seen,
                 mine, acked, alive>>

StartClaim(w) ==
  /\ alive[w] /\ role[w] \in {"idle", "displaced"} /\ nextEpoch <= MaxEpoch
  /\ role' = [role EXCEPT ![w] = "claiming"]
  /\ epoch' = [epoch EXCEPT ![w] = nextEpoch]
  /\ nextEpoch' = nextEpoch + 1
  /\ next' = [next EXCEPT ![w] = 1]
  /\ claimAt' = [claimAt EXCEPT ![w] = 0]
  /\ issued' = [issued EXCEPT ![w] = {}]
  /\ seen' = [seen EXCEPT ![w] = {}]
  /\ mine' = [mine EXCEPT ![w] = {}]
  /\ UNCHANGED <<wal, pending, start, acked, alive>>

(* Scan for the first empty slot and try to create a fence there. Seeing a *)
(* fence with a higher epoch means this claim is stale, so give up.        *)
ClaimTry(w) ==
  /\ alive[w] /\ role[w] = "claiming" /\ claimAt[w] = 0 /\ next[w] <= MaxSlot
  /\ LET s == next[w] IN
       IF wal[s].kind = "fence" /\ wal[s].epoch > epoch[w]
         THEN /\ role' = [role EXCEPT ![w] = "displaced"]
              /\ UNCHANGED <<pending, next, claimAt>>
       ELSE IF wal[s] # NoObj
         THEN /\ next' = [next EXCEPT ![w] = s + 1]
              /\ UNCHANGED <<pending, claimAt, role>>
       ELSE /\ pending' = pending \cup {[slot |-> s, obj |-> Fence(epoch[w], w)]}
            /\ claimAt' = [claimAt EXCEPT ![w] = s]
            /\ UNCHANGED <<next, role>>
  /\ UNCHANGED <<wal, nextEpoch, epoch, start, issued, seen, mine, acked, alive>>

(* Read the fence slot back once the PUT has been applied. *)
ClaimResolve(w) ==
  /\ alive[w] /\ role[w] = "claiming" /\ claimAt[w] # 0
  /\ ~InFlight(w, claimAt[w])
  /\ LET s == claimAt[w] IN
       IF wal[s] = Fence(epoch[w], w)
         THEN /\ role' = [role EXCEPT ![w] = "owner"]
              /\ start' = [start EXCEPT ![w] = s + 1]
              /\ next' = [next EXCEPT ![w] = s + 1]
       ELSE IF wal[s].kind = "fence" /\ wal[s].epoch > epoch[w]
         THEN /\ role' = [role EXCEPT ![w] = "displaced"]
              /\ UNCHANGED <<start, next>>
       ELSE /\ next' = [next EXCEPT ![w] = s + 1]
            /\ UNCHANGED <<role, start>>
  /\ claimAt' = [claimAt EXCEPT ![w] = 0]
  /\ UNCHANGED <<wal, pending, nextEpoch, epoch, issued, seen, mine, acked, alive>>

Append(w) ==
  /\ alive[w] /\ role[w] = "owner" /\ next[w] <= MaxSlot
  /\ Cardinality(issued[w]) < Pipeline
  /\ pending' = pending \cup {[slot |-> next[w], obj |-> Data(epoch[w], w)]}
  /\ issued' = [issued EXCEPT ![w] = @ \cup {next[w]}]
  /\ next' = [next EXCEPT ![w] = @ + 1]
  /\ UNCHANGED <<wal, nextEpoch, role, epoch, claimAt, start, seen, mine,
                 acked, alive>>

(* Read a data slot back once the PUT has been applied. *)
Resolve(w, s) ==
  /\ alive[w] /\ role[w] = "owner" /\ s \in issued[w] /\ ~InFlight(w, s)
  /\ IF wal[s].kind = "fence"
       THEN (* A newer writer fenced this slot. Stop; nothing unacked is acked. *)
            /\ role' = [role EXCEPT ![w] = "displaced"]
            /\ issued' = [issued EXCEPT ![w] = {}]
            /\ mine' = [mine EXCEPT ![w] = {}]
            /\ UNCHANGED seen
       ELSE /\ issued' = [issued EXCEPT ![w] = @ \ {s}]
            /\ seen' = [seen EXCEPT ![w] = @ \cup {s}]
            /\ mine' = IF wal[s] = Data(epoch[w], w)
                         THEN [mine EXCEPT ![w] = @ \cup {s}]
                         ELSE mine  (* lost the slot to a straggler: client retries *)
            /\ UNCHANGED role
  /\ UNCHANGED <<wal, pending, nextEpoch, epoch, next, claimAt, start, acked, alive>>

Ack(w, s) ==
  /\ alive[w] /\ role[w] = "owner" /\ s \in mine[w]
  /\ \/ AckRule = "eager"
     \/ \A t \in start[w]..s : t \in seen[w]
  /\ acked' = acked \cup {<<w, s>>}
  /\ mine' = [mine EXCEPT ![w] = @ \ {s}]
  /\ UNCHANGED <<wal, pending, nextEpoch, role, epoch, next, claimAt, start,
                 issued, seen, alive>>

Crash(w) ==
  /\ w = Crasher /\ alive[w]
  /\ alive' = [alive EXCEPT ![w] = FALSE]
  /\ UNCHANGED <<wal, pending, nextEpoch, role, epoch, next, claimAt, start,
                 issued, seen, mine, acked>>

WriterStep(w) ==
  \/ StartClaim(w) \/ ClaimTry(w) \/ ClaimResolve(w) \/ Append(w)
  \/ \E s \in Slots : Resolve(w, s) \/ Ack(w, s)

Next ==
  \/ \E p \in pending : Land(p)
  \/ \E w \in Writers : WriterStep(w) \/ Crash(w)

SurvivorLands == \E p \in pending : p.obj.by = Survivor /\ Land(p)

(* The crashed writer's PUTs get no fairness: they may land late or never. *)
Spec == Init /\ [][Next]_vars /\ WF_vars(WriterStep(Survivor)) /\ WF_vars(SurvivorLands)

---------------------------------------------------------------------------
NearestFenceEpoch(s) ==
  LET fs == {t \in 1..(s - 1) : wal[t].kind = "fence"}
  IN IF fs = {} THEN 0 ELSE wal[Max(fs)].epoch

Visible(s) == wal[s].kind = "data" /\ wal[s].epoch = NearestFenceEpoch(s)

(* Every acknowledged write is in the WAL and visible to readers. *)
AckedVisible ==
  \A a \in acked : wal[a[2]].kind = "data" /\ wal[a[2]].by = a[1] /\ Visible(a[2])

(* Fence epochs increase with slot number, so the nearest fence is the newest. *)
FencesMonotonic ==
  \A s, t \in Slots :
    (s < t /\ wal[s].kind = "fence" /\ wal[t].kind = "fence") => wal[s].epoch < wal[t].epoch

(* An upload left in flight by a crashed writer never blocks the next writer. *)
OutOfBounds ==
  \/ next[Survivor] > MaxSlot
  \/ (nextEpoch > MaxEpoch /\ role[Survivor] \in {"idle", "displaced"})

Progress == (~alive[Crasher]) ~> ((\E s \in Slots : <<Survivor, s>> \in acked) \/ OutOfBounds)
=============================================================================
