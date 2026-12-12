------------------------- MODULE SegmentRetention -------------------------
EXTENDS FiniteSets
CONSTANT UnsafeRetire
Generations == {"old", "new"}
Segments == {"base", "old_tail", "new_tail"}
Refs(generation) == IF generation = "old" THEN {"base", "old_tail"}
                    ELSE {"base", "new_tail"}

VARIABLES current, retained, pins, pending, present
vars == <<current, retained, pins, pending, present>>
Reachable(generations) == UNION {Refs(g) : g \in generations}

Init ==
    /\ current = "old"
    /\ retained = {"old"}
    /\ pins = {}
    /\ pending = {}
    /\ present = Segments

Publish ==
    /\ current = "old"
    /\ current' = "new"
    /\ retained' = retained \cup {"new"}
    /\ UNCHANGED <<pins, pending, present>>

PinOrRelease ==
    /\ pins' \in {pins \cup {current}, pins \ {"old"}, pins \ {"new"}}
    /\ UNCHANGED <<current, retained, pending, present>>

Retire ==
    /\ "old" \in retained \ ({current} \cup pins)
    /\ retained' = retained \ {"old"}
    /\ pending' = pending \cup
        (IF UnsafeRetire THEN Refs("old")
         ELSE Refs("old") \ Reachable(retained'))
    /\ UNCHANGED <<current, pins, present>>

Delete ==
    \E segment \in pending \cap present:
        /\ present' = present \ {segment}
        /\ UNCHANGED <<current, retained, pins, pending>>

Next == Publish \/ PinOrRelease \/ Retire \/ Delete
Spec == Init /\ [][Next]_vars
RetainedSegmentsReadable == Reachable(retained) \subseteq present
SharedSegmentsStayOutOfTickets == Reachable(retained) \cap pending = {}
=========================================================================
