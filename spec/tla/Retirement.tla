----------------------------- MODULE Retirement -----------------------------
EXTENDS FiniteSets

VARIABLES current, pin, job, hold, tickets, present, released
vars == <<current, pin, job, hold, tickets, present, released>>
Objects == {"old", "new"}
Roots == {current} \cup pin \cup job \cup hold

Init ==
    /\ current = "old"
    /\ pin = {}
    /\ job = {}
    /\ hold = {}
    /\ tickets = {}
    /\ present = Objects
    /\ released = {}

Publish ==
    /\ current = "old"
    /\ "new" \notin tickets
    /\ current' = "new"
    /\ UNCHANGED <<pin, job, hold, tickets, present, released>>

CaptureOrRelease ==
    \/ /\ pin' \in {{}, {current}}
       /\ UNCHANGED <<current, job, hold, tickets, present, released>>
    \/ /\ job' \in {{}, {current}}
       /\ UNCHANGED <<current, pin, hold, tickets, present, released>>
    \/ /\ hold' \in {{}, {current}}
       /\ UNCHANGED <<current, pin, job, tickets, present, released>>

Retire ==
    \E object \in Objects \ (Roots \cup tickets):
        /\ tickets' = tickets \cup {object}
        /\ UNCHANGED <<current, pin, job, hold, present, released>>

ProviderDelete ==
    \E object \in tickets:
        /\ present' = present \ {object}
        /\ UNCHANGED <<current, pin, job, hold, tickets, released>>

Confirm ==
    \E object \in tickets \ (present \cup released):
        /\ released' = released \cup {object}
        /\ UNCHANGED <<current, pin, job, hold, tickets, present>>

Next == Publish \/ CaptureOrRelease \/ Retire \/ ProviderDelete \/ Confirm
Spec == Init /\ [][Next]_vars
RootsRemainReadable == Roots \subseteq present
RetiredObjectsCannotRevive == Roots \cap tickets = {}
ReleaseRequiresDeletion == released \subseteq tickets \ present
=============================================================================
