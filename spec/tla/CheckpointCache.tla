------------------------- MODULE CheckpointCache -------------------------
EXTENDS Naturals, FiniteSets
CONSTANT UnsafeReuse
VARIABLES current, pin, cached, loaded, present
vars == <<current, pin, cached, loaded, present>>

Cuts == 1..2
Init ==
    /\ current = 1
    /\ pin = 0
    /\ cached = 0
    /\ loaded = 0
    /\ present = Cuts

Publish ==
    /\ current = 1
    /\ current' = 2
    /\ UNCHANGED <<pin, cached, loaded, present>>

Acquire ==
    /\ pin = 0
    /\ pin' = current
    /\ loaded' = 0
    /\ UNCHANGED <<current, cached, present>>

Load ==
    /\ pin # 0
    /\ loaded = 0
    /\ pin \in present
    /\ cached' = pin
    /\ loaded' = pin
    /\ UNCHANGED <<current, pin, present>>

Hit ==
    /\ pin # 0
    /\ loaded = 0
    /\ cached # 0
    /\ (UnsafeReuse \/ cached = pin)
    /\ loaded' = cached
    /\ UNCHANGED <<current, pin, cached, present>>

Evict ==
    /\ cached # 0
    /\ cached' = 0
    /\ UNCHANGED <<current, pin, loaded, present>>

Release ==
    /\ pin # 0
    /\ pin' = 0
    /\ loaded' = 0
    /\ UNCHANGED <<current, cached, present>>

Reclaim ==
    /\ current = 2
    /\ pin # 1
    /\ 1 \in present
    /\ present' = present \ {1}
    /\ UNCHANGED <<current, pin, cached, loaded>>

Next == Publish \/ Acquire \/ Load \/ Hit \/ Evict \/ Release \/ Reclaim
Spec == Init /\ [][Next]_vars

SelectedCheckpoint ==
    loaded = 0 \/ (loaded = pin /\ pin \in present)
=========================================================================
