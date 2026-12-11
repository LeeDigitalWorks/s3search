----------------------------- MODULE ExactPruning ---------------------------
EXTENDS Naturals, FiniteSets

CONSTANT SkipEqual
VARIABLES current, pinned, filtered, remaining, hits, phase
vars == <<current, pinned, filtered, remaining, hits, phase>>

Keys == 1..5
Blocks == {{1, 2}, {3, 4}, {5}}
K == 2
Live(s) == IF s = 0 THEN Keys ELSE Keys \ {4}
Eligible(s, useFilter) == IF useFilter THEN Live(s) \ {2} ELSE Live(s)
Distance(s, key) ==
    CASE key = 1 /\ s = 1 -> 3
      [] key = 2 -> 2
      [] key = 5 -> 4
      [] OTHER -> 1

Better(s, a, b) ==
    \/ Distance(s, a) < Distance(s, b)
    \/ /\ Distance(s, a) = Distance(s, b)
       /\ a < b

Top(s, candidates) ==
    {key \in candidates :
        Cardinality({other \in candidates : Better(s, other, key)}) < K}

\* Integer bounds stand in for authenticated geometric bounds.
Bound(block) == IF block = {5} THEN 4 ELSE 1

Init ==
    /\ current = 0
    /\ pinned = 0
    /\ filtered = FALSE
    /\ remaining = {}
    /\ hits = {}
    /\ phase = "idle"

Advance ==
    /\ current = 0
    /\ current' = 1
    /\ UNCHANGED <<pinned, filtered, remaining, hits, phase>>

Start ==
    /\ phase = "idle"
    /\ pinned' = current
    /\ filtered' \in BOOLEAN
    /\ remaining' = Blocks
    /\ hits' = {}
    /\ phase' = "scanning"
    /\ UNCHANGED current

CanSkip(block) ==
    /\ Cardinality(hits) = K
    /\ \A hit \in hits :
        IF SkipEqual THEN Bound(block) >= Distance(pinned, hit)
                     ELSE Bound(block) > Distance(pinned, hit)

Visit ==
    /\ phase = "scanning"
    /\ \E block \in remaining :
        /\ remaining' = remaining \ {block}
        /\ hits' = IF CanSkip(block)
                   THEN hits
                   ELSE Top(pinned, hits \cup (block \cap Eligible(pinned, filtered)))
    /\ UNCHANGED <<current, pinned, filtered, phase>>

Finish ==
    /\ phase = "scanning"
    /\ remaining = {}
    /\ phase' = "done"
    /\ UNCHANGED <<current, pinned, filtered, remaining, hits>>

Next == Advance \/ Start \/ Visit \/ Finish
Spec == Init /\ [][Next]_vars

SoundBlockBounds ==
    \A block \in Blocks :
        \A key \in block \cap Live(pinned) : Bound(block) <= Distance(pinned, key)

ResultMatchesOracle ==
    phase = "done" => hits = Top(pinned, Eligible(pinned, filtered))
=============================================================================
