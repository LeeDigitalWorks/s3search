--------------------------- MODULE FilteredRouting ---------------------------
EXTENDS Naturals, FiniteSets
CONSTANT UnsafeSummary
Keys == 1..3
Clusters == 1..2
Cluster(k) == IF k = 3 THEN 2 ELSE 1

\* Base is the set of matching checkpoint keys. Changed suppresses all old
\* versions of those keys, and Tail contains the matching live WAL upserts.
VARIABLES base, changed, tail, summary, selected
vars == <<base, changed, tail, summary, selected>>
Required == {Cluster(k) : k \in base}
Init ==
    /\ base \in SUBSET Keys
    /\ changed \in SUBSET Keys
    /\ tail \in SUBSET changed
    /\ summary \in SUBSET Clusters
    /\ (UnsafeSummary \/ Required \subseteq summary)
    /\ selected = FALSE
Route == /\ ~selected /\ selected' = TRUE
         /\ UNCHANGED <<base, changed, tail, summary>>
Spec == Init /\ [][Route]_vars
Oracle == (base \ changed) \cup tail
CandidateClusters == IF Cardinality(summary) <= 1 THEN summary ELSE Clusters
Candidates == {k \in base \ changed : Cluster(k) \in CandidateClusters} \cup tail
MatchesExact == ~selected \/ Candidates = Oracle
=============================================================================
