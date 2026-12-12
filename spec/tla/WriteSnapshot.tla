--------------------------- MODULE WriteSnapshot ---------------------------
EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS Requests, Keys, MaxEpoch, GuardCommit
VARIABLES epoch, prepared, log, acknowledged, checkpoint, pins

vars == <<epoch, prepared, log, acknowledged, checkpoint, pins>>
Empty == [key \in Keys |-> "absent"]
Batches == [key : Keys, value : {"a", "b", "absent"}]
Uploads == [request : Requests, batch : Batches, epoch : 1..MaxEpoch]
States == [Keys -> {"a", "b", "absent"}]
RequestIds(history) == {history[i].request : i \in 1..Len(history)}

ReferenceAt(cursor) ==
    [key \in Keys |->
        LET matching == {i \in 1..cursor : log[i].batch.key = key} IN
        IF matching = {} THEN "absent"
        ELSE LET last == CHOOSE i \in matching : \A j \in matching : j <= i IN
             log[last].batch.value]

RECURSIVE Replay(_, _)
Replay(base, history) ==
    IF Len(history) = 0 THEN base
    ELSE LET batch == Head(history).batch IN
        Replay([base EXCEPT ![batch.key] = batch.value], Tail(history))

Init ==
    /\ epoch = 1
    /\ prepared = {}
    /\ log = <<>>
    /\ acknowledged = {}
    /\ checkpoint = [cursor |-> 0, data |-> Empty]
    /\ pins = {}

Takeover ==
    /\ epoch < MaxEpoch
    /\ epoch' = epoch + 1
    /\ UNCHANGED <<prepared, log, acknowledged, checkpoint, pins>>

Upload ==
    \E upload \in Uploads:
        /\ upload.epoch = epoch
        /\ upload.request \notin RequestIds(log)
        /\ \A prior \in prepared :
              prior.request = upload.request => prior.batch = upload.batch
        /\ prepared' = prepared \cup {upload}
        /\ UNCHANGED <<epoch, log, acknowledged, checkpoint, pins>>

Commit ==
    \E upload \in prepared:
        /\ upload.request \notin RequestIds(log)
        /\ GuardCommit => upload.epoch = epoch
        /\ log' = Append(log, [request |-> upload.request, batch |-> upload.batch,
                                  epoch |-> epoch, committedBy |-> upload.epoch])
        /\ UNCHANGED <<epoch, prepared, acknowledged, checkpoint, pins>>

Acknowledge ==
    \E i \in 1..Len(log):
        /\ acknowledged' = acknowledged \cup {log[i].request}
        /\ UNCHANGED <<epoch, prepared, log, checkpoint, pins>>

BuildCheckpoint ==
    /\ checkpoint' = [cursor |-> Len(log),
                       data |-> Replay(checkpoint.data,
                                        SubSeq(log, checkpoint.cursor + 1, Len(log)))]
    /\ UNCHANGED <<epoch, prepared, log, acknowledged, pins>>

AcquirePin ==
    /\ pins = {}
    /\ pins' = {[cursor |-> Len(log), base |-> checkpoint,
                  tail |-> SubSeq(log, checkpoint.cursor + 1, Len(log))]}
    /\ UNCHANGED <<epoch, prepared, log, acknowledged, checkpoint>>

ReleasePin ==
    /\ pins # {}
    /\ pins' = {}
    /\ UNCHANGED <<epoch, prepared, log, acknowledged, checkpoint>>

Next == Takeover \/ Upload \/ Commit \/ Acknowledge \/ BuildCheckpoint \/ AcquirePin \/ ReleasePin
Spec == Init /\ [][Next]_vars

AcknowledgedIsDurable == acknowledged \subseteq RequestIds(log)
UniqueCommit == Cardinality(RequestIds(log)) = Len(log)
CommitHasUpload == \A i \in 1..Len(log):
    [request |-> log[i].request, batch |-> log[i].batch,
     epoch |-> log[i].committedBy] \in prepared
WriterIsCurrent == \A i \in 1..Len(log): log[i].committedBy = log[i].epoch
CheckpointMatchesHistory ==
    /\ checkpoint.data \in States
    /\ checkpoint.cursor \in 0..Len(log)
    /\ checkpoint.data = ReferenceAt(checkpoint.cursor)
SnapshotMatchesHistory ==
    \A pin \in pins :
        Replay(pin.base.data, pin.tail) = ReferenceAt(pin.cursor)

=============================================================================
