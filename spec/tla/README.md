# TLA+ Protocol Models

These TLA+ specifications model the bounded safety invariants of the V1 object-store protocol: create-only WAL slots, writer takeover fencing, read-back visibility prior to pipelined acks, time-bounded snapshot retention, exact tie-preserving top-k pruning, filtered routing overlays, and shared segment reclamation.

## Run TLC

Set `TLC_JAVA` to a Java 21 executable and `TLC_JAR` to `tla2tools.jar`. From the repository root:

```sh
states_dir="$(mktemp -d)"
timeout 150s "$TLC_JAVA" -Xmx2g \
  -cp "$TLC_JAR" tlc2.TLC -workers 1 \
  -metadir "$states_dir" -config spec/tla/ObjectCommit.cfg \
  spec/tla/ObjectCommit.tla
rm -rf "$states_dir"
```

Always inspect negative-control configurations (`WrongCut`, `NoFence`, `ShortGrace`, `SkipEqual`, `MissingTerm`, `NoSharingCheck`, `EagerPipelined`) to verify TLC detects the expected invariant violation.

## Protocol & Safety Modules

| Module | Passing Configuration(s) | Invariant Checked | Negative Control (Expected Violation) |
| --- | --- | --- | --- |
| [ObjectCommit](ObjectCommit.tla) | `ObjectCommit`, `ObjectCommitEagerSerial` | Acknowledged visibility and writer fence ordering | `ObjectCommitEagerPipelined` violates `AckedVisible` |
| [SnapshotRetention](SnapshotRetention.tla) | `SnapshotRetention` (grace 5, lifetime 3, skew 1) | Active readers never observe reclaimed objects | `SnapshotRetentionShortGrace` violates `NoReadOfDeleted` |
| [WriteSnapshot](WriteSnapshot.tla) | `WriteSnapshot` | Fenced writers and checkpoint + WAL replay equivalence | `WriteSnapshotNoFence` violates `WriterIsCurrent` |
| [Retirement](Retirement.tla) | `Retirement` | Reachable objects survive and retired objects never revive | - |
| [CheckpointCache](CheckpointCache.tla) | `CheckpointCache` | Cache hit serves the selected generation | `CheckpointCacheWrongCut` violates `SelectedCheckpoint` |
| [ExactPruning](ExactPruning.tla) | `ExactPruning` | Exact top-k matches exhaustive oracle | `ExactPruningSkipEqual` violates `ResultMatchesOracle` |
| [FilteredRouting](FilteredRouting.tla) | `FilteredRouting` | Conservative summaries + WAL overlay preserve candidates | `FilteredRoutingMissingTerm` violates `MatchesExact` |
| [SegmentRetention](SegmentRetention.tla) | `SegmentRetention` | Shared segments stay protected across generations | `SegmentRetentionNoSharingCheck` violates `SharedSegmentsStayOutOfTickets` |
