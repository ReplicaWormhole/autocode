# Bounded protocol-model check

`dcss check-protocol --tasks 3` exhaustively explores the abstract task lifecycle
for up to three independent tasks. Its state contains task phase, per-task active
lease count, submitted-run count, and claim presence. It checks:

- no task ever has more than one active lease;
- lease records agree with the task phase;
- a submitted or terminal task has exactly one run;
- a queued or leased task has no run;
- a claim exists only after the exact verified phase.

This is an executable finite-state model of the protocol, not a proof of the
Python/SQLite implementation. The production ledger is separately covered by
stateful differential tests, integration tests, artifact audits, and live runs.
Docker, provider behavior, clocks, and crashes are outside this model.
