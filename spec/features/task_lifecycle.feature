Feature: Idempotent task lifecycle
  The system must preserve a single auditable logical task despite retries and failures.

  Scenario: Equivalent task submission is deduplicated
    Given a valid bounded task specification
    When it is submitted twice with equivalent canonical content
    Then the ledger contains one logical task
    And both callers receive that task identifier

  Scenario: A stale worker cannot submit a result
    Given a worker lease that has expired
    When the worker submits a run using that lease token
    Then the run is rejected
    And no claim is promoted

  Scenario: Lost acknowledgement does not double-count completed work
    Given a worker has durably submitted a valid run
    And its acknowledgement is lost
    When the task is retried
    Then the ledger preserves one logical task
    And every execution attempt remains individually traceable
