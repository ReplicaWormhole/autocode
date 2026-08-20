Feature: Evidence-gated promotion
  Only a verifier with complete immutable provenance may support a scientific claim.

  Scenario: A worker success message is not a verified result
    Given a worker reports success with a candidate artifact
    When no verifier has accepted the pinned artifact
    Then the candidate is recorded at most as exploratory or witnessed
    And no verified claim exists

  Scenario: Exact replayable verification promotes a claim
    Given a submitted run with pinned inputs and artifacts
    And an exact replayable verifier succeeds
    When promotion policy accepts its verification tier
    Then a claim links to the exact verification and all its provenance

  Scenario: Supersession preserves history
    Given a verified claim is found to have an incorrect scope statement
    When a corrected claim is issued
    Then the old claim remains readable
    And the corrected claim records why it supersedes the old claim
