# System Invariants (Non-negotiables)

This document defines the core invariants that must hold throughout the Constrained S-Expression Agent system.

## Core Boundaries

* **Planner boundary:** LRM is the sole planner. Encoder/Decoder (E/D) and oracles are stateless translators/functions. All belief updates happen inside LRM.
* **IR-only cognition:** Reasoning lives in Lisp S-expressions; integers are the only primitive.
* **Budgets enforced at runtime:** cost ledger blocks over-spend *before* decode.
* **Monotonicity = Bayesian dominance:** every epistemic step must tighten posteriors on goal-relevant functionals (fast Blackwell checks).
* **Hermeticity:** pinned seeds, container digests, signed boot transcript.
* **Gradients:** planner grads stop at the LRM boundary (`stop_gradient` on E/D outputs).

## Enforcement

These invariants are enforced through:
1. Runtime validators that reject invalid operations
2. CI gates that block deployment if violated
3. Contract tests that verify boundary conditions
4. Property-based tests that check mathematical correctness

## Validation Rules

1. **IR Grammar:** All expressions must parse as valid S-expressions with correct typing
2. **Budget Constraints:** No action may proceed if it would exceed available budget
3. **Dominance:** All epistemic actions must improve posterior precision (Blackwell dominance)
4. **Gradient Isolation:** E/D parameters must remain frozen during LRM training
5. **Deterministic Execution:** Same seed must produce identical results
6. **Cost Accounting:** All operations must be properly accounted in the cost ledger