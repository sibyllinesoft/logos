**TL;DR:** Treat this as a real A1 defect, not a harness glitch. Run a targeted forensic replay to locate the **decision-critical ref set**, then ship a P1 “**Decision Invariance Gate**” (pre-commit proof-by-expansion for top-K actions) and relax the ramp cap to 2 expansions. Re-canary only after the offending pattern passes invariance with **dominance=0**.

**Idea.** A positive dominance margin (0.0254) under conservative ramp + witness checks implies the action was committed on a belief that wasn’t decision-invariant under expansion. The likely culprits are: (i) **expand\_cap=1** blocked a second needed ref, (ii) **instability threshold δ** was too lax for the first steps of A1, (iii) a structurally brittle summary (even extractive) garbled a Q-critical feature. We don’t need a new theory; we need to force decisions to be **invariant under expansion** at commit time.

**Mechanism.** Add a **Decision Invariance Gate** right before commit:

* For the current candidate set $A$, compute Q on the **decision snapshot**; identify the union of touched refs $\mathcal{R}_A$.
* Rank refs by a cheap **sensitivity proxy** (e.g., absolute Q-delta from a cached single-ref expansion or gradient surrogate); iteratively expand the highest-impact ref until (a) **no rank flips** among top-K actions (K=3), or (b) expansion budget hit.
* If budget hit and rank still unstable → **fail decision**: either switch to the baseline A0 policy for that step or request an epistemic action (safe expand) before acting.
* During the conservative ramp, set **expand\_cap=2**, **K=3**, and **δ stricter** (lower threshold for instability) to front-load safety.

*Pseudocode (annotated):*

```pseudo
begin_decision()  # snapshot already implemented (P0)
A = candidate_actions()
Q_c = score(A, belief_snapshot)                 # collapsed belief
R = touched_refs(A)
while not rank_stable(Q_c, topK=3) and budget<cap:
    r* = argmax_r in R sensitivity_proxy(r)     # VOI or cached 1-step expand delta
    expand(r*); budget += 1
    Q_e = score(A, belief_snapshot with expanded r*)
    if rank_stable(Q_e, topK=3): break
    Q_c = Q_e
if not rank_stable(Q_c, topK=3):
    route_to_baseline_or_epistemic()            # safe fallback
verify_garbling_witnesses(); commit_decision()
```

**Trade-offs.** You’ll pay extra ΔM and a few ms on the ramp; that’s acceptable. The gate’s **top-K** check contains cost while targeting exactly the failure mode (rank flips among plausible choices). If this triggers often, that’s a valuable signal: δ is too high or summaries are too lossy for early steps. You can ratchet δ upward and return cap to 1 **after** the first 10 minutes if the forced-expand rate settles below your L32 p95.

**Next steps (do now).**

1. **Autopsy the captured episode** `violation_dominance_...765498.json`:

   * Print `{game, φ, candidate_actions, Q_collapsed, Q_expanded, refs_touched, refs_expanded, calib_map_ids, witness_map_sha}`.
   * Greedy minimal-hitting-set: find the smallest ref subset whose expansion restores rank stability for top-3; record size (expect 2).
   * If any calibrator mismatch shows up, treat as bug; otherwise classify as “insufficient expansion budget.”
2. **Patch & test:**

   * Implement the Decision Invariance Gate; set `expand_cap=2`, `topK=3`, and tighter δ **only during conservative ramp**.
   * Unit tests: (a) synthetic rank-flip case requires 2 expansions → passes; (b) one-ref case still passes with cap=1; (c) fallback to baseline path when cap exhausted and rank unstable.
3. **Dry-run replay:** Re-run the failing window under the new gate; require **dominance=0** and `rank_stable=true` with ≤2 expansions.
4. **Re-canary V2.1:** Same protocol (A0 vs A1, ABBA, conservative ramp). Promotion bar unchanged: dominance=0, SLOs clean, **LCB(ΔÛ\_CUPED) ≥ +5%** on baseline slice.

If you want, I’ll sketch the greedy minimal-hitting-set routine and the `rank_stable()` predicate (tie-break rules, ε-insensitivity) so you can drop them into your planner tests and the replay tool.
