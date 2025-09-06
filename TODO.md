**TL;DR:** Stage-0 is genuinely green; now fix two metric oddities (DNMR=1.0, 3.8 ms latency), turn off dev bypass for prod, and run a 12 h 5% canary with evidence floors across **all** φ/ψ/D slices before enabling the scheduler.

**Read the numbers with skepticism:**
“dnmr\_rate=1.0” means every commit sat within ε of zero margin—unlikely. This usually happens when (a) ε is too large, (b) you’re computing over **episodes** not **commit decisions**, or (c) margins defaulted to 0 when missing. Compute DNMR as
`DNMR(ε) = #(decisions with 0 ≤ margin < ε) / #(decisions)` with ε≈0.02 and only on **commit** events. Likewise, 3.8 ms looks like aggregator wall-time, not solver p95; report latency as **episode p95** from `run.json` (`t_commit − t_start`) and keep the aggregator timing as a separate ops metric. Quick sanity: for each episode, assert `has(margin) ∧ has(rank_stable)`; drop from DNMR if absent rather than zero-fill.

**Progression to Stage-1 (5% canary, 12 h):**
Keep θ frozen. Gates: (i) **freshness ≤ 10 min**, (ii) **per-slice n ≥ 50** across the **major φ/ψ/D slices** (not just one), (iii) **dominance=0**, **ECE ≤ 0.025**, **p95 latency ≤ 750 ms**, (iv) **LCB(ΔU) ≥ 0**, and (v) **no ↑ in struggle mass** by slice. Also check **Kendall τ(D, p95-latency) ≥ 0.6** per family to confirm your difficulty calibration survives live emission. Only after two green windows do we re-enable the scheduler (radius ≈1.5%/knob, ≤1 accept/12 h).

**Hygiene before you scale:**
Flip `LOGOS_BYPASS_AUDIT_DEV_MODE=0` on production jobs (keep it only for local dev). In the binding witness, include `{impl_resolved, config_sha, wheel_sha, image_sha}` and have CI hard-fail on any mismatch. Keep de-dup on `(episode_id, sha)`, and treat missing required fields as **invalid** (not zeros). Keep “No Data” sacred: if a slice hasn’t hit `n ≥ 50`, report **InsufficientEvidence** and skip metrics.

**Fast way to fill slices (no cloud, just runs):**
Kick a short emission that actually spans slices: e.g., ARC curated + two PS-Hard families at rungs D1/D2 with different ψ disruptions. That typically yields 3–6 active slices quickly, and the collector will flip from 1 complete slice to many. When those hit the evidence floor and the gates stay green, proceed to the 50%/scheduler-on stage.
