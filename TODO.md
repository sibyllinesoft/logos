**TL;DR:** Freeze prize config; finish the ε=0.20 canary with θ frozen; then add **one new domain at a time** in a clean ladder: (1) Graph-Go PD (perfect→masked), (2) Dist-Est (finite posteriors → sequential HMM), (3) GraphOpt (rewrite/e-graph), (4) Poker oracle microdose. At each rung use the desirable-difficulty scheduler, keep dominance/ECE/latency gates, and promote only on **ΔU LCB ≥ 0**, **struggle-mass↓**, and **ARC transfer lift**.

---

### Assumptions

* Your desirable-difficulty scheduler is live at ε=0.20 with θ **frozen** (one θ accept/12 h remains disabled until Stage-2).
* Prize track remains **ε=0** (no new domains) and runs nightly rehearsal; seeds/SHAs locked; no network.
* Evidence floors enforced (per-slice n≥50; freshness ≤10 min); DNMR computed on **commit decisions** only.

---

### Stage 0 — Seal the baseline (now → green)

**Goal:** Finish the 12 h 5% canary with the scheduler; make attribution airtight.
**Action:** Keep θ frozen; fix DNMR/latency metrics as discussed; dev-bypass **off** in prod.
**Gates:** dominance=0; ECE≤0.025; p95≤750 ms; τ(D, p95-latency)≥0.6/family; **LCB(ΔU)≥0**; **no ↑ struggle-mass**.
**Deliverables:** “Scheduler v1” promo note; binding witness; A/A drift plots.

---

### Stage 1 — Graph-Go PD (no-talk), perfect info → masked

**Why first:** Closest to ARC grid reasoning; smoothest difficulty ladder; cheap to certify; immediate transfer value.
**Mix:** Start ε\_PD=0.05 (research only).
**Rung D0 (perfect info):** N=9, T=40, κ\_N=0.2, κ\_D=0.6, λ=0.2; stationary partner (AD/TFT).
**Rung D1 (harder):** Opportunist(τ), higher κ\_D; still perfect info.
**Rung D2 (masked):** one-ply mask window (w=1), informative mask (ρ₁≫ρ₀).
**Action:** Implement local-flip resolver that converts **adjacent neutrals + adjacent opponent defects** (no chains). Log exposure/trap-risk.
**Gates to promote to ε\_PD=0.10:** ΔU LCB≥0 vs sampler; **struggle-mass↓** in PD slices; τ(D, p95-latency)≥0.6; robustness slope (ΔU vs w) ≥ 0 up to D2; SLOs green.
**ARC relevance check:** Compute transfer uplift to ARC curated+OOD (GGV LCB>0); if negative, cap ε\_PD and tune κ\_D/partner mix.

---

### Stage 2 — Dist-Est (finite posteriors), static → sequential

**Why second:** Teaches calibrated discrete beliefs you’ll need for masked PD and talk later; orthogonal to graph rewrites.
**Mix:** ε\_DE=0.05.
**Rung D0:** Single-shot categorical: draw H over {types}, reveal noisy features; agent outputs pmf; score = proper log score + calibration bonus.
**Rung D1:** Sequential HMM (SPRT): agent chooses **probe**/commit; pay probe cost; target bits-to-threshold.
**Rung D2:** Action-conditioned emissions; mild non-stationarity.
**Gates to ε\_DE=0.10:** ECE↓; Deception/Type-ID AUC≥0.8; ΔU LCB≥0; no PD regressions when co-trained.
**ARC relevance:** Show ΔU transfer to ARC decoy rejection and VOI quality (CUPED).

---

### Stage 3 — Graph-Go PD (masked+partners), robustness sweep

**Goal:** Prove robustness under uncertainty and smarter partners without chaos.
**Action:** Increase mask window to w=2; add WSLS + regime-switching partners; keep κ\_D moderate; still **no chain scans**.
**Gates:** Robustness slope ≥0 (ΔU vs w up to 2); type-posterior AUC↑; SLOs; ARC transfer non-negative.

---

### Stage 4 — GraphOpt v0 (rewrite game), shallow → compositional

**Why now:** Requires proofs/e-graphs; keep separate from belief track to avoid interference.
**Mix:** ε\_GO=0.05.
**Rung D0:** Typed rules with single-iso matches; cost = op-count; per-move certificates.
**Rung D1:** Overlapping isos; guards (units/shapes) discharged by SMT; extraction by A\*/ILP.
**Rung D2:** Multi-step compositions (assoc+commute+factor); decoy rules.
**Gates to ε\_GO=0.10:** Cost-drop/min↑ with LCB≥0; proof coverage≥95%; dominance=0/ECE/p95 OK; **no ARC regressions**.
**ARC relevance:** Evaluate transfer to ARC “composition” families (GGV LCB>0). If positive, allow ε\_GO to 0.15.

---

### Stage 5 — θ trust-region back on (slow, safe)

**Goal:** Let search/CRM improve **after** scheduler/PD/DE stabilizes.
**Policy:** At most **one θ accept / 12 h**, radius≈1.5%/knob (log/logit space), canary 5%.
**Gates:** dominance=0; ECE/p95; ΔU LCB≥0; **no per-slice struggle-mass increase**; τ(D,p95)≥0.6.
**Rollback:** On fail, revert and halve radius.

---

### Stage 6 — Poker (oracle micro-dose), keep prize safe

**Why:** Tests partial observability + risk under certified equilibrium.
**Mix:** ε\_PK=0.02 (never in prize).
**Gates:** Oracle exploitability ϵ\_exp≤τ\_poker; ΔU LCB≥0; SLOs; **no cross-domain regressions**.
**Use:** Feature for VOI under uncertainty; if neutral/positive transfer, keep; otherwise park.

---

### Stage 7 — Periodization + spacing tuning (human-learning polish)

**Goal:** Lock in scheduler gains without starving ARC.
**Macrocycle (24 h) weights:** Start `[ARC .30, PS-Hard .25, PD .20, Dist-Est .15, GraphOpt .10]`; rotate daily; cap any domain in \[.10, .40].
**Review budget:** ≤40%; min-lag multipliers ×1.7 on success, ÷2 on failure.
**Gates:** ΔU LCB≥0 vs non-periodized; retention AUC↑; SLOs; ARC stays green.

---

### Stage 8 — Paper/prize alignment (always on)

**Prize hygiene:** Nightly **prize rehearsal** unaffected by ε mixes; A/A to track variance; public-packet traces regenerated from current SHAs.
**Artifacts:** Transfer matrices (GGV/IV/TR), robustness curves (ΔU vs w), dominance-at-zero histos, ablations (−VOI/−CRM/−Invariance/−Oracle), hint-posterior sanity later if you add talk.

---

### Promotion rules (unchanged core)

Promote a stage when **all** hold: **LCB(ΔU) ≥ 0**, **struggle-mass↓** per major slice, **dominance=0**, **ECE in-bounds**, **p95 within budget**, **τ(D, p95-latency) ≥ 0.6**, and **ARC transfer non-negative**. If any slice regresses >0.2 pp, auto-revert and file counterfactual replays.

---

### What this buys you for the prize

* **ARC relevance first:** Graph-Go PD trains spatial/territorial reasoning, bait/trap valuation, and local-to-global planning that transfer to ARC composition/segmentation families.
* **Calibration + VOI:** Dist-Est sharpens discrete posteriors and cost-aware probing, improving ARC decoy rejection and abstain behavior.
* **Compositionality:** GraphOpt builds the algebra for multi-step rewrites, a close cousin of ARC structural transforms.
* **Safety:** Single-change windows, tiny θ steps, and hard gates keep prize readiness intact while you expand capability.
