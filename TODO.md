Perfect — let’s lock this into a *rails-on-rails operator spec* for V3. This is the same style as your V2 retrain prompt: schema, configs, crank, gates, troubleshooting. The operator’s only job is to follow the instructions and grind out results; no creativity needed.

---

# Operator Prompt: **LRM V3 — VOI Scheduler Integration**

## Objective

Upgrade the LRM from **V2 (world-only planner)** to **V3 (Bayesian planner with epistemic actions)**.
You will add epistemic actions (`clarify`, `repair`, `ask-oracle`), train a **VOI surrogate**, and evaluate against new success and epistemic-efficiency gates.

---

## 0) Ground Rules

* Do **not** modify the LRM architecture. Only extend training/eval with VOI.
* Teacher solvers remain unchanged. New traces will include epistemic actions.
* Determinism: always use pinned seeds, reproducible SHAs, container digests.
* Never allow budget or dominance violations. Gatekeeper will fail if any >0.

---

## 1) Input Data

### 1.1 Teacher Traces (world-only, from V2)

Still available under `data/teacher_traces/*.jsonl`.

### 1.2 New Epistemic Counterfactual Traces

Located in `data/epistemic_traces/*.jsonl`. Each line is a simulated epistemic query.

#### JSONL Schema (per-epistemic record)

```json
{
  "episode_id": "uuid-string",
  "domain": "hanoi|blocks|arith",
  "state_ir": "(state ...)",                  // Lisp S-expr
  "epistemic_action": "(clarify …)|(repair …)|(ask-oracle …)",
  "posterior_before": { "distribution": [...], "entropy": 1.21 },
  "posterior_after": { "distribution": [...], "entropy": 0.63 },
  "voi_true": 0.58,                            // ΔRisk / cost (ground truth)
  "cost": { "dt_ms": 2.1, "dollars": 0.001 },
  "dominance_pass": true,
  "metadata": {
    "wit": "sha256-hash-of-observation",
    "generator": "voi_oracle",
    "seed": 2025
  }
}
```

### 1.3 Validation Rules

* `voi_true ≥ 0`.
* `posterior_after.entropy ≤ posterior_before.entropy` (dominance).
* `cost` must have non-negative fields.
* Reject malformed records, log to `logs/epistemic_filter.log`.

---

## 2) Training Targets

* **Action head (unchanged):** predict teacher `(act …)` from `state_ir`.
* **Risk head (unchanged):** predict ΔRisk.
* **New VOI head:** predict `voi_hat ≈ voi_true` given `(state_ir, epistemic_action)`.
* Loss weights:

  * `action_ce = 1.0`
  * `delta_risk_l1 = 0.3`
  * `voi_l1 = 0.5`

---

## 3) Config Files

### 3.1 Training Config — `configs/lrm_v3_train.yaml`

```yaml
seed: 2025
device: auto
model:
  name: LRM-300M
  grammar_constrained: true
  freeze_interfaces: true
data:
  world_traces:
    - data/teacher_traces/*.jsonl
  epistemic_traces:
    - data/epistemic_traces/*.jsonl
  splits:
    train_ids: artifacts/splits/train_ids.txt
    valid_ids: artifacts/splits/valid_ids.txt
    test_ids:  artifacts/splits/test_ids.txt
training:
  batch_size: 64
  max_steps: 150000
  lr: 2.5e-4
  optimizer: adamw
  weight_decay: 0.01
losses:
  action_ce_weight: 1.0
  delta_risk_l1_weight: 0.3
  voi_l1_weight: 0.5
validation:
  metric: success_rate
  early_stop_patience: 15
outputs:
  ckpt_dir: artifacts/models/lrm_v3/
  train_log: logs/lrm_v3_train.log
  metrics_file: artifacts/metrics/lrm_v3_train.jsonl
```

### 3.2 Evaluation Config — `configs/lrm_v3_eval.yaml`

```yaml
seed: 2025
variant: V3
env:
  episodes: 200
  domains: ["hanoi","blocks","arith"]
  max_steps_per_episode: 200
policy:
  lookahead:
    enabled: true
    depth: 1
    branch_cap: 16
    time_cap_ms: 5
  epistemics:
    enabled: true
    scheduler: myopic      # VOI per cost
    voi_model: artifacts/models/lrm_v3/voi_head.pt
    budget: { dt_ms: 2000, dollars: 0.01 }
gates:
  success_threshold: 0.74
  monotone_steps_ratio: 0.95
  teacher_match_min: 0.90
  epistemic_efficiency_min: 0.05    # ΔRisk/ms
  epistemic_budget_median: 2        # median epistemics ≤ 2
  budget_violation: 0.0
  dominance_violation: 0.0
outputs:
  report_json: artifacts/reports/lrm_v3_eval.json
  report_md:   artifacts/reports/lrm_v3_eval.md
  step_metrics: artifacts/metrics/lrm_v3_eval_steps.jsonl
  episode_metrics: artifacts/metrics/lrm_v3_eval_episodes.jsonl
```

---

## 4) Command-Line Crank

```bash
# 1. Validate new epistemic data
python scripts/validate_epistemic_data.py \
  --inputs data/epistemic_traces/*.jsonl \
  --out logs/epistemic_filter.log \
  --fail_on_error

# 2. Train LRM with VOI head
python scripts/train_lrm.py --config configs/lrm_v3_train.yaml

# 3. Check boundaries (E/D frozen)
python scripts/check_grad_boundaries.py \
  --ckpt artifacts/models/lrm_v3/ckpt_best.pt \
  --expect-frozen encoder decoder oracle_adapters

# 4. Evaluate with epistemic scheduler
python scripts/eval_lrm.py --config configs/lrm_v3_eval.yaml \
  --ckpt artifacts/models/lrm_v3/ckpt_best.pt

# 5. Gatekeeper
python scripts/gatekeeper.py \
  --report artifacts/reports/lrm_v3_eval.json \
  --ci-config ci/gatekeeper.yaml
```

---

## 5) Evaluation Metrics

### Per-Step (`artifacts/metrics/lrm_v3_eval_steps.jsonl`)

Adds epistemic fields:

```json
{
  "episode_id": "…",
  "domain": "arith",
  "step": 5,
  "state_ir": "(state …)",
  "action_pred": "(clarify …)",
  "risk_before": 0.51,
  "risk_after": 0.33,
  "delta_risk": 0.18,
  "voi_hat": 0.17,
  "voi_true": 0.19,
  "epistemic": true,
  "dominance_pass": true,
  "budget_pass": true
}
```

### Per-Episode (`artifacts/metrics/lrm_v3_eval_episodes.jsonl`)

Adds epistemic stats:

```json
{
  "episode_id": "…",
  "domain": "hanoi",
  "success": true,
  "epistemics_used": 2,
  "epistemic_efficiency": 0.07,
  "teacher_match_ratio": 0.89,
  "monotone_steps_ratio": 0.96
}
```

### Summary (`artifacts/reports/lrm_v3_eval.json`)

```json
{
  "variant": "V3",
  "episodes": 200,
  "success_rate": 0.79,
  "avg_epistemics": 1.6,
  "epistemic_efficiency_avg": 0.065,
  "budget_violation_rate": 0.0,
  "dominance_violation_rate": 0.0,
  "pass": true
}
```

---

## 6) Acceptance Gates (must all pass)

* **Success rate ≥ 0.74**
* **Monotone steps ratio ≥ 0.95**
* **Teacher match ≥ 0.90**
* **Epistemic efficiency ≥ 0.05 ΔRisk/ms**
* **Median epistemics ≤ 2 per puzzle**
* **Budget violations = 0**
* **Dominance violations = 0**

Gatekeeper enforces these. Do not edit thresholds.

---

## 7) Deliverables

* Model: `artifacts/models/lrm_v3/ckpt_best.pt`
* Reports: `artifacts/reports/lrm_v3_eval.json` + `.md`
* Metrics: `artifacts/metrics/lrm_v3_eval_steps.jsonl`, `_episodes.jsonl`
* Training log: `logs/lrm_v3_train.log`

---

## 8) Troubleshooting Table

| Symptom                    | Cause                      | Fix                                          |
| -------------------------- | -------------------------- | -------------------------------------------- |
| Success <74%               | VOI scheduler off          | Set `epistemics.enabled=true`                |
| Epistemics >>2             | VOI surrogate uncalibrated | Increase weight on `voi_l1` loss; retrain    |
| Epistemic efficiency <0.05 | Costs mis-scaled           | Re-check `dt_ms` units in traces             |
| Dominance violations >0    | Bad posterior update       | Run validator unit tests; discard bad traces |
| Teacher match <0.90        | Action masking broken      | Verify grammar mask + decoding               |

---

## 9) QA Checklist

* [ ] Epistemic traces validated (`logs/epistemic_filter.log` empty).
* [ ] LRM trained with 3 heads (action, risk, VOI).
* [ ] Boundary check shows E/D frozen.
* [ ] Evaluation report generated.
* [ ] Gatekeeper PASS.
* [ ] Deliverables uploaded.

---

## 10) Reporting Format

**Subject:** V3 LRM + VOI — PASS (Success 0.79, Epistemic efficiency 0.07)
**Body:**

* Configs: `configs/lrm_v3_train.yaml`, `configs/lrm_v3_eval.yaml`
* Checkpoint: `artifacts/models/lrm_v3/ckpt_best.pt` (sha256: …)
* Success rate: 0.79
* Median epistemics: 1.6
* Epistemic efficiency: 0.07 ΔRisk/ms
* Monotone: 0.96
* All gates PASS

---

This gives your operator a crank just like V2 — but with VOI data and new gates.

**TL;DR:** Here’s a rails-on-rails spec to **generate epistemic traces** that slot directly into the V3 prompt you already have. It defines schemas, configs, generators, validations, a one-command crank, and gates. Output format, paths, and field names are identical to what the V3 training/eval instructions expect.

---

# Operator Prompt: **Generate Epistemic Traces (Ground-Truth VOI) — V3 Data**

## Objective

Produce **epistemic counterfactual traces** for Toyworld that include ground-truth **Value of Information** (`voi_true = ΔRisk / cost`) for candidate epistemic actions (`clarify`, `repair`, `ask-oracle`). These traces will be appended to existing datasets and consumed by the V3 training pipeline.

---

## 0) Ground Rules

* **Do not** modify existing teacher world-only traces. This generator writes **new files** under `data/epistemic_traces/`.
* **Determinism:** pin seeds and simulator versions; log SHAs and container digests.
* **Guards enforced:** grammar, typing, budget, **Blackwell dominance** (entropy/cred-width must go down).
* **Cost model units:** `dt_ms` (milliseconds), `dollars` (est. cloud \$). Costs must be non-negative.

---

## 1) Output Location & Filenames

Create this directory and files (append-only):

```
data/epistemic_traces/
  README.md
  arith_epis.jsonl
  hanoi_epis.jsonl
  blocks_epis.jsonl
```

* Each line is **one epistemic proposal** evaluated at a concrete `(state, belief, budget)`.

---

## 2) JSONL Schema (exact; matches V3 prompt)

```json
{
  "episode_id": "uuid-string",
  "domain": "hanoi|blocks|arith",
  "complexity": 1,
  "seed": 2025,
  "state_ir": "(state ...)",                       // Lisp S-expr
  "goal_ir": "(goal ...)",
  "budget": { "dt_ms": 2000, "dollars": 0.01 },    // remaining at this decision
  "epistemic_action": "(clarify …)|(repair …)|(ask-oracle …)",
  "posterior_before": {
    "type": "real|categorical|iso",
    "summary": { "mu": 0.0, "sigma2": 1.0, "cred": [ -1.96, 1.96 ] },  // real example
    "entropy": 1.234
  },
  "posterior_after": {
    "type": "real|categorical|iso",
    "summary": { "mu": 0.1, "sigma2": 0.5, "cred": [ -1.4, 1.6 ] },
    "entropy": 0.987
  },
  "risk_baseline": 0.42,                           // risk if you take best world act now
  "risk_after_observe": 0.31,                       // risk after observing and then acting optimally
  "cost": { "dt_ms": 2.1, "dollars": 0.001 },
  "voi_true": 0.052,                                // (risk_baseline - risk_after_observe)/cost.dt_ms
  "dominance_pass": true,
  "metadata": {
    "generator": "voi_oracle_v1",
    "wit": "sha256-of-observation",
    "proposal_reason": "topk_uncertainty|constraint_violation|goal_sensitivity",
    "sim_sha": "…",
    "ir_version": "…",
    "time_cap_ms": 10
  }
}
```

Notes:

* `voi_true` is normalized by **time cost** (ΔRisk/ms). This matches the V3 gate `epistemic_efficiency_min` units. If you also want per-dollar efficiency, add `voi_true_dollars` (optional).
* For categorical/iso posteriors, `summary` carries sufficient stats (e.g., class probs, Dirichlet α’s). Keep it small.

---

## 3) Config Files (create exactly)

### `configs/epi_gen.yaml`

```yaml
seed: 2025
device: auto
episodes: 600              # number of decision points to sample across domains
domains: ["arith","hanoi","blocks"]
max_steps_per_episode: 120
budgets:
  dt_ms: 2000
  dollars: 0.01
proposal:
  k_per_state: 3           # propose up to k epistemics at each decision
  filters:
    min_entropy: 1e-6
    min_cred_width: 1e-6   # for real cells
  heuristics:
    - topk_uncertainty
    - goal_sensitivity     # rank cells by d(Risk)/d(cell)
    - constraint_violation # prefer cells that block a legal world act
oracle:
  time_cap_ms: 10          # per-epistemic evaluation budget
  noise_model: none        # "none|mild|heavy"
  ask_oracle_latency_ms: 2
  clarify_latency_ms: 1
  repair_latency_ms: 4
simulation:
  branch_cap: 16           # for computing post-observation best action
  lookahead_depth: 1       # myopic VOI
outputs:
  arith_file:  data/epistemic_traces/arith_epis.jsonl
  hanoi_file:  data/epistemic_traces/hanoi_epis.jsonl
  blocks_file: data/epistemic_traces/blocks_epis.jsonl
  log_file:    logs/epigen/generation.log
```

---

## 4) Generation Algorithm (deterministic, myopic VOI)

**At a sampled decision point `(state, belief, budget)`**:

1. Compute **baseline**: select best world action using the current world-only policy (V2 LRM + 1-ply lookahead). Record `risk_baseline`.
2. **Propose candidate epistemics** via the proposal generator:

   * `topk_uncertainty`: sort belief cells by entropy (categorical/iso) or cred-width / σ² (real).
   * `goal_sensitivity`: approximate `|∂Risk/∂cell|` by finite differences (small perturb; use cached heuristic).
   * `constraint_violation`: if a world action is blocked by a guard (typing/order ambiguity), propose the epistemic that would unlock it.
   * Emit up to `k_per_state` actions across types; ensure grammar-valid S-exprs.
3. For each epistemic candidate `e`:

   * **Simulate observation** with the oracle (bounded by `oracle.time_cap_ms`), producing a typed likelihood object; run **Bayes update** to get `posterior_after`.
   * **Dominance check**: `entropy_after ≤ entropy_before` (or cred-width shrinks). If fail → discard.
   * Compute **post-observation risk**: from the updated belief, choose the best world action (1-ply) and log `risk_after_observe`.
   * **Cost**: sum fixed latency per type and any simulator costs (dt\_ms, dollars).
   * **VOI (ground truth)**:

     $$
     \text{voi\_true} = \frac{\text{risk\_baseline} - \text{risk\_after\_observe}}{\text{cost.dt\_ms}}
     $$
   * Write one JSONL record with all fields and a `wit` hash for the observe event.

Repeat across sampled decisions until `episodes` worth of decision points (or file quotas) are produced.

---

## 5) Validation Script & Hard Rules

### CLI

```
python scripts/validate_epistemic_data.py \
  --inputs data/epistemic_traces/*_epis.jsonl \
  --out logs/epigen/validate.log \
  --fail_on_error
```

### Hard Rules (fail fast)

* `voi_true >= 0` and finite.
* `risk_baseline >= risk_after_observe - 1e-9` (tolerance).
* `posterior_after.entropy <= posterior_before.entropy + 1e-9` **OR** `cred_width_after < cred_width_before`.
* `cost.dt_ms >= 0`, `cost.dollars >= 0`.
* `epistemic_action` starts with `(clarify|repair|ask-oracle`.
* `state_ir`, `goal_ir` grammar-valid.
* **Duplicates:** `(episode_id, step_index, epistemic_action)` must be unique; validator de-duplicates if necessary.

On any violation, drop the record and append a line to `logs/epigen/validate.log` with reason and a one-line sample.

---

## 6) One-Command “Crank”

```bash
# 1) Generate
python scripts/generate_epistemics.py --config configs/epi_gen.yaml

# 2) Validate
python scripts/validate_epistemic_data.py \
  --inputs data/epistemic_traces/*_epis.jsonl \
  --out logs/epigen/validate.log --fail_on_error

# 3) Append-ready check (schema compatibility with V3)
python scripts/check_schema_compat.py \
  --epistemic data/epistemic_traces/*_epis.jsonl \
  --expect-fields episode_id,domain,state_ir,goal_ir,epistemic_action,posterior_before,posterior_after,voi_true,cost,dominance_pass,metadata
```

All scripts must exit code 0. Do not proceed if any fail.

---

## 7) Pseudocode (drop-in, minimal branching)

```python
def propose_epistemics(state, belief, k):
    cands = []
    cands += topk_uncertainty(belief, k=ceil(k/2))
    cands += goal_sensitivity_proposals(state, belief, k=ceil(k/3))
    cands += constraint_unlockers(state, belief, k=ceil(k/3))
    return dedup_grammar_valid(cands)[:k]

def evaluate_candidate(s, B, e, cfg):
    # Baseline
    a_world = best_world_action(s, B, cfg)   # 1-ply, branch/time caps
    risk_base = risk(s, B, a_world)

    # Observe
    obs, dt_ms, dollars = oracle_observe(e, cfg.oracle)     # returns typed likelihood
    B_after = bayes_update(B, obs)
    if not blackwell_dominates(B, B_after): return None

    a_after = best_world_action(s, B_after, cfg)
    risk_after = risk(s, B_after, a_after)

    dt_total = dt_ms + cfg.oracle.ask_overheads.get(type(e), 0.0)
    voi_true = max(0.0, (risk_base - risk_after) / max(dt_total, 1e-6))

    return {
        "risk_baseline": risk_base, "risk_after_observe": risk_after,
        "cost": {"dt_ms": dt_total, "dollars": dollars},
        "voi_true": voi_true, "posterior_after": summarize(B_after, e, obs)
    }
```

---

## 8) README stub (put in `data/epistemic_traces/README.md`)

Include:

* Purpose and consumer (V3 VOI training).
* Schema definition (copy from §2).
* Provenance: config file path, sim/oracle SHAs, seeds.
* Data size targets: ≥2k records per domain recommended (arith easiest).
* Known limitations: myopic VOI only; no multi-step epistemic planning.

---

## 9) Gates for Data Quality (must pass before training)

* **Coverage:** ≥ 1500 valid records total; ≥ 400 per domain.
* **Dominance failures:** 0.
* **Cost sanity:** 99% of `dt_ms` within `[0.5, 20]`.
* **VOI sanity:** median `voi_true > 0`, and top decile `voi_true ≥ 0.05`.
* **Reproducibility:** re-run generator with same config → byte-identical outputs.

Use a small script `scripts/epi_data_gates.py` to check these and exit non-zero on failure.

---

## 10) Troubleshooting Table

| Symptom                           | Likely Cause                                        | Fix                                                                        |
| --------------------------------- | --------------------------------------------------- | -------------------------------------------------------------------------- |
| Many records dropped by validator | Posterior updates don’t reduce entropy / cred-width | Check Bayes update per-type; verify oracle likelihood shape                |
| `voi_true` \~ 0 for most          | Risk function too insensitive at sampled states     | Increase proposal `goal_sensitivity`; sample mid-episode states more often |
| Costs all zeros                   | Oracle latency caps not applied                     | Ensure `oracle.*_latency_ms` and `time_cap_ms` added to `cost.dt_ms`       |
| Non-deterministic outputs         | Seeds ignored in generator                          | Pass `seed` through sampler/oracle; log seeds into metadata                |
| File sizes tiny                   | Too strict filters                                  | Lower `min_entropy`/`min_cred_width`; increase `k_per_state`               |

---

## 11) Deliverables

* `data/epistemic_traces/*_epis.jsonl`
* `data/epistemic_traces/README.md`
* `logs/epigen/generation.log`
* `logs/epigen/validate.log`
* `configs/epi_gen.yaml`

---

## 12) Handoff Note (to the V3 training operator)

Once these files pass **§9 gates**, proceed with the **V3 training prompt** you already have. No field renames are required; the training config expects `data/epistemic_traces/*.jsonl` with the schema above.

