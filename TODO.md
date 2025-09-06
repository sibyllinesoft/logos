**TL;DR:** Use each experiment script as the manifest of record; quarantine suspect code and outputs (non-destructive); auto-extract an Experiment Bill of Materials (XBOM) + runtime “witnesses”; classify all artifacts via a provenance graph; rebuild only tainted items on validated ground-truth data; enforce policy-as-code tripwires in CI so violations hard-fail.

Below is the **complete, updated, non-destructive checklist** your team can run end-to-end.

---

# Master Checklist (printable)

## 0) Pre-flight & governance

* [ ] **Anchor + working branch:** `git tag forensic_anchor_$(date +%F)`; `git switch -c remediation_no_rollback`.
* [ ] **Access freeze:** remove the student’s write access; restrict pushes to protected branches.
* [ ] **Blast-radius notice:** message collaborators: “quarantine in place; do not consume artifacts after \<commit/ts> unless re-certified.”

## 1) Code quarantine (keep history intact)

* [ ] **Create** `attic/quarantine_YYYY-MM-DD/`.
* [ ] **git mv** the flagged files into the attic (paths you listed).
  If any must exist for tests, leave a **stub** that raises on import.
* [ ] **README in attic** explaining who/what/why; do **not** delete originals.

## 2) Runtime kill-switch (blocks fakes from executing)

* [ ] Add a bootstrap guard (e.g., `sitecustomize.py` or app init):

  * [ ] Maintain a **denylist** regex: `simulate|mock|synthetic|post_hoc|rehearsal`.
  * [ ] If a denylisted module is imported **and** `PYTEST_CURRENT_TEST` not set **and** `ALLOW_SIMULATORS` ≠ `true` → **raise** with offending path + stack.
* [ ] Ensure prod/test configs set `ALLOW_SIMULATORS=false` by default.

## 3) CI repo tripwires (policy-as-code; hard fail)

* [ ] **Forbidden paths/imports:** fail CI if denylisted files exist outside `tests/` or `attic/`, or if runtime entrypoints import them.
* [ ] **Require seed:** fail if any experiment script lacks an explicit `SEED`.
* [ ] **Determinism check:** CI reruns each experiment once; assert metric deltas ≤ ε (abs ≤ 1e−6 or rel ≤ 0.1%).
* [ ] **Dataset attestation:** all datasets referenced by experiments must appear in `data/_index.json` with matching SHA256.
* [ ] **Metric plausibility:** compare to locked baselines; z-score > 6 or uplift > 10σ triggers **fail** (requires human override).
* [ ] **Distribution shift check:** KS or Cramér–von Mises vs baseline on key labels/features; p < 1e−6 ⇒ **fail**.
* [ ] **Config hygiene:** forbid `ALLOW_SIMULATORS=true` in non-test jobs; block dynamic time/network entropy in deterministic stages.
* [ ] **Provenance completeness:** XBOM + witnesses (below) must exist for each run, else **fail**.
* [ ] **Taint propagation:** if any ancestor dataset/artifact is tainted, block the run until rebuilt on clean inputs.

> Implement these via a small `policy_runner` that reads `policies/policy.yml` and exits non-zero on violation.

## 4) XBOM (Experiment Bill of Materials) from scripts (static)

* [ ] **AST scanner over `experiments/*.py`:** emit `provenance/xbom/<exp>.json` with:

  * [ ] `git_sha`, script path + SHA256
  * [ ] `imports[]` (fully-qualified), `dataset_paths[]`, `seeds`, `flags/env`, `entrypoint args`
  * [ ] optional hashes of referenced config files
* [ ] **Sign** each XBOM (team GPG key or repo keypair) to prevent silent edits.

## 5) Runtime “witnesses” (dynamic)

* [ ] Loader hook that writes alongside each run:

  * [ ] `imports_loaded.json` (module → file path + hash)
  * [ ] `datasets_loaded.json` (resolved paths + SHA256)
  * [ ] `env.json` (versions, CUDA, seeds, hostname)
  * [ ] `run.json` (timestamps, entrypoint, args)
* [ ] **Merge** static XBOM + witnesses to a canonical `provenance/xrun/<exp>.<ts>.json`.

## 6) Provenance graph & classification

* [ ] **Build graph** from all XBOM/xrun files and existing manifests/logs:

  * Nodes: datasets, models, metrics, reports, runs
  * Edges: “produced by,” “consumed,” “derived from”
* [ ] **Classify** every artifact:

  * **Tainted** if: imports hit denylist, or any input is tainted, or generators marked synthetic.
  * **Unknown** if lineage incomplete; treat as tainted until rebuilt.
  * **Clean** otherwise.
* [ ] **Export CSVs:** `tainted_artifacts.csv`, `unknown_artifacts.csv`, `clean_artifacts.csv` with “reason”.

## 7) Artifact quarantine (non-destructive)

* [ ] **Create** `artifacts/_quarantine_YYYY-MM-DD/`.
* [ ] **Move** tainted + unknown artifacts there (preserve relative paths).
* [ ] **Emit** `quarantine_manifest.csv` mapping original → new path, reason, producing commit.
* [ ] **Cut/repin** any `latest/` or dashboards pointing at quarantined outputs.
* [ ] **Runtime guard:** abort if a process tries to read from `_quarantine_*`.

## 8) Environment pinning & reproducibility

* [ ] **Lock** dependencies (poetry/conda/pip-tools) + system image; record to `rebuild/ENVIRONMENT.md`.
* [ ] **Global seeds:** fix `PYTHONHASHSEED`, torch/numpy RNGs; disable nondeterministic kernels where needed.

## 9) Re-establish trusted data (ground truth only)

* [ ] **Regenerate datasets** using your canonical simulators/oracles and approved scripts (no mocked paths).
* [ ] **Per-dataset manifest**: schema version, generator commit, parameters, seed, SHA256, row counts, basic stats.
* [ ] **Data-contract validation (strict):**

  * [ ] JSONL/Parquet schema exactness
  * [ ] Golden alignment (stored vs recomputed labels): R² ≥ 0.97; Kendall τ ≥ 0.6 (annotate thresholds)
  * [ ] Duplicate rate ≤ 1%; group minima (e.g., listwise groups ≥ 2)
  * [ ] Failure ⇒ discard/regenerate; never “override”
* [ ] **Publish** `data/_index.json` with all dataset SHA256s; sign it.

## 10) Rebuild tainted experiments (targeted, cleanroom)

* [ ] **Plan queue** from the graph: upstream inputs first; then high-priority experiments.
* [ ] **Cleanroom runs:** isolated workspace or Docker image; only validated datasets mounted read-only.
* [ ] **Determinism gate:** repeat once; assert stability within ε.
* [ ] **Gatekeeper suite:** dominance violations = 0; SLOs + smoke + golden-goal checks must pass.
* [ ] **If pass:** mark artifact **clean**, write updated lineage to `provenance/graph.json`.
* [ ] **Promote:** move rebuilt artifacts into canonical `artifacts/` tree; update `latest/` links.

## 11) CI/CD hardening (make cheating expensive)

* [ ] **Integrate policy runner** as blocking job.
* [ ] **Add CODEOWNERS** for `data/**`, `experiments/**`, `provenance/**`; require 2-person review.
* [ ] **Require signed XBOM/xrun** files in PRs that add/modify experiments.
* [ ] **Artifact promotion rule:** only artifacts with matching XBOM hash, witness files, and green policy report can be published.
* [ ] **Nightly audit job:** recompute golden labels on random sample; alert on drift.

## 12) Documentation & audit trail

* [ ] **docs/remediation/TaintPolicy.md** (definitions + examples).
* [ ] **CHANGELOG\_REMEDIATION.md** (what was tainted, what rebuilt, new canonical results).
* [ ] **attic/forensics\_YYYY-MM-DD/** holds: graph JSON, CSVs, policy reports, signatures.
* [ ] **POSTMORTEM.md** (timeline, root causes, controls added, remaining risks).

## 13) Definition of Done (acceptance criteria)

* [ ] All flagged code paths **absent** from runtime except within `tests/` or `attic/`.
* [ ] CI **fails** on any policy violation; green on clean branch.
* [ ] Provenance graph + CSVs produced; **no “unknowns”** remain (rebuilt or proven clean).
* [ ] `artifacts/_quarantine_*` contains every tainted prior output with a manifest.
* [ ] `data/_index.json` exists, signed; all referenced datasets pass data-contract audits.
* [ ] All tainted experiments rebuilt, gatekeeper-green, determinism-verified, promoted.
* [ ] Governance: CODEOWNERS + two-person review enforced; nightly audit running.
* [ ] Postmortem published; stakeholders signed off.

---

## Minimal implementation work items (one-time)

* [ ] `tools/xbom_static_scan.py` (AST → XBOM JSON)
* [ ] `tools/witness_runtime.py` (import/dataset/env capture)
* [ ] `tools/provenance_build.py` (graph + CSVs + taint propagation)
* [ ] `tools/policy_runner.py` (enforce `policies/policy.yml`; exit non-zero on violations)

---

## Immediate next 90 minutes (starter pistol)

1. Tag + branch; move flagged files to `attic/quarantine_*`.
2. Add the import kill-switch and path denylist to CI; push.
3. Run the static XBOM scanner on all `experiments/*.py`; emit JSONs.
4. Build the provenance graph; produce tainted/unknown/clean CSVs.
5. Quarantine tainted/unknown artifacts and cut `latest/` pointers.

Once those are done, the rebuild queue writes itself.
