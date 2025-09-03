# Logos V5/V6 Production Deployment Guide

Complete guide for deploying Logos Bayesian POMDP system to production with V5 stability and V6 cost-vector capabilities.

## Table of Contents

1. [System Overview](#system-overview)
2. [V5 Production Deployment](#v5-production-deployment)
3. [V6 Cost-Vector Development](#v6-cost-vector-development)
4. [Monitoring & Operations](#monitoring--operations)
5. [Rollback Procedures](#rollback-procedures)
6. [Troubleshooting](#troubleshooting)

---

## System Overview

The Logos system implements budgeted epistemic reasoning through:
- **Typed S-expression intermediate representation (IR)**
- **Grammar-constrained decoding for Language Reasoning Model (LRM)**
- **Value of Information (VOI) scheduling with surrogate models**
- **Multi-dimensional cost tracking and budget enforcement**
- **Blackwell dominance validation for epistemic actions**

### Architecture Components

```mermaid
graph TD
    A[User Request] --> B[LRM V5 Model]
    B --> C[V5 Scheduler]
    C --> D[VOI Head]
    D --> E[Action Selection]
    E --> F[Budget Manager]
    F --> G[Dominance Validator]
    G --> H[Response Generation]
    
    C --> I[V6 Cost-Vector Scheduler]
    I --> J[Cost Learner]
    J --> K[Enhanced Utility Function]
```

### Version Comparison

| Feature | V5 Production | V6 Development |
|---------|---------------|----------------|
| Utility Function | Standard VOI | Enhanced Cost-Vector |
| Cost Tracking | Single dimension | Multi-dimensional (time, energy, dollar) |
| Learning | Fixed parameters | Online cost adaptation |
| Deployment Status | Production-ready | Experimental |
| Validation | Wilson-LB ≥0.90 | Same + cost efficiency |

---

## V5 Production Deployment

V5 represents the stable, production-ready deployment with validated parameters and comprehensive safety measures.

### Prerequisites

- Python 3.13+
- PyTorch 2.0+
- CUDA-compatible GPU (recommended)
- Git repository with clean working directory
- Production infrastructure access

### Step 1: LoRA Merge

Merge LoRA adapters into a single fused checkpoint for production stability:

```bash
# Merge LoRA adapters → single checkpoint
python scripts/merge_lora.py \
  --in artifacts/models/lrm_v5/ckpt_best.pt \
  --out artifacts/models/lrm_v5/ckpt_fused.pt
```

**Validation:**
- Checkpoint integrity verification
- Parameter count validation
- Size verification (~500MB expected)

### Step 2: Manifest Creation

Generate comprehensive deployment manifest with cryptographic hashes:

```bash
# Create signed manifest
python scripts/make_manifest.py \
  --ckpt artifacts/models/lrm_v5/ckpt_fused.pt \
  --scheduler configs/scheduler_v5.yaml \
  --labels_index data/_index.json \
  --out artifacts/manifest_v5.json

# GPG sign manifest for integrity
gpg --detach-sign --armor artifacts/manifest_v5.json
```

**Manifest Contents:**
- Git commit hash and repository state
- Model checkpoint SHA256/SHA1 hashes
- Environment information (CUDA, PyTorch versions)
- Scheduler configuration snapshot
- Deployment metadata

### Step 3: Model Registry

Register the production model with version tagging:

```bash
# Register & tag model
python scripts/model_registry.py register \
  --name lrm_v5_prod --ckpt artifacts/models/lrm_v5/ckpt_fused.pt \
  --manifest artifacts/manifest_v5.json --tag v5.0.0-prod

# Git tag creation (automatic)
git tag -a v5.0.0-prod -m "V5 prod: fused, gated, manifest-signed"
git push --tags
```

**Registry Features:**
- Model versioning and discovery
- Deployment status tracking
- Rollback capability management
- Integrity verification

### Step 4: Canary Deployment

Deploy with 5% traffic routing for gradual validation:

```bash
# Canary rollout (5% traffic)
python scripts/serve.py \
  --model lrm_v5_prod --scheduler configs/scheduler_v5.yaml \
  --traffic_fraction 0.05 --canary_id v5-canary \
  --port 8080 --workers 4
```

**Canary Configuration:**
- **Traffic Split:** 5% canary, 95% existing stable
- **Routing:** Deterministic by request ID hash
- **Health Checks:** Every 60 seconds
- **Metrics Collection:** Real-time performance data

### Step 5: Production Monitoring

Implement hard-stop monitors with automated rollback:

```bash
# Production monitoring with hard stops
python scripts/monitor.py --canary v5-canary \
  --abort "wilson_lb<0.90:any_template || dominance>0 || budget>0 || ece>0.03 || brier>0.12 || p95_latency_ms>250"
```

**Monitoring Thresholds:**
- **Wilson Lower Bound:** ≥0.90 (95% confidence)
- **Dominance Violations:** 0 (zero tolerance)
- **Budget Violations:** 0 (zero tolerance)
- **ECE (Expected Calibration Error):** ≤0.03
- **Brier Score:** ≤0.12
- **P95 Latency:** ≤250ms

### V5 Scheduler Configuration

Production parameters (frozen in `configs/scheduler_v5.yaml`):

```yaml
# Core scheduling parameters (FROZEN FOR PRODUCTION)
lookahead:
  depth: 1              # Validated depth=1-2, pinned to 1
  enabled: true
  max_budget_fraction: 0.3

voi:
  k: 3                  # Validated k∈{3,5}, pinned to 3
  beta: 0.3             # Validated β≈0.2-0.4, pinned to 0.3
  eta: 0.1              # Validated η≈0.1, pinned to 0.1

dual_ascent:
  lambda_init: 0.8      # Validated λ≈0.8, pinned to 0.8
  learning_rate: 0.05   # Validated lr≈0.05, pinned to 0.05
  max_iterations: 100
  tolerance: 1e-6
```

---

## V6 Cost-Vector Development

V6 introduces next-generation cost-aware scheduling with enhanced utility functions and online learning.

### Enhanced Utility Function

V6 implements multi-dimensional cost optimization:

```
U(a) = E[ΔR|a] / (c_time·Δt + c_energy·ΔE + c_dollar·Δ$) + β·E[ΔH|a] / (...) - η·Var(ΔR|a) / (...)
```

**Components:**
- **Reward Term:** Expected reward delta per unit cost
- **Exploration Bonus:** β-weighted entropy gain per unit cost  
- **Variance Penalty:** η-weighted risk adjustment per unit cost
- **Cost Vector:** Multi-dimensional (time, energy, dollar) costs

### Online Cost Learning

V6 learns cost scaling parameters with priors and online dual-ascent:

```python
# Cost learning configuration
cost_priors = {
    "time": 1.0,      # Standard time weighting
    "energy": 1.0,    # Standard energy weighting  
    "dollar": 1.0     # Standard dollar weighting
}

# Alternative: time-heavy configuration
cost_priors_alt = {
    "time": 2.0,      # Higher time penalty
    "energy": 1.0,    # Standard energy weighting
    "dollar": 0.5     # Lower dollar penalty
}
```

### V6 Experiment Matrix

Systematic evaluation of 8 strategic parameter combinations:

```bash
# Run full V6 experiment matrix
python scripts/v6_experiment_matrix.py \
  --episodes 1000 --workers 4 --canary-hours 24

# Quick test run
python scripts/v6_experiment_matrix.py \
  --episodes 100 --canary-hours 1
```

**Matrix Dimensions:**
- **Depth:** {0, 1} (myopic vs lookahead)
- **Beta:** {0, 0.2} (no exploration vs exploration)
- **Eta:** {0, 0.1} (no variance penalty vs penalty)
- **Cost Priors:** {{1,1,1}, {2,1,0.5}} (standard vs time-heavy)

**Validation Gates:**
- Same production thresholds as V5
- Wilson-LB ≥0.90 per template
- Zero violations (dominance, budget)
- Calibration within limits (ECE≤0.03, Brier≤0.12)

### V6 Deployment Process

Only configurations passing full validation are eligible for deployment:

1. **Experiment Matrix Execution** → 8 cells tested
2. **Production Gate Validation** → Same thresholds as V5
3. **24-48h Canary Validation** → Real traffic testing
4. **Statistical Significance Testing** → vs V5 baseline
5. **Deployment Approval** → Manual sign-off required

---

## Monitoring & Operations

### Real-time Metrics

**System Health Dashboard:**
```bash
# Check deployment health
curl http://localhost:8080/health

# Get performance statistics
curl http://localhost:8080/stats

# Model and deployment info
curl http://localhost:8080/info
```

**Key Metrics:**
- **Request Throughput:** Requests/second
- **Success Rate:** Wilson confidence bounds
- **Latency Distribution:** P50, P95, P99 response times
- **Resource Usage:** CPU, GPU, memory utilization
- **Cost Efficiency:** Reward per unit cost (V6 only)

### Quality Gates Monitoring

Continuous validation of production quality thresholds:

| Metric | Threshold | Action |
|--------|-----------|--------|
| Wilson Lower Bound | ≥0.90 | Hard stop + rollback |
| Dominance Violations | 0 | Hard stop + rollback |
| Budget Violations | 0 | Hard stop + rollback |
| ECE | ≤0.03 | Hard stop + rollback |
| Brier Score | ≤0.12 | Hard stop + rollback |
| P95 Latency | ≤250ms | Hard stop + rollback |

### Alerting Configuration

**Critical Alerts (Immediate Response):**
- Automated rollback triggered
- Server unreachable
- Quality gate failures
- Security violations

**Warning Alerts (Monitor Closely):**
- Performance degradation trends
- Resource utilization spikes
- Cost efficiency decline (V6)
- Calibration drift

### Log Analysis

**Structured Logging:**
```json
{
  "timestamp": "2024-01-15T10:30:00Z",
  "level": "INFO",
  "canary_id": "v5-canary",
  "request_id": "req-123456",
  "processing_time_ms": 145,
  "success": true,
  "template_type": "logical_reasoning",
  "wilson_lb": 0.923,
  "cost_efficiency": 2.34
}
```

**Log Queries:**
```bash
# Filter by canary ID
grep '"canary_id": "v5-canary"' /var/log/logos/server.log

# Check for quality gate violations
grep '"wilson_lb".*0\.[0-8][0-9]' /var/log/logos/server.log

# Monitor rollback events
grep '"rollback_triggered": true' /var/log/logos/monitor.log
```

---

## Rollback Procedures

### Automated Rollback

The monitoring system automatically triggers rollback on hard-stop conditions:

```bash
# Rollback is triggered automatically when:
# - Wilson LB < 0.90 for any template
# - Any dominance violations > 0
# - Any budget violations > 0
# - ECE > 0.03 or Brier > 0.12
# - P95 latency > target threshold
```

**Rollback Process:**
1. **Immediate Stop** → Canary deployment halted
2. **Traffic Rerouting** → 100% to stable version
3. **Registry Update** → Mark canary as failed
4. **Report Generation** → Detailed failure analysis
5. **Stakeholder Notification** → Alert team of rollback

### Manual Rollback

Emergency manual rollback procedures:

```bash
# Emergency manual rollback
python scripts/model_registry.py update \
  --id v5-canary --status failed

# Restore previous stable version
python scripts/model_registry.py update \
  --id lrm_v5_prod_previous --status deployed
```

### Rollback Verification

Post-rollback validation checklist:

- [ ] Traffic successfully rerouted to stable version
- [ ] All quality gates passing on stable version
- [ ] Performance metrics returned to baseline
- [ ] No increase in error rates
- [ ] Rollback report generated and reviewed

---

## Troubleshooting

### Common Issues

**1. LoRA Merge Failures**
```bash
# Symptom: Checkpoint loading errors
# Solution: Verify input checkpoint integrity
python scripts/merge_lora.py --validate-only \
  --in artifacts/models/lrm_v5/ckpt_best.pt

# Check for LoRA layer structure
grep -r "lora\." logs/training.log
```

**2. Manifest Generation Failures**
```bash
# Symptom: Git hash or file hash errors
# Solution: Ensure clean git state and file existence
git status
ls -la artifacts/models/lrm_v5/ckpt_fused.pt
```

**3. Canary Traffic Routing Issues**
```bash
# Symptom: Inconsistent traffic distribution
# Solution: Check request ID hashing
curl -H "X-Request-ID: test-123" http://localhost:8080/predict

# Verify routing logic
python -c "print(hash('test-123') % 1000 < 50)"  # Should be True for 5% traffic
```

**4. Quality Gate Violations**
```bash
# Symptom: Wilson LB drops below threshold
# Solution: Investigate recent model changes
grep "wilson_lb" logs/monitor.log | tail -20

# Check template-specific performance
curl http://localhost:8080/stats | jq '.template_metrics'
```

**5. Cost Learning Instability (V6)**
```bash
# Symptom: Cost parameters diverging from priors
# Solution: Check learning rate and bounds
python scripts/v6_experiment_matrix.py --report-only \
  --results-file artifacts/v6_experiments/latest_results.json

# Reset cost learner if needed
# (Requires code modification to reset learning state)
```

### Debug Mode

Enable verbose logging and debug information:

```bash
# Enable debug logging
export PYTHONPATH=$PWD
export LOGOS_DEBUG=1

# Run with verbose output
python scripts/serve.py --verbose \
  --model lrm_v5_prod --scheduler configs/scheduler_v5.yaml \
  --traffic_fraction 0.05 --canary_id v5-canary
```

### Performance Profiling

Profile system performance for optimization:

```bash
# CPU profiling
python -m cProfile -o serve_profile.prof scripts/serve.py

# Memory profiling with memory_profiler
pip install memory_profiler
python -m memory_profiler scripts/serve.py

# GPU memory monitoring
nvidia-smi -l 1
```

### Health Check Endpoints

Diagnostic endpoints for system health:

```bash
# Basic health check
curl http://localhost:8080/health

# Detailed statistics
curl http://localhost:8080/stats | jq '.'

# Model information
curl http://localhost:8080/info | jq '.model_info'

# Registry status
python scripts/model_registry.py summary
```

---

## Production Readiness Checklist

### Pre-Deployment

- [ ] All quality gates passing in development
- [ ] Comprehensive testing completed
- [ ] Security scan passed with no critical issues
- [ ] Performance benchmarks met
- [ ] Rollback procedures tested
- [ ] Monitoring dashboards configured
- [ ] Alerting rules in place
- [ ] Documentation updated
- [ ] Team trained on new deployment

### Post-Deployment

- [ ] Canary deployment successful
- [ ] Quality metrics stable
- [ ] Performance within SLAs
- [ ] No increase in error rates
- [ ] Cost efficiency acceptable (V6)
- [ ] Monitoring alerts working
- [ ] Rollback capability verified
- [ ] Stakeholder approval received

### Ongoing Operations

- [ ] Daily quality gate monitoring
- [ ] Weekly performance reviews
- [ ] Monthly cost analysis (V6)
- [ ] Quarterly deployment assessments
- [ ] Continuous security scanning
- [ ] Regular rollback procedure testing
- [ ] Documentation maintenance
- [ ] Team knowledge sharing

---

## Support & Escalation

### Contact Information

- **Development Team:** logos-dev@company.com
- **Operations Team:** logos-ops@company.com
- **Security Team:** security@company.com
- **Emergency Hotline:** +1-555-LOGOS-HELP

### Escalation Matrix

| Severity | Response Time | Contact |
|----------|---------------|---------|
| P0 (Production Down) | 15 minutes | Emergency hotline + all teams |
| P1 (Quality Gate Failure) | 1 hour | Development + Operations |
| P2 (Performance Degradation) | 4 hours | Operations team |
| P3 (Minor Issues) | Next business day | Development team |

### Documentation Links

- **Technical Documentation:** `/docs/technical/`
- **API Documentation:** `/docs/api/`
- **Runbooks:** `/docs/runbooks/`
- **Architecture Decisions:** `/docs/adr/`

---

*Last Updated: [Deployment Date]*
*Version: V5 Production + V6 Experimental*