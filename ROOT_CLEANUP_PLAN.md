# Root Directory Cleanup Plan - Logos Repository

**Status**: Draft Plan for Review and Implementation  
**Risk Level**: Medium (affects production systems - requires careful execution)  
**Estimated Time**: 2-4 hours with validation  
**Prerequisites**: Backup current state, verify all production systems are stable

---

## 🎯 Cleanup Objectives

1. **Reduce Root Clutter**: Move 88+ loose files into appropriate directories
2. **Improve Navigation**: Clear separation of production, demo, test, and documentation
3. **Preserve Functionality**: Maintain all working systems during reorganization
4. **Enhance Maintainability**: Create logical groupings for future development

---

## 📊 Current State Analysis

### Root Directory Contents (88+ files)
- **44 Python files**: Mixed production, demo, test, and utility scripts
- **44 Markdown files**: Documentation, summaries, reports, and guides  
- **Build artifacts**: Log files, output files, compiled assets
- **Configuration files**: Docker, requirements, project metadata

### Key Risk Areas
- **Active Production Systems**: Several `*_production.py` and `*_integration.py` files
- **Running Processes**: Multiple background processes reference root files
- **Import Dependencies**: Scripts may reference each other with relative paths
- **Docker/CI Dependencies**: Container builds may reference root-level files

---

## 🗂️ Proposed Directory Structure

```
logos/
├── 📁 demos/                    # All demonstration scripts
│   ├── systems/               # System-wide demos
│   ├── variants/              # V1-V7 variant demos  
│   ├── games/                 # ARC, PS-Hard, game-specific demos
│   └── proof/                 # Proof-of-concept implementations
├── 📁 operations/               # Production and operational scripts
│   ├── production/            # Live production systems
│   ├── monitoring/            # System monitoring and dashboards
│   ├── deployment/            # Staging and deployment scripts
│   └── validation/            # System validation utilities
├── 📁 experiments/              # Research and experimental scripts
│   ├── rehearsals/            # Prize track and rehearsal systems
│   ├── benchmarks/            # Performance and comparison tests
│   └── research/              # Experimental features and prototypes
├── 📁 documentation/            # All documentation and reports
│   ├── summaries/             # Implementation and completion summaries
│   ├── reports/               # Validation and analysis reports
│   ├── stakeholders/          # External stakeholder materials
│   └── guides/                # User and developer guides
├── 📁 build/                    # Build artifacts and temporary files
│   ├── logs/                  # Log files and output
│   ├── temp/                  # Temporary build artifacts
│   └── cache/                 # Cached results and intermediate files
└── 📁 tests-root/               # Root-level test files (if not moved to /tests/)
    ├── integration/           # Integration test scripts
    ├── standalone/            # Standalone test utilities
    └── validation/            # System validation tests
```

---

## 🚀 Implementation Phases

### Phase 1: Preparation and Safety (30 minutes)

#### Pre-execution Checklist
```bash
# 1. Verify all production systems are stable
python ps_hard_status_check.py
python monitor_ps_hard_production.py --status

# 2. Create backup of current state
cp -r "/media/nathan/Seagate Hub/Projects/logos" "/media/nathan/Seagate Hub/Projects/logos-backup-$(date +%Y%m%d_%H%M%S)"

# 3. Document current running processes
ps aux | grep python | grep logos > cleanup_running_processes.txt

# 4. Test critical imports before moving
python -c "import sys; sys.path.insert(0, '.'); import ps_hard_system_integration_v1; print('Import OK')"
```

#### Create New Directory Structure
```bash
mkdir -p {demos/{systems,variants,games,proof},operations/{production,monitoring,deployment,validation},experiments/{rehearsals,benchmarks,research},documentation/{summaries,reports,stakeholders,guides},build/{logs,temp,cache},tests-root/{integration,standalone,validation}}
```

### Phase 2: Move Files by Category (90 minutes)

#### Demo Scripts → `demos/`
```bash
# System demos
mv demo_v10_meta_policy.py demos/systems/
mv demo_quantifier_system.py demos/systems/
mv demo_p1_system.py demos/systems/
mv demo_l24_*.py demos/systems/

# Proof systems
mv proof_*.py demos/proof/

# Game-specific demos  
mv demo_*arc* demos/games/ 2>/dev/null || true
mv *_arc_* demos/games/ 2>/dev/null || true
```

#### Production Systems → `operations/`
```bash
# Core production systems
mv *_production.py operations/production/
mv *_integration.py operations/production/
mv ps_hard_* operations/production/
mv prepare_epsilon_scaling.py operations/production/

# Monitoring and dashboards
mv *_status_*.py operations/monitoring/
mv *_dashboard*.py operations/monitoring/
mv live_monitoring_*.py operations/monitoring/

# Deployment and staging
mv deploy_*.py operations/deployment/
mv run_*_daemon.py operations/deployment/

# Validation utilities
mv validate_*.py operations/validation/
```

#### Test Files → `tests-root/` (or existing `tests/`)
```bash
# Integration tests
mv test_*_integration*.py tests-root/integration/
mv test_ps_hard_*.py tests-root/integration/

# Standalone tests
mv test_*.py tests-root/standalone/
mv debug_*.py tests-root/standalone/
```

#### Experimental Systems → `experiments/`
```bash
# Rehearsals and prize tracks
mv *_rehearsal*.py experiments/rehearsals/
mv kaggle_*.py experiments/rehearsals/
mv run_prize_*.py experiments/rehearsals/
mv mock_*.py experiments/rehearsals/

# Research and experimental features
mv families_refresh_system.py experiments/research/
mv v11_*.py experiments/research/
mv process_family_*.py experiments/research/
```

#### Documentation → `documentation/`
```bash
# Implementation summaries
mv *_IMPLEMENTATION_*.md documentation/summaries/
mv *_COMPLETE.md documentation/summaries/
mv REASONING_*.md documentation/summaries/

# Reports and analysis
mv *_REPORT.md documentation/reports/
mv *_ANALYSIS.md documentation/reports/
mv *_TESTING_*.md documentation/reports/

# Stakeholder materials
mv PRESS_*.md documentation/stakeholders/
mv STAKEHOLDER_*.md documentation/stakeholders/
mv EXTERNAL_*.md documentation/stakeholders/

# Guides and operational docs
mv ROLLBACK_*.md documentation/guides/
mv DEPLOYMENT_*.md documentation/guides/
mv LIVE_REHEARSAL_*.md documentation/guides/
```

#### Build Artifacts → `build/`
```bash
# Log files
mv *.log build/logs/
mv compile.log build/logs/ 2>/dev/null || true

# Temporary artifacts
mv *.aux build/temp/ 2>/dev/null || true
mv *.out build/temp/ 2>/dev/null || true
mv main.* build/temp/ 2>/dev/null || true

# Archives and generated files
mv submission.zip build/cache/ 2>/dev/null || true
mv *.json build/cache/ 2>/dev/null || true
```

### Phase 3: Update Import Paths and References (60 minutes)

#### Search for Hardcoded Root References
```bash
# Find files that may reference moved scripts
grep -r "import.*demo_" . --include="*.py" | grep -v ".git"
grep -r "from.*test_" . --include="*.py" | grep -v ".git"
grep -r "\.\/.*\.py" . --include="*.py" | grep -v ".git"
```

#### Update Docker and CI References
```bash
# Check Dockerfile for root-level file references
grep -n "COPY\|ADD" Dockerfile* | grep -E "\.(py|md)$"

# Check GitHub Actions workflows
find .github -name "*.yml" -exec grep -l "\.py\|\.md" {} \;
```

#### Update Critical Production Scripts
- Update any systemd services or cron jobs
- Verify background process startup scripts
- Update monitoring dashboards that reference file paths

### Phase 4: Validation and Testing (45 minutes)

#### Post-Move Validation
```bash
# Test critical production systems
python operations/production/ps_hard_status_check.py
python operations/monitoring/ps_hard_status_dashboard.py --dry-run

# Verify demo systems still work
python demos/systems/demo_quantifier_system.py --test-mode

# Run basic tests
python -m pytest tests-root/standalone/ -v --tb=short

# Check documentation accessibility
ls documentation/summaries/ | head -5
ls documentation/reports/ | head -5
```

#### Rollback Plan (If Issues Found)
```bash
# Quick rollback procedure
rm -rf {demos,operations,experiments,documentation,build,tests-root}
cp -r "/media/nathan/Seagate Hub/Projects/logos-backup-"* .
# Restore from most recent backup
```

---

## ⚠️ Risk Mitigation Strategies

### High-Risk Files (Handle Carefully)
- `ps_hard_system_integration_v1.py` - Active production system
- `monitor_ps_hard_production.py` - Critical monitoring
- `live_monitoring_tripwires.py` - Safety system
- `run_ps_hard_daemon.py` - Background service

### Import Path Updates Required
Most Python scripts in root use relative imports. After moving:

1. **Update `sys.path` in moved scripts**:
   ```python
   import sys
   sys.path.insert(0, '/media/nathan/Seagate Hub/Projects/logos')
   ```

2. **Update shell script references**:
   ```bash
   # Old: python demo_quantifier_system.py
   # New: python demos/systems/demo_quantifier_system.py
   ```

3. **Update configuration files**:
   - Docker COPY commands
   - CI/CD pipeline references
   - Environment setup scripts

### Verification Steps
- [ ] All production dashboards accessible
- [ ] Background processes continue running
- [ ] Critical imports work from new locations
- [ ] Documentation links resolve correctly
- [ ] Docker builds succeed with new paths

---

## 📋 Completion Checklist

### Phase 1: Preparation
- [ ] Production systems verified stable
- [ ] Full backup created
- [ ] Running processes documented
- [ ] Critical imports tested
- [ ] New directories created

### Phase 2: File Movement
- [ ] Demo scripts moved to `demos/`
- [ ] Production systems moved to `operations/`
- [ ] Test files organized
- [ ] Experimental code moved to `experiments/`
- [ ] Documentation organized in `documentation/`
- [ ] Build artifacts moved to `build/`

### Phase 3: Path Updates
- [ ] Import references updated
- [ ] Docker/CI files updated
- [ ] Production scripts verified
- [ ] Configuration files updated

### Phase 4: Validation
- [ ] Production systems operational
- [ ] Demo scripts functional
- [ ] Tests passing
- [ ] Documentation accessible
- [ ] No broken imports detected

### Final Steps
- [ ] Update README.md with new structure
- [ ] Update CLAUDE.md with new paths
- [ ] Remove backup after 24h stability
- [ ] Document lessons learned

---

## 🎉 Expected Benefits Post-Cleanup

1. **Improved Developer Experience**: Clear separation of concerns, easier navigation
2. **Enhanced Maintainability**: Logical groupings make updates and debugging easier
3. **Better Production Safety**: Production scripts isolated from experimental code
4. **Cleaner Documentation**: Organized docs improve onboarding and reference
5. **Easier CI/CD**: Clear build artifacts and deployment script organization
6. **Reduced Cognitive Load**: Less overwhelming root directory for new contributors

---

**Next Steps**: Review this plan, verify production system stability, then execute Phase 1 preparation steps.