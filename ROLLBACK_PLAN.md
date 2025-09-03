# Rollback Plan & Release Strategy

## Overview

This document provides comprehensive rollback procedures and release strategy for the repository cleanup and unified interface implementation. All changes have been designed to be reversible.

## Quick Rollback (Emergency)

If immediate rollback to pre-cleanup state is needed:

```bash
# Emergency rollback to tagged safe state
git reset --hard pre-cleanup-SAFEPOINT-20250902
git push --force-with-lease origin main

# OR restore from the committed safe state  
git reset --hard 5c3d610  # pre-cleanup commit
git push --force-with-lease origin main
```

⚠️ **WARNING**: This will lose all cleanup work. Use only in emergencies.

## Gradual Rollback Options

### Option 1: Revert Specific Components

Individual components can be rolled back independently:

```bash
# Rollback unified interfaces (keep file organization)
git rm src/gatekeeper_unified.py src/lrm_unified.py src/config_base.py
git mv attic/scripts/gatekeeper_v*.py scripts/
git commit -m "Rollback: Restore individual gatekeeper versions"

# Rollback file organization (restore to root directory)
for file in $(find attic/scripts/ -name "*.py"); do
    git mv "$file" "$(basename "$file")"
done
git commit -m "Rollback: Restore files to root directory"
```

### Option 2: Selective Restoration

Restore specific legacy components while keeping improvements:

```bash
# Keep unified interfaces but restore legacy scripts for compatibility
cp attic/scripts/gatekeeper_v4.py scripts/
cp attic/scripts/train_lrm_v2.py scripts/  
git add scripts/gatekeeper_v4.py scripts/train_lrm_v2.py
git commit -m "Restore legacy scripts for compatibility"
```

### Option 3: Configuration Rollback

Restore original configuration files:

```bash
# Restore versioned configs
git mv attic/configs/v*_*.yaml configs/
git commit -m "Restore versioned configuration files"
```

## File Location Reference

### Current → Original Mapping

| Current Location | Original Location | Rollback Command |
|-----------------|-------------------|------------------|
| `src/gatekeeper_unified.py` | N/A (new file) | `git rm src/gatekeeper_unified.py` |
| `src/lrm_unified.py` | N/A (new file) | `git rm src/lrm_unified.py` |  
| `src/config_base.py` | N/A (new file) | `git rm src/config_base.py` |
| `attic/scripts/gatekeeper_v*.py` | `scripts/gatekeeper_v*.py` | `git mv attic/scripts/gatekeeper_v*.py scripts/` |
| `attic/configs/v*_*.yaml` | `configs/v*_*.yaml` | `git mv attic/configs/v*_*.yaml configs/` |
| `examples/*.py` | `demo_*.py` (root) | `for f in examples/*.py; do git mv "$f" "./$(basename "$f")"; done` |
| `tests/*.py` | `test_*.py` (root) | `for f in tests/*.py; do git mv "$f" "./$(basename "$f")"; done` |

## Testing Rollback Procedures

### Pre-rollback Validation

Before executing any rollback:

```bash
# 1. Create rollback checkpoint
git tag rollback-checkpoint-$(date +%Y%m%d-%H%M%S)

# 2. Verify current state
python examples/test_unified_interfaces.py

# 3. Document current metrics
echo "Pre-rollback state:" > rollback-log.txt
ls -la | wc -l >> rollback-log.txt  
find . -name "*.py" | wc -l >> rollback-log.txt
```

### Post-rollback Validation

After rollback execution:

```bash
# 1. Verify file structure matches expected state
ls -la scripts/gatekeeper_v*.py  # Should exist if rolling back gatekeepers
ls -la src/gatekeeper_unified.py  # Should not exist if fully rolled back

# 2. Test basic functionality
python scripts/gatekeeper_v9.py --help  # Should work
python -c "import src.gatekeeper_unified"  # Should fail if rolled back

# 3. Run existing tests
python -m pytest tests/ -v --tb=short
```

## Component-Specific Rollback

### Unified Gatekeeper Rollback

```bash
# Remove unified gatekeeper
git rm src/gatekeeper_unified.py

# Restore individual versions
git mv attic/scripts/gatekeeper_v2.py scripts/
git mv attic/scripts/gatekeeper_v4.py scripts/
git mv attic/scripts/gatekeeper_v5.py scripts/  
# Note: gatekeeper_v9.py already in scripts/

# Update imports in dependent files
grep -r "from src.gatekeeper_unified" . --include="*.py" | \
  cut -d: -f1 | xargs sed -i 's/from src.gatekeeper_unified/from scripts.gatekeeper_v9/'

git add -A
git commit -m "Rollback: Remove unified gatekeeper, restore individual versions"
```

### LRM Unified Rollback

```bash
# Remove unified LRM interface
git rm src/lrm_unified.py

# Restore individual training scripts
git mv attic/scripts/train_lrm_v*.py scripts/
git mv attic/scripts/eval_lrm_v*.py scripts/

git add -A
git commit -m "Rollback: Remove unified LRM, restore individual training scripts"
```

### Configuration Framework Rollback

```bash
# Remove configuration base
git rm src/config_base.py
git rm docs/adr/001-configuration-convergence.md

# Update files that import config_base
find . -name "*.py" -exec grep -l "from.*config_base" {} \; | \
  xargs sed -i '/from.*config_base/d'

git add -A
git commit -m "Rollback: Remove configuration framework"
```

## Release Strategy

### Phase 1: Soft Release (Current)

- ✅ All cleanup completed
- ✅ Unified interfaces implemented  
- ✅ Backward compatibility maintained
- ✅ CI/CD pipeline established
- ✅ Quality gates enforced

**Deployment**: Changes are ready but legacy interfaces remain available

### Phase 2: Transition Period (Next 30 days)

1. **Monitor usage patterns**
   ```bash
   # Track which interfaces are being used
   grep -r "gatekeeper_v[2-8]" . --include="*.py" | wc -l
   grep -r "gatekeeper_unified" . --include="*.py" | wc -l
   ```

2. **Gradual migration**
   - Update examples to use unified interfaces
   - Add deprecation warnings to legacy versions  
   - Document migration path

3. **Performance monitoring**
   - Track CI/CD pipeline success rates
   - Monitor unified interface performance
   - Validate quality gate effectiveness

### Phase 3: Legacy Removal (After 30 days)

Only if Phase 2 monitoring shows:
- ✅ No active usage of legacy interfaces
- ✅ CI/CD pipeline stable (>95% success rate)
- ✅ No performance regressions
- ✅ Community/team approval

```bash
# Final cleanup - remove legacy code
rm -rf attic/scripts/gatekeeper_v[2-8].py
rm -rf attic/scripts/train_lrm_v[2-4]*.py
rm -rf attic/configs/v[2-8]_*.yaml

# Create final archive
tar -czf legacy-archive-$(date +%Y%m%d).tar.gz attic/
git rm -rf attic/
git commit -m "Final cleanup: Archive and remove legacy code"
```

## Monitoring & Alerting

### Key Metrics to Monitor

1. **Functionality Metrics**
   - Unified interface usage rates
   - Legacy interface usage (should decline)
   - Error rates in CI/CD pipeline
   - Test success rates

2. **Performance Metrics**
   - Configuration loading time
   - Gatekeeper validation performance
   - Memory usage of unified interfaces

3. **Quality Metrics**
   - Code coverage percentage
   - Documentation coverage
   - Security scan results

### Alert Conditions

Trigger rollback consideration if:
- CI/CD pipeline success rate < 90% for 3 consecutive days
- Unified interface error rate > 5%
- Performance regression > 20% compared to baseline
- Critical functionality broken for > 4 hours

## Communication Plan

### Internal Team

1. **Pre-deployment**
   - ✅ All changes documented
   - ✅ Rollback procedures tested
   - ✅ Team briefed on new interfaces

2. **During transition**
   - Weekly status updates
   - Performance metrics shared
   - Issue tracking and resolution

3. **Post-deployment**
   - Success metrics documentation
   - Lessons learned session
   - Process improvements

### External Users (if applicable)

1. **Migration guide** - document path from legacy to unified interfaces
2. **Deprecation timeline** - clear schedule for legacy removal
3. **Support channels** - dedicated help for migration issues

## Rollback Decision Matrix

| Issue Severity | Time Threshold | Action | Authority Required |
|---------------|---------------|--------|-------------------|
| **Critical** - System broken | Immediate | Emergency rollback | Lead Developer |
| **High** - Major functionality impaired | 4 hours | Targeted rollback | Team consensus |
| **Medium** - Performance degraded | 24 hours | Investigation first | Team lead |
| **Low** - Minor issues | 1 week | Fix in place | Developer judgment |

## Success Criteria

The cleanup and unified interface implementation is considered successful when:

1. **All CI/CD quality gates pass consistently** (>95% success rate)
2. **Unified interfaces are actively used** (>80% of new code)
3. **No critical functionality regressions** (all core features work)
4. **Performance is maintained or improved** (no >10% degradation)
5. **Documentation is comprehensive** (>90% coverage)
6. **Team is productive** (development velocity maintained)

## Emergency Contacts

- **Primary**: Repository maintainer
- **Secondary**: DevOps team lead  
- **Escalation**: Technical director

## Final Notes

This rollback plan prioritizes:
1. **Safety first** - always have a way back
2. **Minimal disruption** - gradual transition over big bang
3. **Evidence-based decisions** - monitor metrics before changes
4. **Clear communication** - everyone knows the plan and status

All rollback procedures have been designed to be executed quickly under pressure while preserving data integrity and team productivity.