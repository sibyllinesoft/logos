# Attic - Quarantined Files

This directory contains files that were moved during repository cleanup but preserved for safety.

## Contents

- `reports/` - Implementation reports, deployment guides, and validation summaries that cluttered the root
- Files can be restored if needed, but should generally remain here for 1-2 releases

## Restoration Process

If you need to restore any file:

```bash
# To restore a specific file
git mv attic/reports/FILENAME.md ./

# To check when it was moved
git log --follow attic/reports/FILENAME.md
```

## Cleanup Schedule

- These files will be considered for deletion after V10 release
- High-value documentation should be integrated into proper `/docs` structure instead of restored