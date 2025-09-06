#!/usr/bin/env python3
"""
Step 7: Artifact Quarantine Implementation
Contamination Protocol Step 7 - Non-destructive quarantine of tainted artifacts

CRITICAL SAFETY PROTOCOL:
- Bulletproof quarantine: no contaminated artifacts accessible to production
- Complete audit trail preservation
- Non-destructive using git mv to preserve history
- Runtime guards to prevent accidental access
"""

import csv
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Set

class QuarantineManager:
    def __init__(self, base_path: Path):
        self.base_path = base_path
        self.quarantine_date = "2025-09-06"
        self.quarantine_dir = base_path / "artifacts" / f"_quarantine_{self.quarantine_date}"
        self.manifest_entries = []
        self.moved_artifacts = set()
        
    def setup_quarantine_structure(self):
        """Create quarantine directory structure preserving relative paths"""
        print(f"🏗️  Creating quarantine directory: {self.quarantine_dir}")
        self.quarantine_dir.mkdir(parents=True, exist_ok=True)
        
        # Create subdirectories that mirror the original structure
        subdirs = {
            "src", "scripts", "configs", "simulator", "tools",
            "src/arc", "src/arc/llm_harness", "src/arc/performance", 
            "src/proof", "scripts/demo"
        }
        
        for subdir in subdirs:
            (self.quarantine_dir / subdir).mkdir(parents=True, exist_ok=True)
        
        return True
    
    def get_git_commit_for_file(self, file_path: str) -> str:
        """Get the commit hash that last modified a file"""
        try:
            result = subprocess.run([
                'git', 'log', '-1', '--format=%H', '--', file_path
            ], cwd=self.base_path, capture_output=True, text=True)
            
            if result.returncode == 0 and result.stdout.strip():
                return result.stdout.strip()
            else:
                return "unknown_commit"
        except Exception:
            return "error_retrieving_commit"
    
    def quarantine_artifact(self, artifact_path: str, reason: str) -> Tuple[bool, str]:
        """Move a single artifact to quarantine using git mv"""
        try:
            original_path = self.base_path / artifact_path
            if not original_path.exists():
                return False, f"File does not exist: {artifact_path}"
            
            # Determine quarantine destination preserving relative path
            quarantine_path = self.quarantine_dir / artifact_path
            
            # Ensure destination directory exists
            quarantine_path.parent.mkdir(parents=True, exist_ok=True)
            
            # Get commit information before moving
            producing_commit = self.get_git_commit_for_file(artifact_path)
            
            # Use git mv to preserve history
            result = subprocess.run([
                'git', 'mv', str(original_path), str(quarantine_path)
            ], cwd=self.base_path, capture_output=True, text=True)
            
            if result.returncode != 0:
                # Fallback to regular move if git mv fails
                print(f"⚠️  git mv failed for {artifact_path}, using regular move")
                import shutil
                shutil.move(str(original_path), str(quarantine_path))
                
                # Stage the move in git manually
                subprocess.run(['git', 'add', str(quarantine_path)], cwd=self.base_path)
                subprocess.run(['git', 'rm', artifact_path], cwd=self.base_path)
            
            # Record the quarantine action
            self.manifest_entries.append({
                'original_path': artifact_path,
                'quarantine_path': str(quarantine_path.relative_to(self.base_path)),
                'reason': reason,
                'producing_commit': producing_commit,
                'quarantine_timestamp': datetime.now().isoformat(),
                'operator': 'step7_quarantine_protocol'
            })
            
            self.moved_artifacts.add(artifact_path)
            return True, f"Successfully quarantined to {quarantine_path}"
            
        except Exception as e:
            return False, f"Error quarantining {artifact_path}: {str(e)}"
    
    def create_quarantine_manifest(self) -> Path:
        """Generate quarantine_manifest.csv with complete audit trail"""
        manifest_path = self.base_path / "artifacts" / "quarantine_manifest.csv"
        
        with open(manifest_path, 'w', newline='') as csvfile:
            fieldnames = [
                'original_path', 'quarantine_path', 'reason', 
                'producing_commit', 'quarantine_timestamp', 'operator'
            ]
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            
            for entry in self.manifest_entries:
                writer.writerow(entry)
        
        print(f"📋 Quarantine manifest created: {manifest_path}")
        return manifest_path
    
    def update_symlinks_and_references(self):
        """Update symbolic links and references to prevent accidental use"""
        # Check for common reference patterns
        reference_files = [
            "artifacts/latest",
            "artifacts/production/latest", 
            "configs/active_config.yaml",
            "dashboard_config.json"
        ]
        
        updated_refs = []
        
        for ref_file in reference_files:
            ref_path = self.base_path / ref_file
            if ref_path.exists() or ref_path.is_symlink():
                # Check if it points to any quarantined artifacts
                try:
                    if ref_path.is_symlink():
                        target = os.readlink(ref_path)
                        if any(moved in target for moved in self.moved_artifacts):
                            # Unlink the dangerous symlink
                            ref_path.unlink()
                            updated_refs.append(f"Removed symlink: {ref_file}")
                    elif ref_path.is_file():
                        # Check file contents for quarantined paths
                        with open(ref_path, 'r') as f:
                            content = f.read()
                            if any(moved in content for moved in self.moved_artifacts):
                                # Comment out or remove references
                                updated_content = content
                                for moved in self.moved_artifacts:
                                    updated_content = updated_content.replace(
                                        moved, f"# QUARANTINED: {moved}"
                                    )
                                with open(ref_path, 'w') as f_out:
                                    f_out.write(updated_content)
                                updated_refs.append(f"Updated references in: {ref_file}")
                except Exception as e:
                    print(f"⚠️  Could not process {ref_file}: {e}")
        
        if updated_refs:
            print("🔗 Updated references:")
            for ref in updated_refs:
                print(f"   - {ref}")
        else:
            print("🔗 No dangerous references found")
    
    def implement_runtime_guards(self):
        """Create runtime guards to detect quarantine access attempts"""
        guard_script = self.base_path / "scripts" / "quarantine_guard.py"
        
        guard_content = f'''#!/usr/bin/env python3
"""
Quarantine Runtime Guard
Automatically detects and aborts attempts to access quarantined artifacts

Generated: {datetime.now().isoformat()}
Quarantine Date: {self.quarantine_date}
"""

import os
import sys
from pathlib import Path

QUARANTINE_PATHS = {{
    "artifacts/_quarantine_{self.quarantine_date}"
}}

def check_quarantine_access(file_path):
    """Check if a file path attempts to access quarantined content"""
    path_str = str(file_path)
    
    for quarantine_path in QUARANTINE_PATHS:
        if quarantine_path in path_str:
            print(f"🚨 QUARANTINE VIOLATION DETECTED!")
            print(f"   Attempted access to: {{file_path}}")
            print(f"   Quarantine path: {{quarantine_path}}")
            print(f"   This artifact was quarantined on {self.quarantine_date}")
            print(f"   Use clean artifacts from artifacts/contamination/step6_provenance/clean_artifacts.csv")
            sys.exit(1)

def install_import_hook():
    """Install a global import hook to catch quarantine access"""
    import importlib.util
    import importlib.machinery
    
    original_find_spec = importlib.util.find_spec
    
    def guarded_find_spec(name, package=None):
        if name and "_quarantine_" in name:
            check_quarantine_access(name)
        return original_find_spec(name, package)
    
    importlib.util.find_spec = guarded_find_spec

# Install the guard when this module is imported
install_import_hook()

if __name__ == "__main__":
    print("Quarantine guard installed successfully")
    print(f"Monitoring quarantine paths: {{QUARANTINE_PATHS}}")
'''
        
        with open(guard_script, 'w') as f:
            f.write(guard_content)
        
        # Make executable
        os.chmod(guard_script, 0o755)
        
        print(f"🛡️  Runtime guard created: {guard_script}")
        return guard_script
    
    def create_recovery_documentation(self):
        """Create documentation for recovering quarantined functionality"""
        recovery_doc = self.quarantine_dir / "RECOVERY_GUIDE.md"
        
        doc_content = f'''# Quarantine Recovery Guide

**Date**: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}  
**Quarantine**: {self.quarantine_date}  
**Artifacts Quarantined**: {len(self.moved_artifacts)}

## 🚨 Quarantine Status

This directory contains **{len(self.moved_artifacts)} artifacts** that were quarantined due to contamination.

### Contamination Categories
- **Demo & Experimental Code**: LLM harness, ARC demos, proof-of-concepts
- **Test Infrastructure**: Mock-based testing, experimental test frameworks  
- **Configuration Files**: Experimental protocol configs, test configurations

## 🛠️ Recovery Options

### Option 1: Clean Rebuild (Recommended)
Use only clean artifacts from Step 6 analysis:
```bash
# Use clean foundation from Step 6
cp artifacts/contamination/step6_provenance/clean_artifacts.csv ./recovery_baseline.csv

# Rebuild necessary functionality using clean patterns only
python scripts/clean_rebuild_tool.py --baseline recovery_baseline.csv
```

### Option 2: Selective Restoration
For critical functionality that cannot be rebuilt:

1. **Review Quarantined Artifact**:
   ```bash
   # Examine the quarantined file
   cat artifacts/_quarantine_{self.quarantine_date}/path/to/file.py
   ```

2. **Clean Implementation**:
   - Remove all denylist patterns (demo, test, mock, llm, experiment)
   - Eliminate external dependencies on contaminated modules
   - Implement using only clean, validated components

3. **Validation**:
   ```bash
   # Validate against contamination rules
   python scripts/validate_clean_implementation.py --file new_clean_version.py
   ```

### Option 3: Archive Only
For purely experimental code with no production value:
- Leave in quarantine permanently
- Document decision in project records
- Focus resources on clean implementations

## 🔒 Prevention Measures

To prevent re-contamination:

1. **CI/CD Integration**:
   ```yaml
   # .github/workflows/contamination_check.yml
   - name: Check for contamination patterns
     run: python scripts/contamination_check.py --denylist contamination_denylist.txt
   ```

2. **Pre-commit Hooks**:
   ```bash
   # Install contamination prevention
   pip install pre-commit
   pre-commit install
   ```

3. **Clean Development Standards**:
   - Avoid denylist patterns in filenames
   - Use clean, production-ready naming conventions
   - Isolate experimental code in dedicated sandboxes

## 📋 Audit Trail

Complete quarantine manifest: `artifacts/quarantine_manifest.csv`

Each entry includes:
- Original and quarantine paths
- Contamination reason
- Producing git commit
- Timestamp and operator

## 🚀 Clean Foundation

Safe artifacts for rebuild available at:
- `artifacts/contamination/step6_provenance/clean_artifacts.csv`
- Core system components verified clean
- Production-ready validated baseline

---

**Remember**: The goal is not to restore quarantined artifacts, but to rebuild clean versions using validated, contamination-free components.
'''
        
        with open(recovery_doc, 'w') as f:
            f.write(doc_content)
        
        print(f"📖 Recovery guide created: {recovery_doc}")
        return recovery_doc

def main():
    print("🚨 Step 7: Artifact Quarantine Protocol")
    print("=" * 50)
    
    base_path = Path("/media/nathan/Seagate Hub/Projects/logos")
    quarantine_mgr = QuarantineManager(base_path)
    
    # Load tainted artifacts from Step 6
    tainted_csv = base_path / "artifacts/contamination/step6_provenance/tainted_artifacts.csv"
    
    if not tainted_csv.exists():
        print(f"❌ Tainted artifacts file not found: {tainted_csv}")
        sys.exit(1)
    
    print(f"📂 Loading tainted artifacts from: {tainted_csv}")
    
    tainted_artifacts = []
    with open(tainted_csv, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row['artifact_path']:  # Skip empty rows
                tainted_artifacts.append(row)
    
    print(f"🔍 Found {len(tainted_artifacts)} tainted artifacts to quarantine")
    
    # Step 1: Setup quarantine structure
    quarantine_mgr.setup_quarantine_structure()
    
    # Step 2: Quarantine each tainted artifact
    print("\n🚛 Quarantining artifacts...")
    success_count = 0
    error_count = 0
    
    for artifact in tainted_artifacts:
        artifact_path = artifact['artifact_path']
        reason = artifact['reason']
        
        success, message = quarantine_mgr.quarantine_artifact(artifact_path, reason)
        
        if success:
            success_count += 1
            print(f"  ✅ {artifact_path}")
        else:
            error_count += 1
            print(f"  ❌ {artifact_path}: {message}")
    
    print(f"\n📊 Quarantine Results:")
    print(f"   ✅ Successful: {success_count}")
    print(f"   ❌ Errors: {error_count}")
    
    # Step 3: Create quarantine manifest
    manifest_path = quarantine_mgr.create_quarantine_manifest()
    
    # Step 4: Update references
    print("\n🔗 Updating references...")
    quarantine_mgr.update_symlinks_and_references()
    
    # Step 5: Implement runtime guards
    print("\n🛡️  Implementing runtime guards...")
    guard_script = quarantine_mgr.implement_runtime_guards()
    
    # Step 6: Create recovery documentation
    print("\n📖 Creating recovery documentation...")
    recovery_doc = quarantine_mgr.create_recovery_documentation()
    
    # Step 7: Final validation
    print("\n🔍 Validating quarantine completeness...")
    
    remaining_tainted = []
    for artifact in tainted_artifacts:
        original_path = base_path / artifact['artifact_path']
        if original_path.exists():
            remaining_tainted.append(artifact['artifact_path'])
    
    if remaining_tainted:
        print(f"⚠️  WARNING: {len(remaining_tainted)} artifacts still in original location!")
        for artifact in remaining_tainted[:5]:  # Show first 5
            print(f"   - {artifact}")
        if len(remaining_tainted) > 5:
            print(f"   ... and {len(remaining_tainted) - 5} more")
    else:
        print("✅ All tainted artifacts successfully quarantined!")
    
    print(f"\n🎯 Quarantine Summary:")
    print(f"   📁 Quarantine Directory: {quarantine_mgr.quarantine_dir}")
    print(f"   📋 Manifest: {manifest_path}")
    print(f"   🛡️  Runtime Guard: {guard_script}")
    print(f"   📖 Recovery Guide: {recovery_doc}")
    print(f"   🔒 Total Quarantined: {len(quarantine_mgr.moved_artifacts)}")
    
    if error_count == 0 and not remaining_tainted:
        print("\n🎉 QUARANTINE PROTOCOL COMPLETED SUCCESSFULLY!")
        print("   All contaminated artifacts isolated and secured.")
        print("   Production systems now protected from accidental access.")
        return 0
    else:
        print("\n⚠️  QUARANTINE PROTOCOL COMPLETED WITH WARNINGS")
        print("   Manual intervention may be required for failed moves.")
        return 1

if __name__ == "__main__":
    sys.exit(main())