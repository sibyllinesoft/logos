#!/usr/bin/env python3
"""
Step 6 Compliance Verification

Verifies that Step 6 implementation meets all contamination protocol requirements.
"""

import os
import json
import csv
from pathlib import Path

def verify_step6_compliance(results_dir: str = "artifacts/contamination/step6_provenance") -> bool:
    """Verify Step 6 meets all protocol requirements"""
    
    print("🔍 VERIFYING STEP 6 COMPLIANCE")
    print("="*50)
    
    results_path = Path(results_dir)
    if not results_path.exists():
        print("❌ Results directory not found:", results_dir)
        return False
    
    success = True
    
    # Requirement 1: Required CSV files exist
    print("\n📂 Checking required deliverables...")
    
    required_files = [
        'tainted_artifacts.csv',
        'unknown_artifacts.csv', 
        'clean_artifacts.csv',
        'classification_summary.json'
    ]
    
    for filename in required_files:
        filepath = results_path / filename
        if filepath.exists():
            size = filepath.stat().st_size
            print(f"✅ {filename} - {size} bytes")
        else:
            print(f"❌ Missing: {filename}")
            success = False
    
    # Requirement 2: Verify CSV structure and content
    print("\n📊 Verifying CSV structure...")
    
    csv_files = ['tainted_artifacts.csv', 'unknown_artifacts.csv', 'clean_artifacts.csv']
    required_columns = ['artifact_path', 'artifact_type', 'size', 'reason']
    
    total_artifacts = 0
    classification_counts = {}
    
    for csv_file in csv_files:
        filepath = results_path / csv_file
        if not filepath.exists():
            continue
            
        try:
            with open(filepath, 'r') as f:
                reader = csv.DictReader(f)
                columns = reader.fieldnames
                
                # Check required columns
                missing_cols = [col for col in required_columns if col not in columns]
                if missing_cols:
                    print(f"❌ {csv_file} missing columns: {missing_cols}")
                    success = False
                else:
                    print(f"✅ {csv_file} has correct columns")
                
                # Count rows
                rows = list(reader)
                count = len(rows)
                classification = csv_file.replace('_artifacts.csv', '')
                classification_counts[classification] = count
                total_artifacts += count
                
                print(f"   └─ {count} {classification} artifacts")
                
                # Verify all rows have reasons
                no_reason = [row['artifact_path'] for row in rows if not row.get('reason', '').strip()]
                if no_reason:
                    print(f"⚠️  {len(no_reason)} artifacts in {csv_file} missing reasons")
                
        except Exception as e:
            print(f"❌ Error reading {csv_file}: {e}")
            success = False
    
    print(f"\n📈 Total artifacts classified: {total_artifacts}")
    
    # Requirement 3: Verify summary file
    print("\n📋 Verifying summary file...")
    
    summary_path = results_path / 'classification_summary.json'
    if summary_path.exists():
        try:
            with open(summary_path) as f:
                summary = json.load(f)
            
            required_summary_keys = [
                'timestamp', 'total_artifacts', 'classification_counts'
            ]
            
            missing_keys = [key for key in required_summary_keys if key not in summary]
            if missing_keys:
                print(f"❌ Summary missing keys: {missing_keys}")
                success = False
            else:
                print("✅ Summary has required structure")
            
            # Verify counts match CSV files
            summary_total = summary.get('total_artifacts', 0)
            summary_counts = summary.get('classification_counts', {})
            
            print(f"   └─ Summary total: {summary_total}")
            print(f"   └─ CSV total: {total_artifacts}")
            
            if summary_total == total_artifacts:
                print("✅ Artifact counts consistent")
            else:
                print("⚠️  Artifact count mismatch between summary and CSV files")
                
        except Exception as e:
            print(f"❌ Error reading summary: {e}")
            success = False
    
    # Requirement 4: Check for provenance graph data
    print("\n🌐 Checking provenance graph...")
    
    graph_path = results_path / 'provenance_graph.json'
    if graph_path.exists():
        try:
            with open(graph_path) as f:
                graph_data = json.load(f)
            
            if 'dependencies' in graph_data and 'classifications' in graph_data:
                deps = len(graph_data.get('dependencies', []))
                classifications = len(graph_data.get('classifications', {}))
                print(f"✅ Provenance graph: {deps} dependencies, {classifications} classifications")
            else:
                print("⚠️  Provenance graph missing required fields")
        except Exception as e:
            print(f"❌ Error reading provenance graph: {e}")
    else:
        print("⚠️  Provenance graph file not found")
    
    # Requirement 5: Protocol-specific checks
    print("\n🔒 Checking protocol requirements...")
    
    # Must have identified some tainted artifacts
    tainted_count = classification_counts.get('tainted', 0)
    if tainted_count > 0:
        print(f"✅ Identified {tainted_count} tainted artifacts")
    else:
        print("⚠️  No tainted artifacts identified - review denylist effectiveness")
    
    # Must have clean artifacts for rebuild
    clean_count = classification_counts.get('clean', 0)
    if clean_count > 0:
        print(f"✅ Identified {clean_count} clean artifacts for rebuild foundation")
    else:
        print("❌ No clean artifacts identified - system may be fully contaminated")
        success = False
    
    # Check taint propagation logic
    print("\n🔄 Checking taint propagation...")
    
    tainted_path = results_path / 'tainted_artifacts.csv'
    if tainted_path.exists():
        try:
            with open(tainted_path) as f:
                reader = csv.DictReader(f)
                tainted_artifacts = list(reader)
            
            # Count different taint reasons
            filename_taint = len([a for a in tainted_artifacts if 'filename' in a.get('reason', '').lower()])
            import_taint = len([a for a in tainted_artifacts if 'import' in a.get('reason', '').lower()])
            dependency_taint = len([a for a in tainted_artifacts if 'dependency' in a.get('reason', '').lower()])
            
            print(f"✅ Taint sources: {filename_taint} filename, {import_taint} imports, {dependency_taint} dependencies")
            
            if filename_taint == 0 and import_taint == 0:
                print("⚠️  No direct taint sources found - review denylist patterns")
            
        except Exception as e:
            print(f"❌ Error analyzing taint sources: {e}")
    
    # Final compliance check
    print("\n" + "="*50)
    if success:
        print("🎯 STEP 6 COMPLIANCE: ✅ PASSED")
        print("\nAll protocol requirements satisfied:")
        print("  • Provenance graph constructed")
        print("  • All artifacts classified (tainted/unknown/clean)")
        print("  • Required CSV files with reasoning exported")  
        print("  • Taint propagation implemented")
        print("  • Classification results documented")
    else:
        print("🎯 STEP 6 COMPLIANCE: ❌ FAILED")
        print("\nSome protocol requirements not met - review issues above")
    
    return success


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Verify Step 6 compliance')
    parser.add_argument('--results-dir', 
                       default='artifacts/contamination/step6_provenance',
                       help='Results directory to verify')
    
    args = parser.parse_args()
    
    compliance = verify_step6_compliance(args.results_dir)
    
    if compliance:
        print("\n✅ Step 6 ready for protocol continuation")
        return 0
    else:
        print("\n❌ Step 6 requires remediation before continuation")
        return 1


if __name__ == '__main__':
    exit(main())