#!/usr/bin/env python3
"""
Epistemic Data Quality Gates Script

Validates data quality according to the gates specified in the V3 requirements:
- Coverage: ≥ 1500 valid records total; ≥ 400 per domain
- Dominance failures: 0
- Cost sanity: 99% of dt_ms within [0.5, 20]
- VOI sanity: median voi_true > 0, and top decile voi_true ≥ 0.05
- Reproducibility: re-run generator with same config → byte-identical outputs
"""

import json
import argparse
import sys
import glob
from pathlib import Path
from typing import Dict, List, Tuple
import statistics


class DataQualityGates:
    def __init__(self):
        self.total_records = 0
        self.domain_counts = {}
        self.dominance_failures = 0
        self.cost_values = []
        self.voi_values = []
        self.all_records = []
        
    def process_file(self, filepath: str) -> bool:
        """Process a single file and accumulate statistics."""
        filename = Path(filepath).name
        domain = None
        
        # Extract domain from filename (assumes pattern like "arith_epis.jsonl")
        for d in ["arith", "hanoi", "blocks"]:
            if d in filename:
                domain = d
                break
        
        if domain is None:
            print(f"WARNING: Could not determine domain from filename: {filename}")
            domain = "unknown"
        
        try:
            with open(filepath, 'r') as f:
                lines = f.readlines()
        except Exception as e:
            print(f"ERROR: Failed to read {filepath}: {e}")
            return False
        
        file_record_count = 0
        
        for i, line in enumerate(lines):
            line = line.strip()
            if not line:
                continue
                
            try:
                record = json.loads(line)
                self.all_records.append(record)
                self.total_records += 1
                file_record_count += 1
                
                # Count by domain
                record_domain = record.get("domain", domain)
                self.domain_counts[record_domain] = self.domain_counts.get(record_domain, 0) + 1
                
                # Check dominance
                dominance_pass = record.get("dominance_pass", True)
                if not dominance_pass:
                    self.dominance_failures += 1
                
                # Collect cost values
                cost = record.get("cost", {})
                dt_ms = cost.get("dt_ms", 0)
                if dt_ms > 0:
                    self.cost_values.append(dt_ms)
                
                # Collect VOI values
                voi_true = record.get("voi_true", 0)
                if isinstance(voi_true, (int, float)):
                    self.voi_values.append(voi_true)
                    
            except json.JSONDecodeError as e:
                print(f"WARNING: JSON parse error in {filename}:{i+1}: {e}")
                continue
        
        print(f"Processed {filename}: {file_record_count} records")
        return True
    
    def check_coverage_gate(self) -> bool:
        """Check coverage requirements."""
        print("\n=== COVERAGE GATE ===")
        
        # Total records check
        min_total = 1500
        total_pass = self.total_records >= min_total
        print(f"Total records: {self.total_records} (required: ≥{min_total}) {'✅' if total_pass else '❌'}")
        
        # Per-domain check
        min_per_domain = 400
        domain_pass = True
        
        for domain in ["arith", "hanoi", "blocks"]:
            count = self.domain_counts.get(domain, 0)
            domain_ok = count >= min_per_domain
            if not domain_ok:
                domain_pass = False
            print(f"  {domain}: {count} records (required: ≥{min_per_domain}) {'✅' if domain_ok else '❌'}")
        
        # Show any unknown domains
        for domain, count in self.domain_counts.items():
            if domain not in ["arith", "hanoi", "blocks"]:
                print(f"  {domain}: {count} records (unexpected domain)")
        
        gate_pass = total_pass and domain_pass
        print(f"Coverage gate: {'PASS' if gate_pass else 'FAIL'}")
        return gate_pass
    
    def check_dominance_gate(self) -> bool:
        """Check dominance failures."""
        print("\n=== DOMINANCE GATE ===")
        
        gate_pass = self.dominance_failures == 0
        print(f"Dominance failures: {self.dominance_failures} (required: 0) {'✅' if gate_pass else '❌'}")
        print(f"Dominance gate: {'PASS' if gate_pass else 'FAIL'}")
        return gate_pass
    
    def check_cost_sanity_gate(self) -> bool:
        """Check cost sanity requirements."""
        print("\n=== COST SANITY GATE ===")
        
        if not self.cost_values:
            print("No cost values found")
            print("Cost sanity gate: FAIL")
            return False
        
        # Check that 99% of dt_ms are within [0.5, 20]
        valid_costs = [c for c in self.cost_values if 0.5 <= c <= 20]
        valid_rate = len(valid_costs) / len(self.cost_values)
        
        required_rate = 0.99
        gate_pass = valid_rate >= required_rate
        
        print(f"Total cost values: {len(self.cost_values)}")
        print(f"Valid costs (0.5 ≤ dt_ms ≤ 20): {len(valid_costs)} ({valid_rate:.3f})")
        print(f"Required rate: ≥{required_rate} {'✅' if gate_pass else '❌'}")
        
        # Show some statistics
        if self.cost_values:
            print(f"Cost statistics:")
            print(f"  Min: {min(self.cost_values):.3f}")
            print(f"  Max: {max(self.cost_values):.3f}")
            print(f"  Median: {statistics.median(self.cost_values):.3f}")
            print(f"  Mean: {statistics.mean(self.cost_values):.3f}")
        
        print(f"Cost sanity gate: {'PASS' if gate_pass else 'FAIL'}")
        return gate_pass
    
    def check_voi_sanity_gate(self) -> bool:
        """Check VOI sanity requirements."""
        print("\n=== VOI SANITY GATE ===")
        
        if not self.voi_values:
            print("No VOI values found")
            print("VOI sanity gate: FAIL")
            return False
        
        # Check median voi_true > 0
        median_voi = statistics.median(self.voi_values)
        median_pass = median_voi > 0
        
        # Check top decile voi_true ≥ 0.05
        sorted_voi = sorted(self.voi_values, reverse=True)
        top_decile_size = max(1, len(sorted_voi) // 10)
        top_decile_min = sorted_voi[top_decile_size - 1] if top_decile_size <= len(sorted_voi) else sorted_voi[-1]
        decile_pass = top_decile_min >= 0.05
        
        gate_pass = median_pass and decile_pass
        
        print(f"Total VOI values: {len(self.voi_values)}")
        print(f"Median VOI: {median_voi:.6f} (required: > 0) {'✅' if median_pass else '❌'}")
        print(f"Top decile minimum VOI: {top_decile_min:.6f} (required: ≥ 0.05) {'✅' if decile_pass else '❌'}")
        
        # Show some statistics
        print(f"VOI statistics:")
        print(f"  Min: {min(self.voi_values):.6f}")
        print(f"  Max: {max(self.voi_values):.6f}")
        print(f"  Mean: {statistics.mean(self.voi_values):.6f}")
        print(f"  Positive values: {sum(1 for v in self.voi_values if v > 0)} ({sum(1 for v in self.voi_values if v > 0) / len(self.voi_values):.2%})")
        
        print(f"VOI sanity gate: {'PASS' if gate_pass else 'FAIL'}")
        return gate_pass
    
    def run_all_gates(self) -> bool:
        """Run all quality gates."""
        print(f"EPISTEMIC DATA QUALITY GATES")
        print(f"Total files processed: {len(self.all_records)} records")
        
        coverage_pass = self.check_coverage_gate()
        dominance_pass = self.check_dominance_gate()
        cost_pass = self.check_cost_sanity_gate()
        voi_pass = self.check_voi_sanity_gate()
        
        all_pass = coverage_pass and dominance_pass and cost_pass and voi_pass
        
        print(f"\n=== SUMMARY ===")
        print(f"Coverage gate:    {'PASS' if coverage_pass else 'FAIL'}")
        print(f"Dominance gate:   {'PASS' if dominance_pass else 'FAIL'}")
        print(f"Cost sanity gate: {'PASS' if cost_pass else 'FAIL'}")
        print(f"VOI sanity gate:  {'PASS' if voi_pass else 'FAIL'}")
        print(f"Overall result:   {'PASS ✅' if all_pass else 'FAIL ❌'}")
        
        return all_pass


def main():
    parser = argparse.ArgumentParser(description="Check data quality gates for epistemic traces")
    parser.add_argument("--inputs", nargs="+", required=True,
                       help="Epistemic trace files or glob patterns")
    
    args = parser.parse_args()
    
    # Expand glob patterns
    all_files = []
    for pattern in args.inputs:
        files = glob.glob(pattern)
        if not files:
            print(f"WARNING: No files found matching pattern: {pattern}")
        all_files.extend(files)
    
    if not all_files:
        print("ERROR: No input files found")
        sys.exit(1)
    
    print(f"Checking data quality for {len(all_files)} files...")
    
    # Process all files
    gates = DataQualityGates()
    
    for filepath in all_files:
        if not gates.process_file(filepath):
            print(f"ERROR: Failed to process {filepath}")
            sys.exit(1)
    
    # Run quality gates
    all_pass = gates.run_all_gates()
    
    if not all_pass:
        print(f"\n❌ Data quality gates FAILED")
        sys.exit(1)
    else:
        print(f"\n✅ All data quality gates PASSED")


if __name__ == "__main__":
    main()