#!/usr/bin/env python3
"""
Demo script showing how to run ARC evaluation with AB/BA protocol.

This demonstrates the complete workflow:
1. Run evaluation with arc_eval_run.py
2. Generate statistical report with arc_eval_report.py
3. View results and compliance status

Usage:
    python scripts/demo_arc_evaluation.py
"""

import subprocess
import json
import sys
from pathlib import Path
import tempfile
import yaml

def create_demo_config():
    """Create a minimal demo configuration for testing."""
    demo_config = {
        'version': '1.0',
        'description': 'Demo ARC evaluation configuration',
        'global': {
            'max_attempts_per_task': 2,
            'timeout_per_attempt': 5,
            'frontier_llm_baseline': 'claude-3-5-sonnet',
            'target_failure_rate': 0.5
        },
        'mini_arc': {
            'description': 'Demo Mini-ARC tasks',
            'tasks': [
                {
                    'id': 'demo_001',
                    'name': 'pattern_completion',
                    'mode': 'relational',
                    'difficulty': 'medium',
                    'd_phi': 2,
                    'm_phi': 3,
                    'description': 'Simple pattern completion task',
                    'grid_size': [5, 5],
                    'expected_lrm_success': True,
                    'expected_frontier_failure': True
                },
                {
                    'id': 'demo_002',
                    'name': 'size_generalization',
                    'mode': 'size_ood',
                    'difficulty': 'medium',
                    'd_phi': 1,
                    'm_phi': 4,
                    'description': 'Size generalization task',
                    'grid_size': [5, 5],
                    'expected_lrm_success': True,
                    'expected_frontier_failure': True
                }
            ]
        },
        'arc_agi_1': {
            'description': 'Demo ARC-AGI-1 tasks',
            'tasks': []
        },
        'holdout': {
            'description': 'Demo holdout tasks',
            'variants': {}
        },
        'evaluation': {
            'success_criteria': {
                'lrm_pass_rate': 0.8,
                'frontier_fail_rate': 0.5
            },
            'ece_threshold': 0.5,
            'memory_threshold': 0.9
        },
        'budgets': {
            'mini_arc': {
                'max_time_per_task': 10,
                'max_attempts': 2
            },
            'arc_agi_1': {
                'max_time_per_task': 15,
                'max_attempts': 2
            },
            'holdout': {
                'max_time_per_task': 12,
                'max_attempts': 2
            }
        }
    }
    return demo_config


def run_demo():
    """Run the complete ARC evaluation demo."""
    print("🚀 ARC Evaluation Demo")
    print("="*50)
    
    project_root = Path(__file__).parent.parent
    
    # Create temporary configuration file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        yaml.dump(create_demo_config(), f)
        demo_config_path = f.name
    
    try:
        # Step 1: Run evaluation
        print("\n📊 Step 1: Running ARC evaluation...")
        eval_output = project_root / "artifacts" / "demo_arc_eval.json"
        eval_output.parent.mkdir(parents=True, exist_ok=True)
        
        eval_cmd = [
            sys.executable, str(project_root / "scripts" / "arc_eval_run.py"),
            "--config", demo_config_path,
            "--arms", "LRM", "LLM",
            "--abba",
            "--attempts", "2",
            "--output", str(eval_output),
            "--verbose"
        ]
        
        print(f"Running: {' '.join(eval_cmd)}")
        eval_result = subprocess.run(eval_cmd, capture_output=True, text=True)
        
        if eval_result.returncode == 0:
            print("✅ Evaluation completed successfully!")
            print(f"Results saved to: {eval_output}")
        else:
            print(f"❌ Evaluation failed with return code {eval_result.returncode}")
            print(f"STDOUT: {eval_result.stdout}")
            print(f"STDERR: {eval_result.stderr}")
            return False
        
        # Step 2: Generate report
        print("\n📈 Step 2: Generating statistical report...")
        report_output = project_root / "artifacts" / "reports" / "demo_arc_eval.md"
        json_output = project_root / "artifacts" / "reports" / "demo_arc_eval.json"
        report_output.parent.mkdir(parents=True, exist_ok=True)
        
        report_cmd = [
            sys.executable, str(project_root / "scripts" / "arc_eval_report.py"),
            "--in", str(eval_output),
            "--cuped",
            "--permute", "1000",  # Reduced for demo speed
            "--out", str(report_output),
            "--json-out", str(json_output),
            "--verbose"
        ]
        
        print(f"Running: {' '.join(report_cmd)}")
        report_result = subprocess.run(report_cmd, capture_output=True, text=True)
        
        if report_result.returncode == 0:
            print("✅ Report generated successfully!")
            print(f"Markdown report: {report_output}")
            print(f"JSON results: {json_output}")
        else:
            print(f"❌ Report generation failed with return code {report_result.returncode}")
            print(f"STDOUT: {report_result.stdout}")
            print(f"STDERR: {report_result.stderr}")
            return False
        
        # Step 3: Display summary
        print("\n📋 Step 3: Summary")
        try:
            with open(eval_output, 'r') as f:
                eval_data = json.load(f)
            
            results = eval_data['evaluation_results']
            safety = eval_data['safety_validation']
            
            print(f"Tasks evaluated: {results['evaluation_summary']['total_tasks']}")
            print(f"Total evaluations: {results['evaluation_summary']['total_evaluations']}")
            
            acc_metrics = results['accuracy_metrics']
            print(f"LRM accuracy: {acc_metrics['lrm_accuracy']:.3f}")
            print(f"LLM accuracy: {acc_metrics['llm_accuracy']:.3f}")
            print(f"Accuracy uplift: {acc_metrics['accuracy_uplift']:.3f}")
            
            print(f"Safety compliance: {'✅ PASS' if safety['overall_compliance'] else '❌ FAIL'}")
            
            if json_output.exists():
                with open(json_output, 'r') as f:
                    stat_data = json.load(f)
                
                if 'permutation_test' in stat_data and stat_data['permutation_test']:
                    perm_test = stat_data['permutation_test']
                    print(f"Statistical significance: {'Yes' if perm_test['is_significant'] else 'No'} (p = {perm_test['p_value']:.4f})")
                    
                    # Check acceptance criteria
                    meets_criteria = perm_test['lower_confidence_bound'] >= 0.05
                    print(f"Acceptance criteria (≥+5% LCB): {'✅ PASS' if meets_criteria else '❌ FAIL'}")
                    
        except Exception as e:
            print(f"⚠️ Error reading results: {e}")
        
        print(f"\n🎉 Demo completed! Check the generated files:")
        print(f"  - Evaluation results: {eval_output}")
        print(f"  - Report: {report_output}")
        print(f"  - Statistical analysis: {json_output}")
        
        return True
        
    finally:
        # Cleanup temporary config
        Path(demo_config_path).unlink(missing_ok=True)


def main():
    """Main entry point."""
    try:
        success = run_demo()
        if success:
            print("\n✅ Demo completed successfully!")
            return 0
        else:
            print("\n❌ Demo failed!")
            return 1
    except KeyboardInterrupt:
        print("\n🛑 Demo interrupted by user")
        return 1
    except Exception as e:
        print(f"\n💥 Demo failed with error: {e}")
        return 1


if __name__ == '__main__':
    sys.exit(main())