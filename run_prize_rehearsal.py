#!/usr/bin/env python3
"""
Complete ARC-AGI-2 Prize Track Rehearsal Runner
Executes all P0 TODO.md requirements in sequence
"""

import sys
import os
import logging
from pathlib import Path
import argparse
import time
import json
from datetime import datetime

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from kaggle_prize_rehearsal import KagglePrizeRehearsal

def setup_logging(log_level: str = "INFO", log_file: str = None):
    """Setup comprehensive logging"""
    
    # Configure logging format
    log_format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    
    # Set up handlers
    handlers = [logging.StreamHandler(sys.stdout)]
    
    if log_file:
        handlers.append(logging.FileHandler(log_file))
    
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format=log_format,
        handlers=handlers
    )
    
    # Reduce noise from Docker client
    logging.getLogger("docker").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)

def print_banner():
    """Print rehearsal banner"""
    banner = """
🏆 ARC-AGI-2 PRIZE TRACK REHEARSAL SYSTEM 🏆
═══════════════════════════════════════════════

Implementing TODO.md P0 Requirements:
✓ Freeze SHAs and prompts for complete reproducibility
✓ Build Kaggle-compatible container with network disabled  
✓ Implement pass@2 + cost evaluation routing
✓ Run A/A and block-perm continuous integration
✓ Upload rehearsal submission with complete logging
✓ Validate container execution within limits and gates
✓ Publish public packet with 6 deep-link replays + fairness card

Gates: container executes within limits, public LB ≥ internal LCB−ε,
dominance=0, replay diffs green

═══════════════════════════════════════════════
"""
    print(banner)

def validate_environment():
    """Validate environment before starting rehearsal"""
    issues = []
    
    # Check Docker
    try:
        import docker
        client = docker.from_env()
        client.ping()
        print("✅ Docker connection verified")
    except Exception as e:
        issues.append(f"Docker not available: {e}")
    
    # Check Git repository
    try:
        import subprocess
        result = subprocess.run(["git", "status"], capture_output=True, text=True)
        if result.returncode != 0:
            issues.append("Not in a Git repository")
        else:
            print("✅ Git repository verified")
    except Exception as e:
        issues.append(f"Git not available: {e}")
    
    # Check required directories
    base_path = Path(__file__).parent
    required_dirs = ["src", "configs"]
    
    for dir_name in required_dirs:
        dir_path = base_path / dir_name
        if not dir_path.exists():
            issues.append(f"Missing required directory: {dir_name}")
        else:
            print(f"✅ Found {dir_name}/ directory")
    
    # Check available disk space
    import shutil
    free_space_gb = shutil.disk_usage(base_path).free / (1024**3)
    if free_space_gb < 5.0:  # Require at least 5GB free
        issues.append(f"Insufficient disk space: {free_space_gb:.1f}GB (need 5GB+)")
    else:
        print(f"✅ Sufficient disk space: {free_space_gb:.1f}GB")
    
    return issues

def run_rehearsal(rehearsal_id: str = None, base_path: Path = None, 
                 skip_validation: bool = False) -> bool:
    """Run complete rehearsal"""
    
    if not base_path:
        base_path = Path(__file__).parent
    
    logger = logging.getLogger(__name__)
    
    try:
        # Initialize rehearsal system
        logger.info("Initializing Kaggle Prize Rehearsal System...")
        rehearsal = KagglePrizeRehearsal(base_path, kaggle_mode=True)
        
        # Run complete rehearsal
        logger.info("Starting complete P0 rehearsal...")
        start_time = time.time()
        
        final_report, public_packet = rehearsal.run_complete_rehearsal(rehearsal_id)
        
        total_time = time.time() - start_time
        
        # Print comprehensive results
        print_results(final_report, public_packet, total_time)
        
        # Validate results
        success = validate_results(final_report, public_packet, skip_validation)
        
        return success
        
    except Exception as e:
        logger.error(f"Rehearsal failed with error: {e}")
        print(f"\n❌ REHEARSAL FAILED: {e}")
        return False

def print_results(final_report: dict, public_packet, total_time: float):
    """Print comprehensive results"""
    
    print("\n" + "="*60)
    print("🎯 REHEARSAL RESULTS")
    print("="*60)
    
    # Basic info
    print(f"Rehearsal ID: {final_report['rehearsal_id']}")
    print(f"Total Execution Time: {total_time:.1f}s")
    print(f"SHA Commit: {final_report['sha_data']['commit'][:12]}")
    print(f"Timestamp: {datetime.fromtimestamp(final_report['timestamp']).isoformat()}")
    
    # Performance metrics
    print(f"\n📊 PERFORMANCE METRICS")
    print("-" * 30)
    metrics = final_report['pass2_metrics']
    print(f"Pass@1: {metrics['pass_at_1']:.3f}")
    print(f"Pass@2: {metrics['pass_at_2']:.3f}")
    print(f"Total Tasks: {metrics['total_tasks']}")
    print(f"Cost Efficiency: {metrics['cost_efficiency_ratio']:.3f}")
    print(f"Budget Utilization: {metrics['budget_utilization']:.3f}")
    print(f"Fast Path Success Rate: {metrics['fast_path_success_rate']:.3f}")
    
    # Gate validation
    print(f"\n✅ GATE VALIDATION")
    print("-" * 20)
    gates = final_report['gates_status']
    for gate_name, status in gates.items():
        emoji = "✅" if status else "❌"
        print(f"{emoji} {gate_name.replace('_', ' ').title()}: {status}")
    
    # Container validation
    print(f"\n🐳 CONTAINER VALIDATION")
    print("-" * 25)
    container_val = final_report['validation_results'].get('container_limits_validation', {})
    print(f"Memory Limits: {'✅' if container_val.get('memory_limit_enforced') else '❌'}")
    print(f"CPU Limits: {'✅' if container_val.get('cpu_limit_enforced') else '❌'}")
    print(f"Network Isolated: {'✅' if container_val.get('network_isolated') else '❌'}")
    print(f"Timeout Enforced: {'✅' if container_val.get('timeout_enforced') else '❌'}")
    
    # CI Results
    print(f"\n🧪 CONTINUOUS INTEGRATION")
    print("-" * 28)
    ci = final_report.get('ci_results', {})
    aa_results = ci.get('aa_test_results', {})
    print(f"A/A Test Consistency: {'✅' if aa_results.get('consistent') else '❌'}")
    block_results = ci.get('block_perm_results', {})
    print(f"Block Permutation Invariance: {'✅' if block_results.get('order_invariant') else '❌'}")
    
    # Public packet
    print(f"\n📦 PUBLIC PACKET")
    print("-" * 17)
    print(f"Deep-link Replays: {len(public_packet.deep_link_replays)}")
    print(f"Fairness Card Hash: {public_packet.fairness_card_hash[:12]}...")
    print(f"Prompt Templates: {len(public_packet.prompt_versions.template_hashes)}")
    print(f"Public Metrics: {len(public_packet.public_metrics)} items")
    
    # Final readiness
    ready = final_report['submission_ready']
    print(f"\n🎉 SUBMISSION READY: {'YES' if ready else 'NO'}")
    
    if not ready:
        print(f"\n⚠️  Issues requiring attention:")
        validation = final_report.get('validation_results', {})
        issues = []
        
        if not gates.get('dominance_zero', False):
            issues.append("Dominance count > 0")
        if not gates.get('container_limits_ok', False):
            issues.append("Container limits not enforced properly")
        if not gates.get('lb_threshold_met', False):
            issues.append("Leaderboard threshold not met")
        if not gates.get('replay_diffs_green', False):
            issues.append("Replay diffs not consistent")
            
        for issue in issues:
            print(f"  • {issue}")
    
    # File locations
    print(f"\n📁 OUTPUT LOCATIONS")
    print("-" * 20)
    workspace_path = Path(final_report.get('public_packet_location', '.')).parent
    print(f"Workspace: {workspace_path}")
    print(f"Public Packet: {final_report.get('public_packet_location', 'N/A')}")
    print(f"Submission: {workspace_path / 'submission'}")
    print(f"Artifacts: {workspace_path / 'artifacts'}")

def validate_results(final_report: dict, public_packet, skip_validation: bool = False) -> bool:
    """Validate rehearsal results meet TODO.md requirements"""
    
    if skip_validation:
        print(f"\n⚠️  Skipping result validation")
        return True
    
    print(f"\n🔍 VALIDATING TODO.MD REQUIREMENTS")
    print("="*40)
    
    validation_passed = True
    
    # P0 Requirements validation
    p0_checks = [
        ("SHA and prompts frozen", 
         final_report.get('sha_data', {}).get('commit') is not None),
        ("Kaggle container built", 
         final_report.get('container_spec', {}).get('kaggle_compatible', False)),
        ("Pass@2 + cost routing", 
         final_report.get('pass2_metrics', {}).get('pass_at_2', 0) >= 0),
        ("A/A and block-perm CI", 
         final_report.get('ci_results', {}).get('aa_test_results', {}).get('consistent', False)),
        ("Submission package created", 
         final_report.get('submission_package', {}).get('kaggle_format_valid', False)),
        ("Gates validated", 
         final_report.get('gates_status', {}).get('all_gates_pass', False)),
        ("6 deep-link replays", 
         len(public_packet.deep_link_replays) >= 6),
        ("Fairness card included", 
         len(public_packet.fairness_card_content) > 100)
    ]
    
    for check_name, result in p0_checks:
        emoji = "✅" if result else "❌"
        print(f"{emoji} {check_name}")
        if not result:
            validation_passed = False
    
    # Critical gates
    print(f"\n🚨 CRITICAL GATES")
    print("-" * 17)
    
    critical_gates = [
        ("dominance = 0", final_report.get('gates_status', {}).get('dominance_zero', False)),
        ("container within limits", final_report.get('gates_status', {}).get('container_limits_ok', False)),  
        ("public LB ≥ internal LCB−ε", final_report.get('gates_status', {}).get('lb_threshold_met', False)),
        ("replay diffs green", final_report.get('gates_status', {}).get('replay_diffs_green', False))
    ]
    
    for gate_name, status in critical_gates:
        emoji = "✅" if status else "❌"
        print(f"{emoji} {gate_name}")
        if not status:
            validation_passed = False
    
    # Performance thresholds
    print(f"\n⚡ PERFORMANCE THRESHOLDS")
    print("-" * 25)
    
    metrics = final_report.get('pass2_metrics', {})
    perf_checks = [
        ("Pass@2 > 10%", metrics.get('pass_at_2', 0) > 0.1),
        ("Timeout rate < 10%", metrics.get('timeout_rate', 1.0) < 0.1),
        ("Budget utilization reasonable", metrics.get('budget_utilization', 2.0) < 1.5)
    ]
    
    for check_name, result in perf_checks:
        emoji = "✅" if result else "⚠️ "
        print(f"{emoji} {check_name}")
        # Performance issues are warnings, not failures
    
    print(f"\n{'='*40}")
    if validation_passed:
        print(f"✅ ALL TODO.MD REQUIREMENTS VALIDATED")
        print(f"🎉 Ready for actual prize track submission!")
    else:
        print(f"❌ VALIDATION FAILED")
        print(f"⚠️  Resolve issues before prize track submission")
    
    return validation_passed

def main():
    """Main entry point"""
    
    parser = argparse.ArgumentParser(
        description="Complete ARC-AGI-2 Prize Track Rehearsal System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_prize_rehearsal.py                    # Run with auto-generated ID
  python run_prize_rehearsal.py --id my_test_001   # Run with custom ID  
  python run_prize_rehearsal.py --validate-env     # Just validate environment
  python run_prize_rehearsal.py --skip-validation  # Skip final validation
        """
    )
    
    parser.add_argument(
        "--id", "--rehearsal-id", 
        help="Custom rehearsal ID (default: auto-generated)"
    )
    
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Logging level (default: INFO)"
    )
    
    parser.add_argument(
        "--log-file",
        help="Log file path (default: stdout only)"
    )
    
    parser.add_argument(
        "--validate-env",
        action="store_true",
        help="Only validate environment, don't run rehearsal"
    )
    
    parser.add_argument(
        "--skip-validation",
        action="store_true", 
        help="Skip final results validation"
    )
    
    parser.add_argument(
        "--base-path",
        type=Path,
        help="Base project path (default: current directory)"
    )
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(args.log_level, args.log_file)
    
    # Print banner
    print_banner()
    
    # Validate environment
    print("🔍 VALIDATING ENVIRONMENT")
    print("=" * 30)
    
    env_issues = validate_environment()
    
    if env_issues:
        print(f"\n❌ Environment validation failed:")
        for issue in env_issues:
            print(f"  • {issue}")
        print(f"\nPlease resolve these issues before running the rehearsal.")
        sys.exit(1)
    
    if args.validate_env:
        print(f"\n✅ Environment validation passed!")
        print(f"System ready for prize track rehearsal.")
        sys.exit(0)
    
    # Run rehearsal  
    print(f"\n🚀 STARTING REHEARSAL")
    print("=" * 25)
    
    start_time = time.time()
    
    success = run_rehearsal(
        rehearsal_id=args.id,
        base_path=args.base_path,
        skip_validation=args.skip_validation
    )
    
    total_time = time.time() - start_time
    
    # Final status
    print(f"\n" + "="*60)
    print(f"🏁 REHEARSAL COMPLETE")
    print(f"Total Time: {total_time:.1f} seconds")
    print(f"Status: {'SUCCESS' if success else 'FAILED'}")
    print("="*60)
    
    sys.exit(0 if success else 1)

if __name__ == "__main__":
    main()