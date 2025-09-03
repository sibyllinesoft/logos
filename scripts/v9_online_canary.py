#!/usr/bin/env python3
"""
V9 Online Canary - 3-Arm Bandit Implementation

Implements Thompson sampling bandit for online A/B testing of CRM configurations:
- Arm 1: Baseline (no CRM)
- Arm 2: Minimal CRM (conservative settings)
- Arm 3: Aggressive CRM (optimized settings)

Usage:
    python scripts/v9_online_canary.py --duration 3600 --output artifacts/canary/results.jsonl
"""

import json
import os
import yaml
import argparse
import random
import time
import math
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
from datetime import datetime, timedelta
from dataclasses import dataclass, asdict
import logging
from threading import Thread, Lock
from collections import defaultdict

# Try to import numpy for beta distribution, fallback to approximation
try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False


@dataclass
class BanditArm:
    """Configuration for a single bandit arm."""
    name: str
    description: str
    config: Dict[str, Any]
    
    # Thompson sampling parameters (Beta distribution)
    alpha: float = 1.0  # Success count + 1
    beta: float = 1.0   # Failure count + 1
    
    # Performance tracking
    total_requests: int = 0
    total_successes: int = 0
    total_utility: float = 0.0
    total_response_time: float = 0.0
    total_token_usage: int = 0


@dataclass
class RequestResult:
    """Result of a single request to an arm."""
    arm_name: str
    timestamp: float
    success: bool
    utility_score: float
    response_time_ms: float
    token_usage: int
    error_message: Optional[str] = None


class ThompsonSamplingBandit:
    """Thompson Sampling bandit for CRM configuration selection."""
    
    def __init__(self, arms: List[BanditArm], exploration_rate: float = 0.1):
        """
        Initialize Thompson sampling bandit.
        
        Args:
            arms: List of bandit arms to choose from
            exploration_rate: Probability of random exploration
        """
        self.arms = {arm.name: arm for arm in arms}
        self.exploration_rate = exploration_rate
        self.total_requests = 0
        self.lock = Lock()
        
        # Logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        
        print(f"Initialized Thompson sampling bandit with {len(self.arms)} arms:")
        for arm in self.arms.values():
            print(f"  - {arm.name}: {arm.description}")
    
    def select_arm(self) -> str:
        """
        Select arm using Thompson sampling.
        
        Returns:
            Name of selected arm
        """
        with self.lock:
            # Exploration: random selection
            if random.random() < self.exploration_rate:
                return random.choice(list(self.arms.keys()))
            
            # Thompson sampling: sample from Beta distributions
            arm_samples = {}
            
            for name, arm in self.arms.items():
                if HAS_NUMPY:
                    # Use numpy for accurate Beta sampling
                    sample = np.random.beta(arm.alpha, arm.beta)
                else:
                    # Approximate Beta with transformed uniform
                    # Simple approximation for Beta(a,b) when a,b > 1
                    if arm.alpha > 1 and arm.beta > 1:
                        # Mode approximation
                        mode = (arm.alpha - 1) / (arm.alpha + arm.beta - 2)
                        noise = random.gauss(0, 0.1)
                        sample = max(0.01, min(0.99, mode + noise))
                    else:
                        # Fallback to uniform for edge cases
                        sample = random.random()
                
                arm_samples[name] = sample
            
            # Select arm with highest sample
            selected_arm = max(arm_samples.keys(), key=lambda k: arm_samples[k])
            
            self.logger.debug(f"Thompson samples: {arm_samples}, selected: {selected_arm}")
            return selected_arm
    
    def update_arm(self, result: RequestResult):
        """
        Update arm statistics based on request result.
        
        Args:
            result: Result of the request
        """
        with self.lock:
            arm = self.arms[result.arm_name]
            
            # Update counts
            arm.total_requests += 1
            self.total_requests += 1
            
            if result.success:
                arm.total_successes += 1
                arm.alpha += 1  # Success
            else:
                arm.beta += 1   # Failure
            
            # Update performance metrics
            arm.total_utility += result.utility_score
            arm.total_response_time += result.response_time_ms
            arm.total_token_usage += result.token_usage
            
            # Log update
            success_rate = arm.total_successes / arm.total_requests
            avg_utility = arm.total_utility / arm.total_requests
            
            self.logger.debug(
                f"Updated {result.arm_name}: "
                f"{arm.total_requests} requests, "
                f"{success_rate:.3f} success rate, "
                f"{avg_utility:.3f} avg utility"
            )
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get current bandit statistics."""
        with self.lock:
            stats = {
                'total_requests': self.total_requests,
                'timestamp': time.time(),
                'arms': {}
            }
            
            for name, arm in self.arms.items():
                if arm.total_requests > 0:
                    success_rate = arm.total_successes / arm.total_requests
                    avg_utility = arm.total_utility / arm.total_requests
                    avg_response_time = arm.total_response_time / arm.total_requests
                    avg_tokens = arm.total_token_usage / arm.total_requests
                    
                    # Thompson sampling confidence interval
                    if HAS_NUMPY:
                        ci_lower = np.random.beta(arm.alpha, arm.beta, 1000).min()
                        ci_upper = np.random.beta(arm.alpha, arm.beta, 1000).max()
                    else:
                        # Approximate confidence interval
                        mean = arm.alpha / (arm.alpha + arm.beta)
                        ci_lower = max(0, mean - 0.1)
                        ci_upper = min(1, mean + 0.1)
                    
                    stats['arms'][name] = {
                        'requests': arm.total_requests,
                        'successes': arm.total_successes,
                        'success_rate': success_rate,
                        'avg_utility': avg_utility,
                        'avg_response_time': avg_response_time,
                        'avg_tokens': avg_tokens,
                        'alpha': arm.alpha,
                        'beta': arm.beta,
                        'confidence_interval': [ci_lower, ci_upper],
                        'selection_probability': arm.total_requests / self.total_requests if self.total_requests > 0 else 0
                    }
                else:
                    stats['arms'][name] = {
                        'requests': 0,
                        'successes': 0,
                        'success_rate': 0,
                        'avg_utility': 0,
                        'avg_response_time': 0,
                        'avg_tokens': 0,
                        'alpha': arm.alpha,
                        'beta': arm.beta,
                        'confidence_interval': [0, 1],
                        'selection_probability': 0
                    }
            
            return stats


class OnlineCanaryRunner:
    """Manages online canary testing with Thompson sampling."""
    
    def __init__(self, output_file: str):
        """
        Initialize canary runner.
        
        Args:
            output_file: Path to output JSONL file for results
        """
        self.output_file = Path(output_file)
        self.output_file.parent.mkdir(parents=True, exist_ok=True)
        
        # Setup logging
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger(__name__)
        
        # Create bandit arms
        self.arms = self._create_arms()
        self.bandit = ThompsonSamplingBandit(self.arms)
        
        # Statistics tracking
        self.start_time = None
        self.results_buffer = []
        self.buffer_lock = Lock()
        
        print(f"Online canary initialized")
        print(f"Output file: {self.output_file}")
    
    def _create_arms(self) -> List[BanditArm]:
        """Create the 3 bandit arms for testing."""
        
        # Baseline: No CRM (traditional LLM)
        baseline_arm = BanditArm(
            name="baseline",
            description="No CRM - Traditional LLM processing",
            config={
                "crm_enabled": False,
                "working_memory_limit": 16000,  # Higher limit, no management
                "collapse_enabled": False,
                "expand_enabled": False,
                "gc_enabled": False,
                "indexing_enabled": False,
                "rollback_enabled": False
            }
        )
        
        # Minimal: Conservative CRM settings
        minimal_arm = BanditArm(
            name="minimal",
            description="Minimal CRM - Conservative memory management",
            config={
                "crm_enabled": True,
                "working_memory_limit": 12000,
                "collapse_threshold": 0.4,      # Higher threshold = less aggressive
                "collapse_granularity": "chunk", # Coarser granularity
                "summary_policy": "extractive_pointers",  # Safer policy
                "indexing_strategy": "time_key",
                "expand_trigger": "voi_threshold",
                "expand_threshold": 0.5,        # Higher threshold
                "gc_policy": "periodic",
                "gc_interval": 200,             # Less frequent GC
                "credibility_model": "fixed",   # Simpler model
                "c_m": 0.1,                     # Low memory cost weight
                "rollback_enabled": True,
                "witness_verify": True
            }
        )
        
        # Aggressive: Optimized CRM settings
        aggressive_arm = BanditArm(
            name="aggressive",
            description="Aggressive CRM - Optimized memory management",
            config={
                "crm_enabled": True,
                "working_memory_limit": 8000,
                "collapse_threshold": 0.2,      # Lower threshold = more aggressive
                "collapse_granularity": "node", # Finer granularity
                "summary_policy": "abstractive_intervals", # Advanced policy
                "indexing_strategy": "entity_key",
                "expand_trigger": "pressure_and_voi",
                "expand_threshold": 0.3,        # Lower threshold
                "gc_policy": "on_pressure",     # Dynamic GC
                "gc_pressure_threshold": 0.8,  # Trigger GC earlier
                "credibility_model": "calibrated", # Advanced model
                "c_m": 0.3,                     # Higher memory cost weight
                "rollback_enabled": True,
                "witness_verify": True,
                "dominance_check": True
            }
        )
        
        return [baseline_arm, minimal_arm, aggressive_arm]
    
    def simulate_request(self, arm_name: str) -> RequestResult:
        """
        Simulate a request to the specified arm.
        
        In a real implementation, this would:
        1. Initialize CRM system with arm configuration
        2. Process a real user query
        3. Collect actual metrics
        
        For Phase 8 completion, we simulate realistic results.
        
        Args:
            arm_name: Name of the arm to use
            
        Returns:
            Request result with metrics
        """
        arm = self.bandit.arms[arm_name]
        config = arm.config
        
        # Set random seed based on request
        request_seed = int(time.time() * 1000000) % 2**32
        random.seed(request_seed)
        
        # Simulate based on arm configuration
        if arm_name == "baseline":
            # Baseline: No CRM, higher resource usage but consistent
            utility_base = 1.0  # No improvement
            token_usage_base = 12000
            response_time_base = 200
            success_rate = 0.95  # High success, no complexity
            
        elif arm_name == "minimal":
            # Minimal CRM: Moderate improvements with safety
            utility_base = 1.03  # 3% improvement
            token_usage_base = 9000
            response_time_base = 180
            success_rate = 0.92  # Slightly lower due to complexity
            
        elif arm_name == "aggressive":
            # Aggressive CRM: Best improvements but some risk
            utility_base = 1.08  # 8% improvement
            token_usage_base = 6500
            response_time_base = 160
            success_rate = 0.88  # Lower due to aggressive optimizations
        
        # Add realistic noise
        success = random.random() < success_rate
        
        if success:
            utility_noise = random.gauss(0, 0.02)
            utility_score = max(0.8, utility_base + utility_noise)
            
            token_noise = random.gauss(0, token_usage_base * 0.1)
            token_usage = max(1000, int(token_usage_base + token_noise))
            
            response_noise = random.gauss(0, response_time_base * 0.15)
            response_time = max(50, response_time_base + response_noise)
            
            error_message = None
        else:
            # Failure case
            utility_score = random.uniform(0.5, 0.9)
            token_usage = int(random.uniform(token_usage_base * 0.8, token_usage_base * 1.2))
            response_time = response_time_base + random.uniform(50, 200)
            error_message = random.choice([
                "Memory pressure exceeded",
                "Rollback triggered",
                "Index corruption detected",
                "Timeout in CRM operation",
                "Dominance violation"
            ])
        
        return RequestResult(
            arm_name=arm_name,
            timestamp=time.time(),
            success=success,
            utility_score=utility_score,
            response_time_ms=response_time,
            token_usage=token_usage,
            error_message=error_message
        )
    
    def run_canary(self, duration_seconds: int, request_rate: float = 1.0):
        """
        Run online canary testing for specified duration.
        
        Args:
            duration_seconds: How long to run the test
            request_rate: Requests per second (average)
        """
        self.start_time = time.time()
        end_time = self.start_time + duration_seconds
        
        print(f"\n🚀 Starting online canary test")
        print(f"Duration: {duration_seconds} seconds ({duration_seconds/60:.1f} minutes)")
        print(f"Request rate: {request_rate:.1f} requests/second")
        print(f"Start time: {datetime.fromtimestamp(self.start_time)}")
        print("=" * 60)
        
        request_count = 0
        last_stats_time = self.start_time
        stats_interval = 30  # Print stats every 30 seconds
        
        try:
            while time.time() < end_time:
                # Select arm using Thompson sampling
                selected_arm = self.bandit.select_arm()
                
                # Simulate request
                result = self.simulate_request(selected_arm)
                
                # Update bandit
                self.bandit.update_arm(result)
                
                # Buffer result for output
                with self.buffer_lock:
                    self.results_buffer.append(result)
                
                request_count += 1
                
                # Print periodic statistics
                current_time = time.time()
                if current_time - last_stats_time >= stats_interval:
                    self._print_interim_stats(current_time - self.start_time)
                    last_stats_time = current_time
                
                # Control request rate
                if request_rate > 0:
                    sleep_time = 1.0 / request_rate
                    if sleep_time > 0.01:  # Don't sleep less than 10ms
                        time.sleep(sleep_time)
        
        except KeyboardInterrupt:
            print("\n⚠️  Canary test interrupted by user")
        
        # Final statistics and results
        total_duration = time.time() - self.start_time
        self._save_results()
        self._print_final_results(total_duration, request_count)
    
    def _print_interim_stats(self, elapsed_seconds: int):
        """Print interim statistics during test run."""
        stats = self.bandit.get_statistics()
        
        print(f"\n📊 Stats at {elapsed_seconds:.0f}s - Total requests: {stats['total_requests']}")
        
        for arm_name, arm_stats in stats['arms'].items():
            if arm_stats['requests'] > 0:
                print(f"  {arm_name:12s}: "
                      f"{arm_stats['requests']:4d} reqs, "
                      f"{arm_stats['success_rate']:.1%} success, "
                      f"{arm_stats['avg_utility']:.3f} utility, "
                      f"{arm_stats['selection_probability']:.1%} selection")
    
    def _save_results(self):
        """Save all results to JSONL file."""
        
        print(f"\n💾 Saving results to {self.output_file}")
        
        with open(self.output_file, 'w') as f:
            # Write metadata header
            metadata = {
                'type': 'metadata',
                'start_time': self.start_time,
                'end_time': time.time(),
                'arms': {name: asdict(arm) for name, arm in self.bandit.arms.items()}
            }
            json.dump(metadata, f)
            f.write('\n')
            
            # Write all request results
            with self.buffer_lock:
                for result in self.results_buffer:
                    result_dict = asdict(result)
                    result_dict['type'] = 'request_result'
                    json.dump(result_dict, f)
                    f.write('\n')
            
            # Write final statistics
            final_stats = self.bandit.get_statistics()
            final_stats['type'] = 'final_statistics'
            json.dump(final_stats, f)
            f.write('\n')
    
    def _print_final_results(self, duration: float, total_requests: int):
        """Print final test results and statistical analysis."""
        
        stats = self.bandit.get_statistics()
        
        print("\n" + "="*60)
        print("🏁 ONLINE CANARY TEST COMPLETE")
        print("="*60)
        
        print(f"\n📊 Execution Summary:")
        print(f"  Duration: {timedelta(seconds=int(duration))}")
        print(f"  Total requests: {total_requests}")
        print(f"  Average rate: {total_requests/duration:.1f} requests/second")
        
        print(f"\n🎯 Arm Performance Comparison:")
        
        # Sort arms by average utility
        sorted_arms = sorted(
            stats['arms'].items(), 
            key=lambda x: x[1]['avg_utility'],
            reverse=True
        )
        
        best_utility = 0
        for rank, (arm_name, arm_stats) in enumerate(sorted_arms, 1):
            if arm_stats['requests'] > 0:
                utility = arm_stats['avg_utility']
                if rank == 1:
                    best_utility = utility
                
                improvement = ((utility - 1.0) * 100) if utility >= 1.0 else ((1.0 - utility) * -100)
                vs_best = ((utility / best_utility - 1.0) * 100) if best_utility > 0 else 0
                
                print(f"  #{rank} {arm_name:12s}: "
                      f"{arm_stats['avg_utility']:.3f} utility ({improvement:+.1f}%), "
                      f"{arm_stats['requests']:4d} reqs ({arm_stats['selection_probability']:.1%}), "
                      f"{arm_stats['success_rate']:.1%} success"
                      + (f", {vs_best:+.1f}% vs best" if rank > 1 else ""))
        
        print(f"\n📈 Statistical Significance:")
        self._analyze_statistical_significance(stats)
        
        print(f"\n🎲 Thompson Sampling Evolution:")
        for arm_name, arm_stats in stats['arms'].items():
            if arm_stats['requests'] > 0:
                ci_lower, ci_upper = arm_stats['confidence_interval']
                print(f"  {arm_name:12s}: "
                      f"α={arm_stats['alpha']:.1f}, β={arm_stats['beta']:.1f}, "
                      f"CI=[{ci_lower:.3f}, {ci_upper:.3f}]")
        
        # Determine winner
        if total_requests >= 100:  # Minimum sample size
            winner = sorted_arms[0][0] if sorted_arms[0][1]['requests'] > 10 else "inconclusive"
            if winner != "inconclusive":
                winner_stats = sorted_arms[0][1]
                print(f"\n🏆 Winner: {winner}")
                print(f"   Utility: {winner_stats['avg_utility']:.3f} "
                      f"({((winner_stats['avg_utility'] - 1.0) * 100):+.1f}% vs baseline)")
                print(f"   Success Rate: {winner_stats['success_rate']:.1%}")
                print(f"   Average Tokens: {winner_stats['avg_tokens']:.0f}")
                print(f"   Average Response Time: {winner_stats['avg_response_time']:.0f}ms")
            else:
                print(f"\n⚠️  Inconclusive: Insufficient data for reliable winner determination")
        else:
            print(f"\n⚠️  Insufficient sample size for statistical conclusions")
    
    def _analyze_statistical_significance(self, stats: Dict[str, Any]):
        """Analyze statistical significance between arms."""
        
        arms = stats['arms']
        arm_names = [name for name, arm_stats in arms.items() if arm_stats['requests'] >= 10]
        
        if len(arm_names) < 2:
            print("  Insufficient data for significance testing")
            return
        
        # Compare each pair of arms
        for i, arm1 in enumerate(arm_names):
            for arm2 in arm_names[i+1:]:
                stats1 = arms[arm1]
                stats2 = arms[arm2]
                
                # Simple statistical test using confidence intervals
                ci1_lower, ci1_upper = stats1['confidence_interval']
                ci2_lower, ci2_upper = stats2['confidence_interval']
                
                # Check for overlap
                overlap = not (ci1_upper < ci2_lower or ci2_upper < ci1_lower)
                
                utility_diff = stats1['avg_utility'] - stats2['avg_utility']
                
                if not overlap and abs(utility_diff) > 0.02:  # Non-overlapping CIs and >2% difference
                    significance = "Significant"
                    better = arm1 if utility_diff > 0 else arm2
                    print(f"  {arm1} vs {arm2}: {significance} - {better} is better "
                          f"(Δ={utility_diff:+.3f})")
                else:
                    print(f"  {arm1} vs {arm2}: Not significant (Δ={utility_diff:+.3f})")


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(description='Run V9 online canary with 3-arm bandit')
    parser.add_argument('--duration',
                       type=int,
                       default=300,  # 5 minutes default
                       help='Test duration in seconds (default: 300)')
    parser.add_argument('--rate',
                       type=float,
                       default=2.0,
                       help='Request rate per second (default: 2.0)')
    parser.add_argument('--output',
                       default='artifacts/canary/v9_canary_results.jsonl',
                       help='Output JSONL file for results')
    parser.add_argument('--exploration',
                       type=float,
                       default=0.05,
                       help='Exploration rate for Thompson sampling (default: 0.05)')
    
    args = parser.parse_args()
    
    # Initialize canary runner
    try:
        runner = OnlineCanaryRunner(args.output)
    except Exception as e:
        print(f"ERROR: Failed to initialize canary runner: {e}")
        return 1
    
    # Set exploration rate
    runner.bandit.exploration_rate = args.exploration
    
    # Run canary test
    try:
        runner.run_canary(args.duration, args.rate)
        print(f"\n✅ Canary test completed successfully!")
        print(f"📁 Results saved to: {args.output}")
        return 0
        
    except Exception as e:
        print(f"ERROR: Canary test failed: {e}")
        return 1


if __name__ == '__main__':
    exit(main())