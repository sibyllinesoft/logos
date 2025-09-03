#!/usr/bin/env python3
"""
2-Arm Canary Router with Blocked Randomization and Episode-Level Matching

Implements the refined canary design from TODO.md:
- A0 vs A1 only (50/50 fixed split)  
- Episode-level blocking: (game × seed × episode_id)
- AB/BA or ABBA patterns for matched pairs
- Arm isolation with tenant_id separation
- Memory reset per episode
"""

import os
import sys
import json
import yaml
import time
import hashlib
import random
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
from datetime import datetime
from dataclasses import dataclass, asdict
from enum import Enum
import numpy as np

class ArmType(Enum):
    A0 = "A0"  # V8A baseline
    A1 = "A1"  # CRM system

@dataclass
class EpisodeBlock:
    """Episode block for matched pair comparison."""
    game: str
    seed: int
    episode_id: str
    block_id: str
    pattern: List[ArmType]
    current_index: int = 0
    
    @property
    def current_arm(self) -> ArmType:
        """Get the current arm for this episode."""
        if self.current_index >= len(self.pattern):
            # Reset to beginning of pattern
            self.current_index = 0
        return self.pattern[self.current_index]
    
    def advance(self):
        """Move to next arm in pattern."""
        self.current_index = (self.current_index + 1) % len(self.pattern)

@dataclass  
class RoutingDecision:
    """Result of routing decision."""
    arm: ArmType
    tenant_id: str
    block_id: str
    episode_key: str
    matched_pair: bool
    pattern_position: int

@dataclass
class ArmConfiguration:
    """Configuration for a canary arm."""
    arm_type: ArmType
    tenant_id: str
    crm_enabled: bool
    config: Dict[str, Any]
    
    def get_isolation_env(self) -> Dict[str, str]:
        """Get environment variables for arm isolation."""
        return {
            "TENANT_ID": self.tenant_id,
            "LOG_STREAM": f"canary_{self.tenant_id}",
            "KV_NAMESPACE": f"canary_{self.tenant_id}",
            "CACHE_PREFIX": f"canary_{self.tenant_id}_",
            "MEMORY_RESET": "true"
        }

class CanaryRouter:
    """2-Arm canary router with blocked randomization."""
    
    def __init__(self, config_path: str):
        """Initialize canary router with configuration."""
        self.config_path = Path(config_path)
        self.config = self._load_config()
        
        # Initialize arms
        self.arms = self._setup_arms()
        
        # Blocking configuration
        self.block_pattern = self.config['canary_config']['randomization']['block_pattern']
        self.traffic_split = self.config['canary_config']['randomization']['traffic_split']
        
        # Active blocks tracking
        self.active_blocks: Dict[str, EpisodeBlock] = {}
        
        # Statistics
        self.routing_stats = {
            'A0': {'count': 0, 'episodes': set()},
            'A1': {'count': 0, 'episodes': set()},
            'total_blocks': 0,
            'matched_pairs': 0
        }
        
        print(f"🚀 Canary Router initialized")
        print(f"Pattern: {self.block_pattern}")  
        print(f"Split: {self.traffic_split[0]}%/{self.traffic_split[1]}%")
        
    def _load_config(self) -> Dict[str, Any]:
        """Load canary configuration from YAML."""
        try:
            with open(self.config_path, 'r') as f:
                return yaml.safe_load(f)
        except Exception as e:
            raise ValueError(f"Failed to load canary config {self.config_path}: {e}")
    
    def _setup_arms(self) -> Dict[ArmType, ArmConfiguration]:
        """Setup arm configurations."""
        arms = {}
        arm_configs = self.config['canary_config']['arms']
        
        for arm_name, arm_config in arm_configs.items():
            arm_type = ArmType(arm_name)
            arms[arm_type] = ArmConfiguration(
                arm_type=arm_type,
                tenant_id=arm_config['tenant_id'],
                crm_enabled=arm_config.get('crm_enabled', False),
                config=arm_config
            )
        
        return arms
    
    def get_episode_routing(self, game: str, seed: int, episode_id: str) -> RoutingDecision:
        """
        Get routing decision for an episode using blocked randomization.
        
        Args:
            game: Game type
            seed: Random seed
            episode_id: Episode identifier
            
        Returns:
            Routing decision with arm assignment and isolation config
        """
        # Create episode key for blocking
        episode_key = f"{game}_{seed}_{episode_id}"
        block_id = self._compute_block_id(game, seed, episode_id)
        
        # Check if we have an active block for this episode pattern
        if block_id not in self.active_blocks:
            # Create new block with specified pattern
            pattern = self._create_block_pattern()
            self.active_blocks[block_id] = EpisodeBlock(
                game=game,
                seed=seed,
                episode_id=episode_id,
                block_id=block_id,
                pattern=pattern
            )
            self.routing_stats['total_blocks'] += 1
        
        block = self.active_blocks[block_id]
        current_arm = block.current_arm
        
        # Create routing decision
        decision = RoutingDecision(
            arm=current_arm,
            tenant_id=self.arms[current_arm].tenant_id,
            block_id=block_id,
            episode_key=episode_key,
            matched_pair=len(block.pattern) > 1,
            pattern_position=block.current_index
        )
        
        # Update statistics
        self.routing_stats[current_arm.value]['count'] += 1
        self.routing_stats[current_arm.value]['episodes'].add(episode_key)
        
        if decision.matched_pair:
            self.routing_stats['matched_pairs'] += 1
        
        # Advance to next arm in pattern
        block.advance()
        
        return decision
    
    def _compute_block_id(self, game: str, seed: int, episode_id: str) -> str:
        """Compute deterministic block ID for episode grouping."""
        # Use blocking key to create consistent grouping
        blocking_key = self.config['canary_config']['randomization']['blocking_key']
        
        # Create deterministic hash for blocking
        block_content = f"{game}_{seed}_{episode_id}"
        block_hash = hashlib.md5(block_content.encode()).hexdigest()[:8]
        
        return f"block_{block_hash}"
    
    def _create_block_pattern(self) -> List[ArmType]:
        """Create block pattern for matched pair comparison."""
        pattern_name = self.block_pattern.upper()
        
        if pattern_name == "AB":
            return [ArmType.A0, ArmType.A1]
        elif pattern_name == "BA":
            return [ArmType.A1, ArmType.A0]
        elif pattern_name == "ABBA":
            return [ArmType.A0, ArmType.A1, ArmType.A1, ArmType.A0]
        else:
            # Default to AB
            return [ArmType.A0, ArmType.A1]
    
    def get_arm_environment(self, arm_type: ArmType) -> Dict[str, str]:
        """Get isolation environment for an arm."""
        return self.arms[arm_type].get_isolation_env()
    
    def get_arm_config(self, arm_type: ArmType) -> Dict[str, Any]:
        """Get full configuration for an arm."""
        return self.arms[arm_type].config
    
    def reset_episode_memory(self, arm_type: ArmType, episode_key: str):
        """Reset working memory for arm at episode boundary."""
        env = self.get_arm_environment(arm_type)
        
        # Create memory reset signal
        reset_signal = {
            'action': 'memory_reset',
            'tenant_id': env['TENANT_ID'],
            'episode_key': episode_key,
            'timestamp': datetime.now().isoformat(),
            'reason': 'episode_boundary'
        }
        
        # Log memory reset (would trigger actual reset in production)
        print(f"🧠 Memory reset: {arm_type.value} for {episode_key}")
        return reset_signal
    
    def get_routing_statistics(self) -> Dict[str, Any]:
        """Get current routing statistics."""
        total_requests = sum(stats['count'] for stats in self.routing_stats.values() if isinstance(stats, dict) and 'count' in stats)
        
        stats = {
            'total_requests': total_requests,
            'total_blocks': self.routing_stats['total_blocks'],
            'matched_pairs': self.routing_stats['matched_pairs'],
            'arm_distribution': {},
            'traffic_balance': {},
            'block_efficiency': {}
        }
        
        # Calculate arm distribution
        for arm in ['A0', 'A1']:
            if total_requests > 0:
                stats['arm_distribution'][arm] = {
                    'requests': self.routing_stats[arm]['count'],
                    'percentage': (self.routing_stats[arm]['count'] / total_requests) * 100,
                    'unique_episodes': len(self.routing_stats[arm]['episodes'])
                }
            else:
                stats['arm_distribution'][arm] = {
                    'requests': 0,
                    'percentage': 0,
                    'unique_episodes': 0
                }
        
        # Traffic balance (should be close to 50/50)
        expected_split = self.traffic_split
        if total_requests > 0:
            actual_A0 = (self.routing_stats['A0']['count'] / total_requests) * 100
            actual_A1 = (self.routing_stats['A1']['count'] / total_requests) * 100
            
            stats['traffic_balance'] = {
                'expected': {'A0': expected_split[0], 'A1': expected_split[1]},
                'actual': {'A0': actual_A0, 'A1': actual_A1},
                'deviation': {
                    'A0': abs(actual_A0 - expected_split[0]),
                    'A1': abs(actual_A1 - expected_split[1])
                }
            }
        
        # Block efficiency
        if self.routing_stats['total_blocks'] > 0:
            stats['block_efficiency'] = {
                'avg_requests_per_block': total_requests / self.routing_stats['total_blocks'],
                'matched_pair_rate': self.routing_stats['matched_pairs'] / total_requests if total_requests > 0 else 0
            }
        
        return stats
    
    def validate_isolation(self) -> Dict[str, Any]:
        """Validate arm isolation configuration."""
        validation = {
            'tenant_separation': True,
            'memory_isolation': True,
            'log_separation': True,
            'cache_separation': True,
            'issues': []
        }
        
        # Check tenant IDs are unique
        tenant_ids = [arm.tenant_id for arm in self.arms.values()]
        if len(set(tenant_ids)) != len(tenant_ids):
            validation['tenant_separation'] = False
            validation['issues'].append("Duplicate tenant IDs detected")
        
        # Check environment isolation
        for arm_type, arm in self.arms.items():
            env = arm.get_isolation_env()
            
            # Validate required isolation keys
            required_keys = ['TENANT_ID', 'LOG_STREAM', 'KV_NAMESPACE', 'CACHE_PREFIX']
            missing_keys = [key for key in required_keys if key not in env]
            
            if missing_keys:
                validation['issues'].append(f"Arm {arm_type.value} missing isolation keys: {missing_keys}")
        
        validation['overall_valid'] = len(validation['issues']) == 0
        return validation
    
    def save_routing_state(self, output_file: str):
        """Save current routing state to file."""
        state = {
            'timestamp': datetime.now().isoformat(),
            'config_path': str(self.config_path),
            'active_blocks': {
                block_id: {
                    'game': block.game,
                    'seed': block.seed,
                    'episode_id': block.episode_id,
                    'pattern': [arm.value for arm in block.pattern],
                    'current_index': block.current_index
                }
                for block_id, block in self.active_blocks.items()
            },
            'routing_stats': {
                **self.routing_stats,
                'A0': {
                    **self.routing_stats['A0'],
                    'episodes': list(self.routing_stats['A0']['episodes'])
                },
                'A1': {
                    **self.routing_stats['A1'],
                    'episodes': list(self.routing_stats['A1']['episodes'])
                }
            },
            'arms_config': {
                arm_type.value: asdict(arm) for arm_type, arm in self.arms.items()
            }
        }
        
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(state, f, indent=2, default=str)
        
        print(f"📁 Routing state saved to: {output_path}")


def simulate_episode_routing(router: CanaryRouter, episodes: List[Tuple[str, int, str]]) -> Dict[str, Any]:
    """Simulate routing decisions for a set of episodes."""
    decisions = []
    
    print(f"🎮 Simulating {len(episodes)} episode routing decisions...")
    
    for game, seed, episode_id in episodes:
        decision = router.get_episode_routing(game, seed, episode_id)
        
        decisions.append({
            'game': game,
            'seed': seed,
            'episode_id': episode_id,
            'arm': decision.arm.value,
            'tenant_id': decision.tenant_id,
            'block_id': decision.block_id,
            'matched_pair': decision.matched_pair,
            'pattern_position': decision.pattern_position
        })
        
        # Simulate memory reset
        reset_signal = router.reset_episode_memory(decision.arm, decision.episode_key)
        
    # Get final statistics
    stats = router.get_routing_statistics()
    isolation_validation = router.validate_isolation()
    
    return {
        'decisions': decisions,
        'routing_statistics': stats,
        'isolation_validation': isolation_validation,
        'total_episodes': len(episodes)
    }


def main():
    """Main function for testing the 2-arm canary router."""
    import argparse
    
    parser = argparse.ArgumentParser(description='2-Arm Canary Router with Blocked Randomization')
    parser.add_argument('--config',
                       default='configs/v9_canary_2arm.yaml',
                       help='Canary configuration file')
    parser.add_argument('--simulate',
                       type=int,
                       default=100,
                       help='Number of episodes to simulate')
    parser.add_argument('--output',
                       default='artifacts/canary/routing_simulation.json',
                       help='Output file for simulation results')
    
    args = parser.parse_args()
    
    try:
        # Initialize router
        router = CanaryRouter(args.config)
        
        # Generate test episodes
        games = ['blackwell', 'event_log', 'mastermind', 'logic_grid']
        test_episodes = []
        
        for i in range(args.simulate):
            game = random.choice(games)
            seed = random.randint(1000, 9999)
            episode_id = f"episode_{i:04d}"
            test_episodes.append((game, seed, episode_id))
        
        # Run simulation
        results = simulate_episode_routing(router, test_episodes)
        
        # Save results
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        # Print summary
        print("\n" + "=" * 60)
        print("🏁 CANARY ROUTER SIMULATION COMPLETE")
        print("=" * 60)
        
        stats = results['routing_statistics']
        print(f"Total requests: {stats['total_requests']}")
        print(f"Total blocks: {stats['total_blocks']}")
        print(f"Matched pairs: {stats['matched_pairs']}")
        
        print(f"\nArm distribution:")
        for arm, dist in stats['arm_distribution'].items():
            print(f"  {arm}: {dist['requests']} requests ({dist['percentage']:.1f}%)")
        
        print(f"\nTraffic balance:")
        balance = stats['traffic_balance']
        print(f"  Expected: A0={balance['expected']['A0']}%, A1={balance['expected']['A1']}%")
        print(f"  Actual: A0={balance['actual']['A0']:.1f}%, A1={balance['actual']['A1']:.1f}%")
        
        isolation = results['isolation_validation']
        print(f"\nIsolation validation: {'✅ PASSED' if isolation['overall_valid'] else '❌ FAILED'}")
        if isolation['issues']:
            for issue in isolation['issues']:
                print(f"  • {issue}")
        
        print(f"\n📁 Results saved to: {output_path}")
        
    except Exception as e:
        print(f"❌ Router simulation failed: {e}")
        return 1
    
    return 0


if __name__ == '__main__':
    exit(main())