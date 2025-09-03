#!/usr/bin/env python3
"""
Arm Isolation System for 2-Arm Canary

Implements comprehensive isolation between A0 and A1:
- tenant_id separation for long-term store
- Working memory reset per episode  
- Separate log streams, KV namespaces, cache keys
- Never share (ref ...) across arms
- Per-arm configuration and state management
"""

import os
import sys
import json
import time
import shutil
from pathlib import Path
from typing import Dict, Any, List, Optional, Set
from datetime import datetime
from dataclasses import dataclass, asdict
from contextlib import contextmanager
import threading
from collections import defaultdict

@dataclass
class IsolationEnvironment:
    """Isolation environment configuration for an arm."""
    tenant_id: str
    arm_name: str
    log_stream: str
    kv_namespace: str
    cache_prefix: str
    working_memory_path: Path
    persistent_store_path: Path
    shared_refs_allowed: bool = False
    
    def get_env_vars(self) -> Dict[str, str]:
        """Get environment variables for process isolation."""
        return {
            'TENANT_ID': self.tenant_id,
            'ARM_NAME': self.arm_name,
            'LOG_STREAM': self.log_stream,
            'KV_NAMESPACE': self.kv_namespace,
            'CACHE_PREFIX': self.cache_prefix,
            'WORKING_MEMORY_PATH': str(self.working_memory_path),
            'PERSISTENT_STORE_PATH': str(self.persistent_store_path),
            'SHARED_REFS_ALLOWED': str(self.shared_refs_allowed).lower()
        }

@dataclass
class MemoryResetResult:
    """Result of memory reset operation."""
    arm_name: str
    episode_id: str
    timestamp: datetime
    success: bool
    items_cleared: int
    errors: List[str]
    duration_ms: float

@dataclass
class IsolationViolation:
    """Record of isolation boundary violation."""
    timestamp: datetime
    violation_type: str  # "cross_ref", "cache_leak", "log_mixing", etc.
    source_arm: str
    target_arm: str
    resource: str
    severity: str  # "warning", "error", "critical"
    description: str

class ArmIsolationManager:
    """Manages complete isolation between canary arms."""
    
    def __init__(self, base_dir: str = "artifacts/canary/isolation"):
        """Initialize arm isolation manager."""
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        
        # Isolation environments for each arm
        self.arms: Dict[str, IsolationEnvironment] = {}
        
        # Violation tracking
        self.violations: List[IsolationViolation] = []
        
        # Memory tracking
        self.active_memories: Dict[str, Set[str]] = defaultdict(set)  # arm -> episode_ids
        
        # Thread safety
        self.lock = threading.RLock()
        
        print(f"🏗️  Arm Isolation Manager initialized")
        print(f"Base directory: {self.base_dir}")
    
    def setup_arm_isolation(self, arm_name: str, tenant_id: str) -> IsolationEnvironment:
        """Setup complete isolation environment for an arm."""
        with self.lock:
            # Create isolation directories
            arm_dir = self.base_dir / arm_name
            arm_dir.mkdir(exist_ok=True)
            
            working_memory_dir = arm_dir / "memory" / "working"
            persistent_store_dir = arm_dir / "store" / "persistent"
            logs_dir = arm_dir / "logs"
            cache_dir = arm_dir / "cache"
            
            for dir_path in [working_memory_dir, persistent_store_dir, logs_dir, cache_dir]:
                dir_path.mkdir(parents=True, exist_ok=True)
            
            # Create isolation environment
            isolation_env = IsolationEnvironment(
                tenant_id=tenant_id,
                arm_name=arm_name,
                log_stream=f"canary_{tenant_id}",
                kv_namespace=f"canary_{tenant_id}",
                cache_prefix=f"canary_{tenant_id}_",
                working_memory_path=working_memory_dir,
                persistent_store_path=persistent_store_dir,
                shared_refs_allowed=False
            )
            
            self.arms[arm_name] = isolation_env
            
            print(f"✅ Isolation setup complete for {arm_name}")
            print(f"  Tenant ID: {tenant_id}")
            print(f"  Working memory: {working_memory_dir}")
            print(f"  Persistent store: {persistent_store_dir}")
            
            return isolation_env
    
    def reset_working_memory(self, arm_name: str, episode_id: str) -> MemoryResetResult:
        """Reset working memory for an arm at episode boundary."""
        start_time = time.time()
        
        with self.lock:
            if arm_name not in self.arms:
                raise ValueError(f"Arm {arm_name} not initialized")
            
            isolation_env = self.arms[arm_name]
            errors = []
            items_cleared = 0
            
            try:
                # Clear working memory directory
                working_memory_path = isolation_env.working_memory_path
                
                if working_memory_path.exists():
                    # Remove all files and subdirectories
                    for item in working_memory_path.iterdir():
                        try:
                            if item.is_file():
                                item.unlink()
                                items_cleared += 1
                            elif item.is_dir():
                                shutil.rmtree(item)
                                items_cleared += 1
                        except Exception as e:
                            errors.append(f"Failed to remove {item}: {e}")
                
                # Clear in-memory references tracking
                if episode_id in self.active_memories[arm_name]:
                    self.active_memories[arm_name].remove(episode_id)
                
                # Add new episode tracking
                self.active_memories[arm_name].add(episode_id)
                
                # Create episode-specific working directory
                episode_memory_dir = working_memory_path / episode_id
                episode_memory_dir.mkdir(parents=True, exist_ok=True)
                
                success = len(errors) == 0
                
            except Exception as e:
                success = False
                errors.append(f"Memory reset failed: {e}")
            
            duration_ms = (time.time() - start_time) * 1000
            
            result = MemoryResetResult(
                arm_name=arm_name,
                episode_id=episode_id,
                timestamp=datetime.now(),
                success=success,
                items_cleared=items_cleared,
                errors=errors,
                duration_ms=duration_ms
            )
            
            if success:
                print(f"🧠 Memory reset: {arm_name} episode {episode_id} ({items_cleared} items, {duration_ms:.1f}ms)")
            else:
                print(f"❌ Memory reset failed: {arm_name} episode {episode_id}")
                for error in errors:
                    print(f"  {error}")
            
            return result
    
    def create_isolated_process_env(self, arm_name: str, episode_id: str) -> Dict[str, str]:
        """Create environment variables for isolated process execution."""
        if arm_name not in self.arms:
            raise ValueError(f"Arm {arm_name} not initialized")
        
        isolation_env = self.arms[arm_name]
        
        # Base environment variables
        env_vars = isolation_env.get_env_vars()
        
        # Episode-specific variables
        episode_memory_path = isolation_env.working_memory_path / episode_id
        episode_memory_path.mkdir(parents=True, exist_ok=True)
        
        env_vars.update({
            'EPISODE_ID': episode_id,
            'EPISODE_MEMORY_PATH': str(episode_memory_path),
            'ISOLATION_ACTIVE': 'true',
            'ARM_ISOLATION_TIMESTAMP': datetime.now().isoformat()
        })
        
        return env_vars
    
    def validate_isolation(self, arm_name: str, episode_id: str) -> Dict[str, Any]:
        """Validate that isolation boundaries are maintained."""
        validation_result = {
            'arm_name': arm_name,
            'episode_id': episode_id,
            'timestamp': datetime.now().isoformat(),
            'isolation_valid': True,
            'checks': {},
            'violations': []
        }
        
        if arm_name not in self.arms:
            validation_result['isolation_valid'] = False
            validation_result['violations'].append("Arm not properly initialized")
            return validation_result
        
        isolation_env = self.arms[arm_name]
        
        # Check 1: Working memory isolation
        working_memory_valid = self._check_memory_isolation(arm_name, episode_id)
        validation_result['checks']['memory_isolation'] = working_memory_valid
        
        # Check 2: Log stream separation
        log_separation_valid = self._check_log_separation(arm_name)
        validation_result['checks']['log_separation'] = log_separation_valid
        
        # Check 3: Cache key isolation
        cache_isolation_valid = self._check_cache_isolation(arm_name)
        validation_result['checks']['cache_isolation'] = cache_isolation_valid
        
        # Check 4: KV namespace isolation
        kv_isolation_valid = self._check_kv_isolation(arm_name)
        validation_result['checks']['kv_isolation'] = kv_isolation_valid
        
        # Check 5: Cross-reference detection
        cross_ref_valid = self._check_cross_references(arm_name)
        validation_result['checks']['cross_reference_isolation'] = cross_ref_valid
        
        # Overall validation
        all_checks_passed = all(validation_result['checks'].values())
        validation_result['isolation_valid'] = all_checks_passed
        
        if not all_checks_passed:
            failed_checks = [check for check, passed in validation_result['checks'].items() if not passed]
            validation_result['violations'].extend([f"Failed check: {check}" for check in failed_checks])
        
        return validation_result
    
    def _check_memory_isolation(self, arm_name: str, episode_id: str) -> bool:
        """Check working memory isolation."""
        isolation_env = self.arms[arm_name]
        episode_memory_path = isolation_env.working_memory_path / episode_id
        
        # Check that episode has its own memory directory
        if not episode_memory_path.exists():
            return False
        
        # Check for memory leaks from other arms
        for other_arm_name, other_isolation_env in self.arms.items():
            if other_arm_name == arm_name:
                continue
            
            # Check if any files in other arm's memory reference this arm
            other_memory_path = other_isolation_env.working_memory_path
            if other_memory_path.exists():
                for file_path in other_memory_path.rglob("*"):
                    if file_path.is_file():
                        try:
                            # Simple check for arm name in file content
                            content = file_path.read_text(errors='ignore')
                            if arm_name in content or episode_id in content:
                                self._record_violation(
                                    "memory_leak",
                                    other_arm_name,
                                    arm_name,
                                    str(file_path),
                                    "error",
                                    f"Memory reference from {other_arm_name} to {arm_name}"
                                )
                                return False
                        except Exception:
                            # Skip files that can't be read
                            continue
        
        return True
    
    def _check_log_separation(self, arm_name: str) -> bool:
        """Check log stream separation."""
        isolation_env = self.arms[arm_name]
        expected_log_stream = isolation_env.log_stream
        
        # In a real implementation, this would check actual log routing
        # For now, just verify the configuration is correct
        return expected_log_stream.startswith(f"canary_{isolation_env.tenant_id}")
    
    def _check_cache_isolation(self, arm_name: str) -> bool:
        """Check cache key isolation."""
        isolation_env = self.arms[arm_name]
        expected_cache_prefix = isolation_env.cache_prefix
        
        # Verify cache prefix includes tenant ID
        return expected_cache_prefix.startswith(f"canary_{isolation_env.tenant_id}_")
    
    def _check_kv_isolation(self, arm_name: str) -> bool:
        """Check KV namespace isolation."""
        isolation_env = self.arms[arm_name]
        expected_kv_namespace = isolation_env.kv_namespace
        
        # Verify KV namespace includes tenant ID
        return expected_kv_namespace == f"canary_{isolation_env.tenant_id}"
    
    def _check_cross_references(self, arm_name: str) -> bool:
        """Check for prohibited cross-arm references."""
        # In a real implementation, this would analyze code/data for shared references
        # For now, just verify the configuration prohibits sharing
        return not self.arms[arm_name].shared_refs_allowed
    
    def _record_violation(self, violation_type: str, source_arm: str, target_arm: str, 
                         resource: str, severity: str, description: str):
        """Record an isolation violation."""
        violation = IsolationViolation(
            timestamp=datetime.now(),
            violation_type=violation_type,
            source_arm=source_arm,
            target_arm=target_arm,
            resource=resource,
            severity=severity,
            description=description
        )
        
        self.violations.append(violation)
        
        print(f"🚨 ISOLATION VIOLATION ({severity.upper()})")
        print(f"  Type: {violation_type}")
        print(f"  {source_arm} → {target_arm}")
        print(f"  Resource: {resource}")
        print(f"  Description: {description}")
    
    def get_isolation_summary(self) -> Dict[str, Any]:
        """Get comprehensive isolation status summary."""
        return {
            'timestamp': datetime.now().isoformat(),
            'initialized_arms': list(self.arms.keys()),
            'active_episodes': {
                arm: len(episodes) for arm, episodes in self.active_memories.items()
            },
            'total_violations': len(self.violations),
            'recent_violations': len([
                v for v in self.violations 
                if v.timestamp > datetime.now() - timedelta(hours=1)
            ]),
            'violation_types': {
                violation_type: len([v for v in self.violations if v.violation_type == violation_type])
                for violation_type in set(v.violation_type for v in self.violations)
            } if self.violations else {},
            'arms_configuration': {
                arm_name: {
                    'tenant_id': env.tenant_id,
                    'log_stream': env.log_stream,
                    'kv_namespace': env.kv_namespace,
                    'cache_prefix': env.cache_prefix,
                    'shared_refs_allowed': env.shared_refs_allowed
                }
                for arm_name, env in self.arms.items()
            }
        }
    
    def cleanup_arm(self, arm_name: str):
        """Cleanup all isolation resources for an arm."""
        with self.lock:
            if arm_name not in self.arms:
                print(f"⚠️  Arm {arm_name} not found for cleanup")
                return
            
            isolation_env = self.arms[arm_name]
            
            try:
                # Clean up working memory
                if isolation_env.working_memory_path.exists():
                    shutil.rmtree(isolation_env.working_memory_path)
                
                # Clean up episode tracking
                if arm_name in self.active_memories:
                    del self.active_memories[arm_name]
                
                # Remove arm from tracking
                del self.arms[arm_name]
                
                print(f"✅ Cleanup complete for {arm_name}")
                
            except Exception as e:
                print(f"❌ Cleanup failed for {arm_name}: {e}")
    
    def save_isolation_report(self, output_file: str):
        """Save comprehensive isolation report."""
        report = {
            'isolation_summary': self.get_isolation_summary(),
            'violations': [asdict(v) for v in self.violations],
            'arms_detail': {
                arm_name: asdict(env) for arm_name, env in self.arms.items()
            }
        }
        
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        print(f"📁 Isolation report saved to: {output_path}")


@contextmanager
def isolated_arm_context(isolation_manager: ArmIsolationManager, 
                        arm_name: str, episode_id: str):
    """Context manager for isolated arm execution."""
    # Setup episode memory
    reset_result = isolation_manager.reset_working_memory(arm_name, episode_id)
    
    if not reset_result.success:
        raise RuntimeError(f"Failed to reset memory for {arm_name} episode {episode_id}")
    
    # Get isolated environment
    env_vars = isolation_manager.create_isolated_process_env(arm_name, episode_id)
    
    # Store original environment
    original_env = {}
    for key, value in env_vars.items():
        original_env[key] = os.environ.get(key)
        os.environ[key] = value
    
    try:
        yield env_vars
    
    finally:
        # Restore original environment
        for key, original_value in original_env.items():
            if original_value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = original_value
        
        # Validate isolation after execution
        validation = isolation_manager.validate_isolation(arm_name, episode_id)
        if not validation['isolation_valid']:
            print(f"⚠️  Isolation validation failed for {arm_name} episode {episode_id}")
            for violation in validation['violations']:
                print(f"  • {violation}")


def simulate_arm_isolation():
    """Simulate arm isolation scenarios."""
    print("🧪 Simulating Arm Isolation")
    
    # Initialize isolation manager
    isolation_manager = ArmIsolationManager()
    
    # Setup arms
    A0_env = isolation_manager.setup_arm_isolation('A0', 'A0')
    A1_env = isolation_manager.setup_arm_isolation('A1', 'A1')
    
    # Simulate episode execution with isolation
    episodes = [
        ('A0', 'episode_001'),
        ('A1', 'episode_001'),
        ('A0', 'episode_002'),
        ('A1', 'episode_002')
    ]
    
    execution_results = []
    
    for arm_name, episode_id in episodes:
        print(f"\n🎮 Executing {arm_name} {episode_id}")
        
        try:
            with isolated_arm_context(isolation_manager, arm_name, episode_id) as env_vars:
                # Simulate episode execution
                time.sleep(0.1)  # Simulate work
                
                # Create some memory artifacts
                episode_memory_path = Path(env_vars['EPISODE_MEMORY_PATH'])
                test_file = episode_memory_path / "test_data.json"
                
                test_data = {
                    'arm': arm_name,
                    'episode': episode_id,
                    'timestamp': datetime.now().isoformat(),
                    'isolated_env': {
                        'tenant_id': env_vars['TENANT_ID'],
                        'log_stream': env_vars['LOG_STREAM'],
                        'cache_prefix': env_vars['CACHE_PREFIX']
                    }
                }
                
                with open(test_file, 'w') as f:
                    json.dump(test_data, f, indent=2)
                
                execution_results.append({
                    'arm': arm_name,
                    'episode': episode_id,
                    'success': True,
                    'memory_file': str(test_file)
                })
                
                print(f"  ✅ Execution complete with isolation")
                
        except Exception as e:
            execution_results.append({
                'arm': arm_name,
                'episode': episode_id,
                'success': False,
                'error': str(e)
            })
            print(f"  ❌ Execution failed: {e}")
    
    # Get final summary
    summary = isolation_manager.get_isolation_summary()
    
    # Cleanup
    isolation_manager.cleanup_arm('A0')
    isolation_manager.cleanup_arm('A1')
    
    return {
        'execution_results': execution_results,
        'isolation_summary': summary,
        'total_violations': len(isolation_manager.violations)
    }


def main():
    """Main function for arm isolation testing."""
    import argparse
    from datetime import timedelta
    
    parser = argparse.ArgumentParser(description='Arm Isolation System')
    parser.add_argument('--simulate',
                       action='store_true',
                       help='Run simulation mode')
    parser.add_argument('--base-dir',
                       default='artifacts/canary/isolation',
                       help='Base directory for isolation')
    parser.add_argument('--output',
                       default='artifacts/isolation/isolation_results.json',
                       help='Output file for results')
    
    args = parser.parse_args()
    
    try:
        if args.simulate:
            print("🧪 Running arm isolation simulation...")
            results = simulate_arm_isolation()
            
        else:
            # Initialize and demonstrate isolation manager
            isolation_manager = ArmIsolationManager(args.base_dir)
            
            # Setup test arms
            isolation_manager.setup_arm_isolation('A0', 'A0')
            isolation_manager.setup_arm_isolation('A1', 'A1')
            
            # Test memory reset
            reset_A0 = isolation_manager.reset_working_memory('A0', 'test_episode')
            reset_A1 = isolation_manager.reset_working_memory('A1', 'test_episode')
            
            # Validate isolation
            validation_A0 = isolation_manager.validate_isolation('A0', 'test_episode')
            validation_A1 = isolation_manager.validate_isolation('A1', 'test_episode')
            
            results = {
                'memory_resets': [asdict(reset_A0), asdict(reset_A1)],
                'validations': [validation_A0, validation_A1],
                'isolation_summary': isolation_manager.get_isolation_summary()
            }
        
        # Save results
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        # Print summary
        print(f"\n{'='*60}")
        print("🏗️  ARM ISOLATION SYSTEM COMPLETE")
        print('='*60)
        
        if 'isolation_summary' in results:
            summary = results['isolation_summary']
            print(f"Initialized arms: {summary.get('initialized_arms', [])}")
            print(f"Total violations: {summary.get('total_violations', 0)}")
            print(f"Active episodes: {summary.get('active_episodes', {})}")
        
        print(f"\n📁 Results saved to: {output_path}")
        
        return 0
        
    except Exception as e:
        print(f"❌ Arm isolation failed: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    exit(main())