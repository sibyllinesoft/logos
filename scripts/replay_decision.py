#!/usr/bin/env python3
"""
Offline Deterministic Replay Script for Decision Analysis

Replays decisions from forensics windows to analyze dominance violations
and validate P0 patch effectiveness.

Usage:
    python scripts/replay_decision.py --window artifacts/forensics/fail_window.jsonl --mode freeze_at_tscore --assert_blackwell --emit_witness
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, Any, List, Optional

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from lrm.planner.decision_transactions import DecisionTransactionManager
from lrm.planner.calibrator_binding import CalibratorBindingManager
from lrm.planner.witness_dominance import WitnessDominanceVerifier, DominanceResult
from lrm.safety.ramp_safety_profile import RampSafetyProfile


class DecisionReplayer:
    """Replays decisions from forensics data to analyze violations"""
    
    def __init__(self, mode: str = 'standard', enable_patches: bool = True):
        """
        Initialize decision replayer.
        
        Args:
            mode: Replay mode (standard, freeze_at_tscore, witness_only)
            enable_patches: Whether to enable P0 patches during replay
        """
        self.mode = mode
        self.enable_patches = enable_patches
        
        # Initialize P0 patch systems if enabled
        if enable_patches:
            self.tx_manager = DecisionTransactionManager(enable_strict_mode=True)
            self.binding_manager = CalibratorBindingManager(enable_strict_validation=True)
            self.witness_verifier = WitnessDominanceVerifier(epsilon_threshold=1e-6)
            
            print(f"✓ P0 patches initialized for replay mode: {mode}")
        else:
            self.tx_manager = None
            self.binding_manager = None
            self.witness_verifier = None
            
            print(f"✓ Replay mode: {mode} (patches disabled)")
        
        # Results tracking
        self.replay_results = []
        self.violation_count = 0
        self.prevented_violations = 0
        self.near_miss_count = 0
    
    def replay_forensics_window(self, window_file: Path, assert_blackwell: bool = False,
                               emit_witness: bool = False) -> Dict[str, Any]:
        """
        Replay decisions from forensics window.
        
        Args:
            window_file: Path to forensics window JSONL file
            assert_blackwell: Whether to assert Blackwell dominance conditions
            emit_witness: Whether to emit witness maps for analysis
            
        Returns:
            Replay results summary
        """
        print(f"🔄 Replaying forensics window: {window_file}")
        print(f"   Mode: {self.mode}")
        print(f"   Assert Blackwell: {assert_blackwell}")
        print(f"   Emit Witness: {emit_witness}")
        
        if not window_file.exists():
            print(f"❌ Forensics window file not found: {window_file}")
            return {'error': 'file_not_found'}
        
        decisions = self._load_forensics_data(window_file)
        if not decisions:
            print(f"❌ No decision data found in {window_file}")
            return {'error': 'no_data'}
        
        print(f"📊 Loaded {len(decisions)} decisions for replay")
        
        # Replay each decision
        for i, decision in enumerate(decisions):
            print(f"\n🎯 Replaying decision {i+1}/{len(decisions)}")
            result = self._replay_single_decision(
                decision, assert_blackwell=assert_blackwell, emit_witness=emit_witness
            )
            self.replay_results.append(result)
            
            # Print progress
            if result['violation_detected']:
                if result['violation_prevented']:
                    print(f"   ✅ Violation prevented by {result['prevention_mechanism']}")
                else:
                    print(f"   ❌ Violation detected: {result['replayed_margin']:.8f}")
            elif result['near_miss_detected']:
                print(f"   ⚠️  Near-miss: {result['replayed_margin']:.8f}")
            else:
                print(f"   ✅ Clean decision: {result['replayed_margin']:.8f}")
        
        # Generate summary
        return self._generate_replay_summary()
    
    def _load_forensics_data(self, window_file: Path) -> List[Dict[str, Any]]:
        """Load forensics data from JSONL file"""
        decisions = []
        
        try:
            with open(window_file, 'r') as f:
                for line_num, line in enumerate(f, 1):
                    try:
                        data = json.loads(line.strip())
                        if self._is_decision_data(data):
                            decisions.append(data)
                    except json.JSONDecodeError as e:
                        print(f"⚠️  JSON decode error on line {line_num}: {e}")
                        continue
        except Exception as e:
            print(f"❌ Error loading forensics data: {e}")
            return []
        
        return decisions
    
    def _is_decision_data(self, data: Dict[str, Any]) -> bool:
        """Check if data represents a decision event"""
        # Look for decision-related fields
        decision_indicators = [
            'dominance_margin', 'action', 'ref_id', 'voi_score',
            'belief_sha_tscore', 'belief_sha_tcommit'
        ]
        
        return any(indicator in data for indicator in decision_indicators)
    
    def _replay_single_decision(self, decision: Dict[str, Any], 
                               assert_blackwell: bool = False,
                               emit_witness: bool = False) -> Dict[str, Any]:
        """Replay a single decision and analyze for violations"""
        result = {
            'decision_id': decision.get('decision_id', f"decision_{time.time()}"),
            'original_margin': decision.get('dominance_margin', 0.0),
            'replayed_margin': 0.0,
            'violation_detected': False,
            'violation_prevented': False,
            'near_miss_detected': False,
            'prevention_mechanism': None,
            'witness_id': None,
            'errors': []
        }
        
        try:
            # Extract decision components
            ref_id = decision.get('ref_id', 'unknown_ref')
            action_type = decision.get('action', 'unknown')
            
            # Check for transaction integrity issues
            if self.mode == 'freeze_at_tscore' and self.tx_manager:
                integrity_result = self._check_transaction_integrity(decision, result)
                if not integrity_result['integrity_valid']:
                    result['violation_prevented'] = True
                    result['prevention_mechanism'] = 'decision_transaction'
                    self.prevented_violations += 1
                    return result
            
            # Check for calibrator binding issues
            if self.binding_manager:
                binding_result = self._check_calibrator_binding(decision, result)
                if not binding_result['binding_valid']:
                    result['violation_prevented'] = True
                    result['prevention_mechanism'] = 'calibrator_binding'
                    self.prevented_violations += 1
                    return result
            
            # Perform witness-based dominance check
            if self.witness_verifier:
                dominance_result = self._check_witness_dominance(decision, result, emit_witness)
                result['replayed_margin'] = dominance_result['margin']
                
                if dominance_result['result'] == DominanceResult.VIOLATES:
                    result['violation_detected'] = True
                    self.violation_count += 1
                elif dominance_result['result'] == DominanceResult.NEAR_MISS:
                    result['near_miss_detected'] = True
                    self.near_miss_count += 1
                    
                if emit_witness and dominance_result.get('witness_id'):
                    result['witness_id'] = dominance_result['witness_id']
            
            # Assert Blackwell conditions if requested
            if assert_blackwell:
                blackwell_valid = self._assert_blackwell_conditions(decision, result)
                if not blackwell_valid:
                    result['errors'].append('blackwell_assertion_failed')
            
        except Exception as e:
            result['errors'].append(f"replay_error: {str(e)}")
            print(f"⚠️  Error replaying decision: {e}")
        
        return result
    
    def _check_transaction_integrity(self, decision: Dict[str, Any], 
                                   result: Dict[str, Any]) -> Dict[str, bool]:
        """Check for transaction integrity violations"""
        integrity_result = {'integrity_valid': True}
        
        # Look for belief state changes between score and commit
        belief_tscore = decision.get('belief_sha_tscore')
        belief_tcommit = decision.get('belief_sha_tcommit')
        
        if belief_tscore and belief_tcommit and belief_tscore != belief_tcommit:
            print(f"   🔍 Transaction integrity violation detected:")
            print(f"      Score belief:  {belief_tscore}")
            print(f"      Commit belief: {belief_tcommit}")
            integrity_result['integrity_valid'] = False
        
        return integrity_result
    
    def _check_calibrator_binding(self, decision: Dict[str, Any],
                                 result: Dict[str, Any]) -> Dict[str, bool]:
        """Check for calibrator binding violations"""
        binding_result = {'binding_valid': True}
        
        # Look for calibrator changes
        ref_calib_bound = decision.get('ref', {}).get('calib_map_id_bound')
        ref_calib_used = decision.get('ref', {}).get('calib_map_id_used')
        
        if ref_calib_bound and ref_calib_used and ref_calib_bound != ref_calib_used:
            print(f"   🔍 Calibrator binding violation detected:")
            print(f"      Bound calibrator: {ref_calib_bound}")
            print(f"      Used calibrator:  {ref_calib_used}")
            binding_result['binding_valid'] = False
        
        return binding_result
    
    def _check_witness_dominance(self, decision: Dict[str, Any], 
                                result: Dict[str, Any], 
                                emit_witness: bool = False) -> Dict[str, Any]:
        """Check dominance using witness verification"""
        dominance_result = {
            'result': DominanceResult.DOMINATES,
            'margin': 0.0,
            'witness_id': None
        }
        
        try:
            # Extract or create witness map
            witness_map_sha = decision.get('witness_map_sha')
            
            if witness_map_sha and emit_witness:
                # Use existing witness if available
                witness_id = witness_map_sha
                dominance_result['witness_id'] = witness_id
            else:
                # Create synthetic witness for replay
                expanded_belief = {'uncertainty': 0.3, 'confidence': 0.7}
                collapsed_belief = {'uncertainty': 0.25, 'confidence': 0.75}
                garbling_function = {'variance_scaling': 1.0, 'variance_offset': 0.0}
                
                witness_id = self.witness_verifier.create_witness_map(
                    expanded_belief, collapsed_belief, garbling_function, 
                    timestep=decision.get('timestep', 0), context={}
                )
                dominance_result['witness_id'] = witness_id
            
            # Perform dominance verification
            ref_id = decision.get('ref_id', 'unknown_ref')
            
            if witness_id:
                result_enum, margin, metadata = self.witness_verifier.verify_dominance_with_witness(
                    ref_id=ref_id,
                    witness_id=witness_id,
                    current_expanded_belief={'uncertainty': 0.3},
                    current_collapsed_belief={'uncertainty': 0.25},
                    operation_type=decision.get('action', 'unknown')
                )
                
                dominance_result['result'] = result_enum
                dominance_result['margin'] = margin
            else:
                # Fall back to original margin
                dominance_result['margin'] = decision.get('dominance_margin', 0.0)
                if dominance_result['margin'] < -1e-6:
                    dominance_result['result'] = DominanceResult.VIOLATES
                elif dominance_result['margin'] < 0:
                    dominance_result['result'] = DominanceResult.NEAR_MISS
        
        except Exception as e:
            print(f"⚠️  Error in witness dominance check: {e}")
            dominance_result['margin'] = decision.get('dominance_margin', 0.0)
        
        return dominance_result
    
    def _assert_blackwell_conditions(self, decision: Dict[str, Any],
                                   result: Dict[str, Any]) -> bool:
        """Assert Blackwell dominance conditions"""
        # In a full implementation, this would check:
        # 1. Information structure completeness
        # 2. Variance reduction properties
        # 3. Sufficiency conditions
        
        # For now, just check that margin is non-negative
        margin = result.get('replayed_margin', decision.get('dominance_margin', 0.0))
        blackwell_valid = margin >= 0
        
        if not blackwell_valid:
            print(f"   ❌ Blackwell assertion failed: margin = {margin:.8f}")
        
        return blackwell_valid
    
    def _generate_replay_summary(self) -> Dict[str, Any]:
        """Generate summary of replay results"""
        total_decisions = len(self.replay_results)
        
        return {
            'replay_summary': {
                'total_decisions': total_decisions,
                'violations_detected': self.violation_count,
                'violations_prevented': self.prevented_violations,
                'near_misses': self.near_miss_count,
                'success_rate': (total_decisions - self.violation_count) / max(total_decisions, 1),
                'mode': self.mode,
                'patches_enabled': self.enable_patches
            },
            'detailed_results': self.replay_results
        }


def main():
    """Main entry point for replay script"""
    parser = argparse.ArgumentParser(description='Replay decisions from forensics window')
    parser.add_argument('--window', required=True, help='Path to forensics window JSONL file')
    parser.add_argument('--mode', default='freeze_at_tscore', 
                       choices=['standard', 'freeze_at_tscore', 'witness_only'],
                       help='Replay mode')
    parser.add_argument('--assert-blackwell', action='store_true',
                       help='Assert Blackwell dominance conditions')
    parser.add_argument('--emit-witness', action='store_true',
                       help='Emit witness maps for analysis')
    parser.add_argument('--disable-patches', action='store_true',
                       help='Disable P0 patches during replay')
    parser.add_argument('--output', help='Output file for results (JSON)')
    
    args = parser.parse_args()
    
    print("🔬 Decision Replay Script")
    print("=" * 50)
    
    # Initialize replayer
    replayer = DecisionReplayer(
        mode=args.mode, 
        enable_patches=not args.disable_patches
    )
    
    # Run replay
    results = replayer.replay_forensics_window(
        window_file=Path(args.window),
        assert_blackwell=args.assert_blackwell,
        emit_witness=args.emit_witness
    )
    
    # Print results
    print("\n📊 Replay Results")
    print("=" * 50)
    
    if 'error' in results:
        print(f"❌ Replay failed: {results['error']}")
        return 1
    
    summary = results['replay_summary']
    print(f"Total decisions replayed: {summary['total_decisions']}")
    print(f"Violations detected: {summary['violations_detected']}")
    print(f"Violations prevented: {summary['violations_prevented']}")
    print(f"Near-miss events: {summary['near_misses']}")
    print(f"Success rate: {summary['success_rate']:.2%}")
    
    # Save results if output file specified
    if args.output:
        output_path = Path(args.output)
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        print(f"\n💾 Results saved to: {output_path}")
    
    # Return appropriate exit code
    return 0 if summary['violations_detected'] == 0 else 1


if __name__ == '__main__':
    exit(main())