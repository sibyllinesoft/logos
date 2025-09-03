#!/usr/bin/env python3
"""
Promotion Decision Engine

Implements the strict promotion criteria for the 2-arm canary:
- Promote ONLY if: dominance=0, SLOs clean, and LCB(ΔÛ) ≥ +5%
- Lower confidence bound must clear +5% threshold
- Comprehensive decision audit trail
"""

import os
import sys
import json
import numpy as np
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime, timedelta
from dataclasses import dataclass, asdict
from enum import Enum

# Import our custom modules
sys.path.append(str(Path(__file__).parent))
from cuped_analyzer import CUPEDAnalyzer, BootstrapResult
from safety_monitor import SafetyMonitor, SafetyStatus

class DecisionOutcome(Enum):
    """Promotion decision outcomes."""
    PROMOTE = "PROMOTE"
    REJECT = "REJECT"
    CONTINUE = "CONTINUE"
    ABORT = "ABORT"

@dataclass
class PromotionCriteria:
    """Promotion criteria configuration."""
    dominance_tolerance: int = 0  # Must be exactly 0
    slos_must_be_clean: bool = True
    lcb_threshold: float = 0.05  # LCB(ΔÛ) ≥ +5%
    confidence_level: float = 0.95
    minimum_episode_count: int = 100  # Per arm
    minimum_duration_hours: float = 2.5

@dataclass
class CriteriaEvaluation:
    """Individual criteria evaluation result."""
    criterion_name: str
    required_value: Any
    actual_value: Any
    passed: bool
    margin: Optional[float]
    description: str
    critical: bool = True

@dataclass
class PromotionDecision:
    """Comprehensive promotion decision with full audit trail."""
    timestamp: datetime
    decision_outcome: DecisionOutcome
    confidence_level: float
    
    # Core criteria evaluations
    dominance_evaluation: CriteriaEvaluation
    slo_evaluation: CriteriaEvaluation
    lcb_evaluation: CriteriaEvaluation
    
    # Supporting metrics
    raw_uplift: float
    cuped_uplift: float
    bootstrap_ci: BootstrapResult
    episode_counts: Dict[str, int]
    test_duration_hours: float
    
    # Decision rationale
    decision_factors: List[str]
    risk_factors: List[str]
    recommendation: str
    
    # Audit information
    decision_maker: str
    review_required: bool
    approval_level: str  # "automatic", "manual_review", "executive_approval"

class PromotionDecisionEngine:
    """Engine for making promotion decisions based on canary results."""
    
    def __init__(self, criteria: Optional[PromotionCriteria] = None):
        """Initialize promotion decision engine."""
        self.criteria = criteria or PromotionCriteria()
        self.decision_history: List[PromotionDecision] = []
        
        print(f"⚖️  Promotion Decision Engine initialized")
        print(f"LCB threshold: {self.criteria.lcb_threshold:.1%}")
        print(f"Dominance tolerance: {self.criteria.dominance_tolerance}")
        print(f"Confidence level: {self.criteria.confidence_level:.1%}")
    
    def evaluate_promotion(self, 
                          canary_results: Dict[str, Any],
                          safety_status: SafetyStatus,
                          cuped_analysis: Dict[str, Any],
                          test_metadata: Dict[str, Any]) -> PromotionDecision:
        """
        Evaluate promotion decision based on all canary data.
        
        Args:
            canary_results: Raw canary experiment results
            safety_status: Current safety status
            cuped_analysis: CUPED uplift analysis results
            test_metadata: Test execution metadata
            
        Returns:
            Comprehensive promotion decision
        """
        print(f"⚖️  Evaluating promotion decision...")
        
        timestamp = datetime.now()
        
        # Extract key metrics
        bootstrap_ci = self._extract_bootstrap_ci(cuped_analysis)
        episode_counts = self._extract_episode_counts(canary_results)
        test_duration = self._extract_test_duration(test_metadata)
        raw_uplift = canary_results.get('raw_uplift', 0.0)
        cuped_uplift = cuped_analysis.get('uplift_estimate', 0.0)
        
        # Evaluate each promotion criterion
        dominance_eval = self._evaluate_dominance_criterion(safety_status)
        slo_eval = self._evaluate_slo_criterion(safety_status)  
        lcb_eval = self._evaluate_lcb_criterion(bootstrap_ci)
        
        # Determine overall decision
        decision_outcome = self._determine_decision_outcome([dominance_eval, slo_eval, lcb_eval])
        
        # Generate decision factors and recommendations
        decision_factors = self._generate_decision_factors([dominance_eval, slo_eval, lcb_eval])
        risk_factors = self._identify_risk_factors(canary_results, safety_status, cuped_analysis)
        recommendation = self._generate_recommendation(decision_outcome, risk_factors)
        
        # Determine approval level
        approval_level = self._determine_approval_level(decision_outcome, risk_factors)
        
        # Create comprehensive decision
        decision = PromotionDecision(
            timestamp=timestamp,
            decision_outcome=decision_outcome,
            confidence_level=self.criteria.confidence_level,
            dominance_evaluation=dominance_eval,
            slo_evaluation=slo_eval,
            lcb_evaluation=lcb_eval,
            raw_uplift=raw_uplift,
            cuped_uplift=cuped_uplift,
            bootstrap_ci=bootstrap_ci,
            episode_counts=episode_counts,
            test_duration_hours=test_duration,
            decision_factors=decision_factors,
            risk_factors=risk_factors,
            recommendation=recommendation,
            decision_maker="automated_engine",
            review_required=approval_level != "automatic",
            approval_level=approval_level
        )
        
        self.decision_history.append(decision)
        
        # Print decision summary
        self._print_decision_summary(decision)
        
        return decision
    
    def _extract_bootstrap_ci(self, cuped_analysis: Dict[str, Any]) -> BootstrapResult:
        """Extract bootstrap confidence interval from CUPED analysis."""
        uplift_analysis = cuped_analysis.get('uplift_analysis', {})
        bootstrap_ci_data = uplift_analysis.get('bootstrap_ci', {})
        
        return BootstrapResult(
            statistic=bootstrap_ci_data.get('statistic', 0.0),
            confidence_level=bootstrap_ci_data.get('confidence_level', 0.95),
            lower_bound=bootstrap_ci_data.get('lower_bound', 0.0),
            upper_bound=bootstrap_ci_data.get('upper_bound', 0.0),
            method=bootstrap_ci_data.get('method', 'BCa'),
            bootstrap_samples=bootstrap_ci_data.get('bootstrap_samples', 10000)
        )
    
    def _extract_episode_counts(self, canary_results: Dict[str, Any]) -> Dict[str, int]:
        """Extract episode counts per arm."""
        return {
            'A0': canary_results.get('arm_A0_episodes', 0),
            'A1': canary_results.get('arm_A1_episodes', 0),
            'total': canary_results.get('total_episodes', 0)
        }
    
    def _extract_test_duration(self, test_metadata: Dict[str, Any]) -> float:
        """Extract test duration in hours."""
        if 'start_time' in test_metadata and 'end_time' in test_metadata:
            start = datetime.fromisoformat(test_metadata['start_time'])
            end = datetime.fromisoformat(test_metadata['end_time'])
            return (end - start).total_seconds() / 3600
        
        return test_metadata.get('duration_hours', 0.0)
    
    def _evaluate_dominance_criterion(self, safety_status: SafetyStatus) -> CriteriaEvaluation:
        """Evaluate dominance violations criterion."""
        # Count dominance violations from safety status
        dominance_violations = 0
        for violation in safety_status.active_violations:
            if 'dominance' in violation.slo_name.lower():
                dominance_violations += 1
        
        # Check overall safety status for any kill switches
        if safety_status.kill_switch_active and safety_status.emergency_reason and 'dominance' in safety_status.emergency_reason.lower():
            dominance_violations = max(dominance_violations, 1)
        
        passed = dominance_violations <= self.criteria.dominance_tolerance
        
        return CriteriaEvaluation(
            criterion_name="dominance_violations",
            required_value=self.criteria.dominance_tolerance,
            actual_value=dominance_violations,
            passed=passed,
            margin=float(self.criteria.dominance_tolerance - dominance_violations),
            description=f"Dominance violations must be ≤ {self.criteria.dominance_tolerance}",
            critical=True
        )
    
    def _evaluate_slo_criterion(self, safety_status: SafetyStatus) -> CriteriaEvaluation:
        """Evaluate SLOs clean criterion."""
        slos_clean = safety_status.overall_safe and not safety_status.kill_switch_active
        
        violation_count = len(safety_status.active_violations)
        
        return CriteriaEvaluation(
            criterion_name="slos_clean",
            required_value=True,
            actual_value=slos_clean,
            passed=slos_clean,
            margin=None,
            description=f"All SLOs must be clean (current violations: {violation_count})",
            critical=True
        )
    
    def _evaluate_lcb_criterion(self, bootstrap_ci: BootstrapResult) -> CriteriaEvaluation:
        """Evaluate lower confidence bound criterion."""
        lcb_value = bootstrap_ci.lower_bound
        threshold = self.criteria.lcb_threshold
        passed = lcb_value >= threshold
        margin = lcb_value - threshold
        
        return CriteriaEvaluation(
            criterion_name="lcb_threshold",
            required_value=threshold,
            actual_value=lcb_value,
            passed=passed,
            margin=margin,
            description=f"LCB(ΔÛ) must be ≥ {threshold:.1%}",
            critical=True
        )
    
    def _determine_decision_outcome(self, evaluations: List[CriteriaEvaluation]) -> DecisionOutcome:
        """Determine overall decision outcome based on criteria evaluations."""
        critical_evaluations = [eval for eval in evaluations if eval.critical]
        
        # All critical criteria must pass for promotion
        all_critical_passed = all(eval.passed for eval in critical_evaluations)
        
        if all_critical_passed:
            return DecisionOutcome.PROMOTE
        else:
            # Check if any safety-critical failures warrant abort
            dominance_failed = any(eval.criterion_name == 'dominance_violations' and not eval.passed for eval in evaluations)
            slo_failed = any(eval.criterion_name == 'slos_clean' and not eval.passed for eval in evaluations)
            
            if dominance_failed or slo_failed:
                return DecisionOutcome.ABORT
            else:
                return DecisionOutcome.REJECT
    
    def _generate_decision_factors(self, evaluations: List[CriteriaEvaluation]) -> List[str]:
        """Generate decision factors from criteria evaluations."""
        factors = []
        
        for evaluation in evaluations:
            status = "PASS" if evaluation.passed else "FAIL"
            
            if evaluation.margin is not None:
                if evaluation.criterion_name == "lcb_threshold":
                    margin_str = f" (margin: {evaluation.margin:+.4f})"
                else:
                    margin_str = f" (margin: {evaluation.margin:+.1f})"
            else:
                margin_str = ""
            
            factors.append(f"{evaluation.criterion_name}: {status}{margin_str}")
        
        return factors
    
    def _identify_risk_factors(self, canary_results: Dict[str, Any], 
                             safety_status: SafetyStatus,
                             cuped_analysis: Dict[str, Any]) -> List[str]:
        """Identify risk factors that may affect the decision."""
        risk_factors = []
        
        # Sample size risks
        episode_counts = self._extract_episode_counts(canary_results)
        min_episodes = min(episode_counts.get('A0', 0), episode_counts.get('A1', 0))
        
        if min_episodes < self.criteria.minimum_episode_count:
            risk_factors.append(f"Low sample size: {min_episodes} episodes (minimum: {self.criteria.minimum_episode_count})")
        
        # Duration risks
        duration = self._extract_test_duration(canary_results.get('metadata', {}))
        if duration < self.criteria.minimum_duration_hours:
            risk_factors.append(f"Short test duration: {duration:.1f}h (minimum: {self.criteria.minimum_duration_hours}h)")
        
        # Confidence interval width
        bootstrap_ci = self._extract_bootstrap_ci(cuped_analysis)
        ci_width = bootstrap_ci.upper_bound - bootstrap_ci.lower_bound
        if ci_width > 0.10:  # >10% confidence interval width
            risk_factors.append(f"Wide confidence interval: {ci_width:.1%} (indicates high uncertainty)")
        
        # Safety concerns
        if safety_status.active_violations:
            violation_types = [v.slo_name for v in safety_status.active_violations]
            risk_factors.append(f"Active safety violations: {violation_types}")
        
        # Statistical significance
        if not bootstrap_ci.significant_positive:
            risk_factors.append("Uplift not statistically significant (CI includes 0)")
        
        return risk_factors
    
    def _generate_recommendation(self, decision_outcome: DecisionOutcome, 
                               risk_factors: List[str]) -> str:
        """Generate detailed recommendation based on decision and risks."""
        base_recommendations = {
            DecisionOutcome.PROMOTE: "Promote A1 to production immediately. All criteria met with acceptable risk profile.",
            DecisionOutcome.REJECT: "Do not promote A1. Performance criteria not met but system is safe for continued testing.",
            DecisionOutcome.CONTINUE: "Continue monitoring. Need more data to make confident decision.",
            DecisionOutcome.ABORT: "Abort A1 immediately. Safety criteria violated or system unstable."
        }
        
        base_recommendation = base_recommendations[decision_outcome]
        
        if risk_factors:
            risk_summary = f" Risk factors to consider: {'; '.join(risk_factors[:3])}"  # Top 3 risks
            if len(risk_factors) > 3:
                risk_summary += f" (+{len(risk_factors)-3} more)"
        else:
            risk_summary = " No significant risk factors identified."
        
        return base_recommendation + risk_summary
    
    def _determine_approval_level(self, decision_outcome: DecisionOutcome, 
                                risk_factors: List[str]) -> str:
        """Determine required approval level for the decision."""
        if decision_outcome == DecisionOutcome.ABORT:
            return "automatic"  # Safety aborts are automatic
        
        elif decision_outcome == DecisionOutcome.PROMOTE:
            if len(risk_factors) == 0:
                return "automatic"
            elif len(risk_factors) <= 2:
                return "manual_review"
            else:
                return "executive_approval"
        
        else:  # REJECT or CONTINUE
            return "manual_review"
    
    def _print_decision_summary(self, decision: PromotionDecision):
        """Print formatted decision summary."""
        print(f"\n{'='*70}")
        print("⚖️  PROMOTION DECISION SUMMARY")
        print('='*70)
        
        # Decision header
        outcome_emoji = {
            DecisionOutcome.PROMOTE: "✅",
            DecisionOutcome.REJECT: "❌", 
            DecisionOutcome.CONTINUE: "⏸️",
            DecisionOutcome.ABORT: "🛑"
        }
        
        print(f"{outcome_emoji[decision.decision_outcome]} DECISION: {decision.decision_outcome.value}")
        print(f"Timestamp: {decision.timestamp.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Confidence Level: {decision.confidence_level:.0%}")
        print(f"Approval Level: {decision.approval_level.replace('_', ' ').title()}")
        
        # Criteria evaluation
        print(f"\nCriteria Evaluation:")
        for eval_name, evaluation in [
            ("Dominance", decision.dominance_evaluation),
            ("SLOs", decision.slo_evaluation), 
            ("LCB", decision.lcb_evaluation)
        ]:
            status = "✅ PASS" if evaluation.passed else "❌ FAIL"
            print(f"  {eval_name}: {status} ({evaluation.actual_value} vs {evaluation.required_value})")
        
        # Key metrics
        print(f"\nKey Metrics:")
        print(f"  Raw uplift: {decision.raw_uplift:.4f}")
        print(f"  CUPED uplift: {decision.cuped_uplift:.4f}")
        print(f"  95% CI: [{decision.bootstrap_ci.lower_bound:.4f}, {decision.bootstrap_ci.upper_bound:.4f}]")
        print(f"  Episodes: A0={decision.episode_counts.get('A0', 0)}, A1={decision.episode_counts.get('A1', 0)}")
        print(f"  Duration: {decision.test_duration_hours:.1f} hours")
        
        # Decision factors
        print(f"\nDecision Factors:")
        for i, factor in enumerate(decision.decision_factors, 1):
            print(f"  {i}. {factor}")
        
        # Risk factors
        if decision.risk_factors:
            print(f"\nRisk Factors:")
            for i, risk in enumerate(decision.risk_factors, 1):
                print(f"  {i}. {risk}")
        
        # Recommendation
        print(f"\nRecommendation:")
        print(f"  {decision.recommendation}")
        
        print('='*70)
    
    def save_decision(self, decision: PromotionDecision, output_file: str):
        """Save promotion decision to file."""
        decision_data = asdict(decision)
        
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(decision_data, f, indent=2, default=str)
        
        print(f"📁 Promotion decision saved to: {output_path}")
    
    def get_decision_history(self) -> List[Dict[str, Any]]:
        """Get history of all decisions made."""
        return [asdict(decision) for decision in self.decision_history]


def simulate_promotion_decision():
    """Simulate promotion decision scenarios."""
    print("🧪 Simulating Promotion Decision Scenarios")
    
    # Initialize decision engine
    engine = PromotionDecisionEngine()
    
    # Test scenarios
    scenarios = [
        {
            'name': 'Perfect Promotion Case',
            'canary_results': {
                'raw_uplift': 0.065,
                'arm_A0_episodes': 1000,
                'arm_A1_episodes': 1000,
                'total_episodes': 2000,
                'metadata': {
                    'start_time': (datetime.now() - timedelta(hours=3)).isoformat(),
                    'end_time': datetime.now().isoformat()
                }
            },
            'safety_status': SafetyStatus(
                timestamp=datetime.now(),
                overall_safe=True,
                active_violations=[],
                slo_evaluations={},
                kill_switch_active=False,
                emergency_reason=None
            ),
            'cuped_analysis': {
                'uplift_estimate': 0.058,
                'uplift_analysis': {
                    'bootstrap_ci': {
                        'statistic': 0.058,
                        'confidence_level': 0.95,
                        'lower_bound': 0.053,  # Above 5% threshold
                        'upper_bound': 0.063,
                        'method': 'BCa',
                        'bootstrap_samples': 10000
                    }
                }
            }
        },
        {
            'name': 'Dominance Violation Case',
            'canary_results': {
                'raw_uplift': 0.075,
                'arm_A0_episodes': 800,
                'arm_A1_episodes': 800,
                'total_episodes': 1600
            },
            'safety_status': SafetyStatus(
                timestamp=datetime.now(),
                overall_safe=False,
                active_violations=[],  # Dominance handled by kill switch
                slo_evaluations={},
                kill_switch_active=True,
                emergency_reason="SLO violation: dominance_violations"
            ),
            'cuped_analysis': {
                'uplift_estimate': 0.068,
                'uplift_analysis': {
                    'bootstrap_ci': {
                        'statistic': 0.068,
                        'confidence_level': 0.95,
                        'lower_bound': 0.057,
                        'upper_bound': 0.079,
                        'method': 'BCa',
                        'bootstrap_samples': 10000
                    }
                }
            }
        },
        {
            'name': 'Low Confidence Case',
            'canary_results': {
                'raw_uplift': 0.045,
                'arm_A0_episodes': 500,
                'arm_A1_episodes': 500,
                'total_episodes': 1000
            },
            'safety_status': SafetyStatus(
                timestamp=datetime.now(),
                overall_safe=True,
                active_violations=[],
                slo_evaluations={},
                kill_switch_active=False,
                emergency_reason=None
            ),
            'cuped_analysis': {
                'uplift_estimate': 0.038,
                'uplift_analysis': {
                    'bootstrap_ci': {
                        'statistic': 0.038,
                        'confidence_level': 0.95,
                        'lower_bound': 0.022,  # Below 5% threshold
                        'upper_bound': 0.054,
                        'method': 'BCa',
                        'bootstrap_samples': 10000
                    }
                }
            }
        }
    ]
    
    results = {}
    
    for scenario in scenarios:
        print(f"\n🎯 Testing Scenario: {scenario['name']}")
        print("-" * 50)
        
        decision = engine.evaluate_promotion(
            canary_results=scenario['canary_results'],
            safety_status=scenario['safety_status'],
            cuped_analysis=scenario['cuped_analysis'],
            test_metadata=scenario['canary_results'].get('metadata', {})
        )
        
        results[scenario['name']] = {
            'decision_outcome': decision.decision_outcome.value,
            'dominance_passed': decision.dominance_evaluation.passed,
            'slo_passed': decision.slo_evaluation.passed,
            'lcb_passed': decision.lcb_evaluation.passed,
            'approval_level': decision.approval_level,
            'risk_factors_count': len(decision.risk_factors)
        }
    
    return {
        'scenario_results': results,
        'decision_history': engine.get_decision_history()
    }


def main():
    """Main function for promotion decision testing."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Promotion Decision Engine')
    parser.add_argument('--canary-results',
                       help='JSON file with canary results')
    parser.add_argument('--safety-status',
                       help='JSON file with safety status')
    parser.add_argument('--cuped-analysis',
                       help='JSON file with CUPED analysis')
    parser.add_argument('--simulate',
                       action='store_true',
                       help='Run simulation mode')
    parser.add_argument('--output',
                       default='artifacts/promotion/decision_results.json',
                       help='Output file for decision results')
    
    args = parser.parse_args()
    
    try:
        if args.simulate or not (args.canary_results and args.safety_status and args.cuped_analysis):
            print("🧪 Running promotion decision simulation...")
            results = simulate_promotion_decision()
            
        else:
            # Load real data and make decision
            engine = PromotionDecisionEngine()
            
            # Load data files
            with open(args.canary_results, 'r') as f:
                canary_results = json.load(f)
            
            with open(args.safety_status, 'r') as f:
                safety_data = json.load(f)
            
            with open(args.cuped_analysis, 'r') as f:
                cuped_analysis = json.load(f)
            
            # Create safety status object (simplified)
            from safety_monitor import SafetyStatus
            safety_status = SafetyStatus(
                timestamp=datetime.now(),
                overall_safe=safety_data.get('overall_safe', True),
                active_violations=[],
                slo_evaluations={},
                kill_switch_active=safety_data.get('kill_switch_active', False),
                emergency_reason=safety_data.get('emergency_reason')
            )
            
            # Make decision
            decision = engine.evaluate_promotion(
                canary_results=canary_results,
                safety_status=safety_status,
                cuped_analysis=cuped_analysis,
                test_metadata=canary_results.get('metadata', {})
            )
            
            results = {
                'final_decision': asdict(decision),
                'decision_history': engine.get_decision_history()
            }
        
        # Save results
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        print(f"\n📁 Results saved to: {output_path}")
        
        # Return exit code based on decision
        if 'final_decision' in results:
            decision_outcome = results['final_decision']['decision_outcome']
            if decision_outcome == 'PROMOTE':
                return 0
            elif decision_outcome == 'ABORT':
                return 2
            else:
                return 1
        
        return 0
        
    except Exception as e:
        print(f"❌ Promotion decision failed: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    exit(main())