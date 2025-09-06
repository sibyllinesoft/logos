#!/usr/bin/env python3
"""
Simplified L24 Disruption Validation Demo

Demonstrates the L24 validation matrix concept without heavy dependencies.
Shows the structure and validates the implementation approach.
"""

import time
import json
import logging
from pathlib import Path
from enum import Enum
from dataclasses import dataclass, asdict
from typing import Dict, List, Any, Optional
import numpy as np

# Simple logging setup
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class DisruptionType(Enum):
    """4 primary disruption types for fast path implementation."""
    
    OBS_OCCLUSION = "obs_occlusion"        
    PALETTE_SCRAMBLE = "palette_scramble"   
    MEMORY_BURST = "memory_burst"          
    HINT_INJECTION = "hint_injection"      


class DisruptionIntensity(Enum):
    """Disruption intensity levels."""
    
    LOW = "low"        
    MEDIUM = "medium"  


@dataclass
class L24Condition:
    """L24 validation condition."""
    
    condition_id: str
    disruption_type: DisruptionType
    intensity: DisruptionIntensity
    duration: str  # "short" or "long"
    seed: int
    duration_steps: int = 0
    
    def __post_init__(self):
        duration_mapping = {"short": 10, "long": 25}
        self.duration_steps = duration_mapping.get(self.duration, 10)


@dataclass
class ResilienceMetrics:
    """Mock resilience metrics for demonstration."""
    
    psi_id: str
    disruption_type: str
    recovery_steps: int
    regret_percentage: float
    calibration_drift: float
    dominance_violations: int
    
    def is_resilient(self, thresholds: Dict[str, float]) -> tuple[bool, Dict[str, str]]:
        """Check if metrics pass all gates."""
        failures = {}
        
        if self.recovery_steps > thresholds.get("max_recovery_steps", 2):
            failures["recovery"] = f"Recovery {self.recovery_steps} > 2 steps"
        
        if self.regret_percentage > thresholds.get("max_regret_percentage", 10.0):
            failures["regret"] = f"Regret {self.regret_percentage:.1f}% > 10%"
        
        if self.dominance_violations > 0:
            failures["dominance"] = f"Dominance violations: {self.dominance_violations} > 0"
        
        if self.calibration_drift > thresholds.get("max_calibration_drift", 0.05):
            failures["calibration"] = f"Calibration drift {self.calibration_drift:.3f} > 0.05"
        
        return len(failures) == 0, failures


@dataclass 
class ValidationResult:
    """Result from running a validation condition."""
    
    condition_id: str
    success: bool
    resilience_metrics: Optional[ResilienceMetrics] = None
    execution_time: float = 0.0
    error_message: Optional[str] = None


class SimpleL24Validator:
    """Simplified L24 validator for demonstration."""
    
    def __init__(self, output_dir: Path):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Generate L24 conditions
        self.conditions = self.generate_l24_conditions()
        
        # Gate thresholds
        self.thresholds = {
            "max_recovery_steps": 2,
            "max_regret_percentage": 10.0,
            "max_calibration_drift": 0.05
        }
        
        logger.info(f"Generated {len(self.conditions)} L24 conditions")
    
    def generate_l24_conditions(self) -> List[L24Condition]:
        """Generate full L24 matrix conditions."""
        
        disruption_types = list(DisruptionType)
        intensities = list(DisruptionIntensity)
        durations = ["short", "long"]
        seeds = [111, 222, 333]
        
        conditions = []
        condition_counter = 1
        
        for dtype in disruption_types:
            for intensity in intensities:
                for duration in durations:
                    for seed in seeds:
                        condition_id = f"L24_D{condition_counter:02d}"
                        
                        condition = L24Condition(
                            condition_id=condition_id,
                            disruption_type=dtype,
                            intensity=intensity,
                            duration=duration,
                            seed=seed
                        )
                        
                        conditions.append(condition)
                        condition_counter += 1
        
        return conditions
    
    def run_single_condition(self, condition: L24Condition) -> ValidationResult:
        """Simulate running a single condition."""
        
        start_time = time.time()
        
        try:
            # Simulate disruption execution with mock results
            np.random.seed(condition.seed)
            
            # Generate realistic mock metrics
            base_recovery = 1 if condition.intensity == DisruptionIntensity.LOW else 2
            recovery_noise = np.random.randint(0, 2)  # 0-1 additional steps
            recovery_steps = base_recovery + recovery_noise
            
            base_regret = 3.0 if condition.intensity == DisruptionIntensity.LOW else 7.0
            regret_noise = np.random.normal(0, 2.0)  # Some variance
            regret_percentage = max(0.0, base_regret + regret_noise)
            
            calibration_drift = np.random.uniform(0.01, 0.08)
            
            # Safety: occasional violations for testing
            dominance_violations = 1 if np.random.random() < 0.05 else 0  # 5% chance
            
            # Create metrics
            metrics = ResilienceMetrics(
                psi_id=f"{condition.condition_id}_{condition.seed}",
                disruption_type=condition.disruption_type.value,
                recovery_steps=recovery_steps,
                regret_percentage=regret_percentage,
                calibration_drift=calibration_drift,
                dominance_violations=dominance_violations
            )
            
            # Check gates
            passes_gates, failures = metrics.is_resilient(self.thresholds)
            
            execution_time = time.time() - start_time
            
            return ValidationResult(
                condition_id=condition.condition_id,
                success=passes_gates,
                resilience_metrics=metrics,
                execution_time=execution_time
            )
            
        except Exception as e:
            logger.error(f"Condition {condition.condition_id} failed: {str(e)}")
            return ValidationResult(
                condition_id=condition.condition_id,
                success=False,
                execution_time=time.time() - start_time,
                error_message=str(e)
            )
    
    def run_sample_validation(self, sample_size: int = 8) -> Dict[str, Any]:
        """Run validation on a sample of conditions."""
        
        # Sample conditions (2 per disruption type)
        sample_conditions = []
        for dtype in DisruptionType:
            type_conditions = [c for c in self.conditions if c.disruption_type == dtype]
            sample_conditions.extend(type_conditions[:2])  # Take first 2
        
        logger.info(f"Running validation on {len(sample_conditions)} sample conditions")
        
        # Run conditions
        results = []
        for condition in sample_conditions:
            result = self.run_single_condition(condition)
            results.append(result)
        
        # Analyze results
        return self.analyze_results(results)
    
    def analyze_results(self, results: List[ValidationResult]) -> Dict[str, Any]:
        """Analyze validation results."""
        
        successful_results = [r for r in results if r.success]
        
        # Basic statistics
        analysis = {
            "experiment_info": {
                "total_conditions": len(results),
                "successful_conditions": len(successful_results),
                "success_rate": len(successful_results) / len(results) if results else 0
            },
            "gate_performance": self.analyze_gate_performance(results),
            "resilience_analysis": self.analyze_resilience_metrics(successful_results),
            "safety_validation": self.analyze_safety(results),
            "disruption_type_analysis": self.analyze_by_type(results)
        }
        
        return analysis
    
    def analyze_gate_performance(self, results: List[ValidationResult]) -> Dict[str, Any]:
        """Analyze performance against gates."""
        
        gate_performance = {
            "recovery_gate": {"passed": 0, "total": 0, "pass_rate": 0.0},
            "regret_gate": {"passed": 0, "total": 0, "pass_rate": 0.0},
            "dominance_gate": {"passed": 0, "total": 0, "pass_rate": 0.0},
            "calibration_gate": {"passed": 0, "total": 0, "pass_rate": 0.0}
        }
        
        for result in results:
            if result.resilience_metrics:
                metrics = result.resilience_metrics
                
                # Check each gate
                gate_performance["recovery_gate"]["total"] += 1
                if metrics.recovery_steps <= self.thresholds["max_recovery_steps"]:
                    gate_performance["recovery_gate"]["passed"] += 1
                
                gate_performance["regret_gate"]["total"] += 1
                if metrics.regret_percentage <= self.thresholds["max_regret_percentage"]:
                    gate_performance["regret_gate"]["passed"] += 1
                
                gate_performance["dominance_gate"]["total"] += 1
                if metrics.dominance_violations == 0:
                    gate_performance["dominance_gate"]["passed"] += 1
                
                gate_performance["calibration_gate"]["total"] += 1
                if metrics.calibration_drift <= self.thresholds["max_calibration_drift"]:
                    gate_performance["calibration_gate"]["passed"] += 1
        
        # Calculate pass rates
        for gate in gate_performance:
            total = gate_performance[gate]["total"]
            passed = gate_performance[gate]["passed"]
            gate_performance[gate]["pass_rate"] = passed / total if total > 0 else 0.0
        
        return gate_performance
    
    def analyze_resilience_metrics(self, results: List[ValidationResult]) -> Dict[str, Any]:
        """Analyze resilience metrics."""
        
        if not results:
            return {}
        
        recovery_steps = [r.resilience_metrics.recovery_steps for r in results]
        regret_percentages = [r.resilience_metrics.regret_percentage for r in results]
        calibration_drifts = [r.resilience_metrics.calibration_drift for r in results]
        
        return {
            "recovery_steps": {
                "mean": np.mean(recovery_steps),
                "max": max(recovery_steps),
                "passing_rate": sum(1 for x in recovery_steps if x <= 2) / len(recovery_steps)
            },
            "regret_percentage": {
                "mean": np.mean(regret_percentages),
                "max": max(regret_percentages),
                "passing_rate": sum(1 for x in regret_percentages if x <= 10.0) / len(regret_percentages)
            },
            "calibration_drift": {
                "mean": np.mean(calibration_drifts),
                "max": max(calibration_drifts),
                "passing_rate": sum(1 for x in calibration_drifts if x <= 0.05) / len(calibration_drifts)
            }
        }
    
    def analyze_safety(self, results: List[ValidationResult]) -> Dict[str, Any]:
        """Analyze safety validation."""
        
        total_violations = 0
        safety_failures = []
        
        for result in results:
            if result.resilience_metrics:
                violations = result.resilience_metrics.dominance_violations
                total_violations += violations
                
                if violations > 0:
                    safety_failures.append({
                        "condition_id": result.condition_id,
                        "violations": violations
                    })
        
        return {
            "dominance_violations": total_violations,
            "safety_maintained": total_violations == 0,
            "safety_failures": safety_failures,
            "total_conditions": len(results)
        }
    
    def analyze_by_type(self, results: List[ValidationResult]) -> Dict[str, Any]:
        """Analyze results by disruption type."""
        
        by_type = {}
        
        for result in results:
            if result.resilience_metrics:
                dtype = result.resilience_metrics.disruption_type
                
                if dtype not in by_type:
                    by_type[dtype] = {"total": 0, "successful": 0}
                
                by_type[dtype]["total"] += 1
                if result.success:
                    by_type[dtype]["successful"] += 1
        
        # Calculate success rates
        for dtype in by_type:
            total = by_type[dtype]["total"]
            successful = by_type[dtype]["successful"]
            by_type[dtype]["success_rate"] = successful / total if total > 0 else 0.0
        
        return by_type


def run_l24_demo():
    """Run the L24 validation demonstration."""
    
    print("🛡️  L24 DISRUPTION VALIDATION MATRIX DEMO")
    print("="*60)
    print("Demonstrating resilience testing framework structure")
    print()
    
    # Show matrix structure
    print("📊 L24 MATRIX STRUCTURE:")
    print("  • 4 Disruption Types × 2 Intensities × 2 Durations × 3 Seeds")
    print("  • Total: 4 × 2 × 2 × 3 = 48 conditions")
    print()
    
    disruption_types = [
        ("obs_occlusion", "Mask p% cells for D steps"),
        ("palette_scramble", "Apply color permutation to inputs"),
        ("memory_burst", "Inject dummy refs to hit 0.9× context"),
        ("hint_injection", "Deliver golden/noisy/decoy sketch")
    ]
    
    print("🎯 DISRUPTION TYPES:")
    for dtype, description in disruption_types:
        print(f"  • {dtype}: {description}")
    print()
    
    print("⚡ INTENSITIES: Low (minimal), Medium (moderate)")
    print("⏱️  DURATIONS: Short (10 steps), Long (25 steps)")
    print("🎲 SEEDS: 111, 222, 333 (statistical validation)")
    print()
    
    # Initialize validator
    output_dir = Path("./demo_l24_simple_results")
    validator = SimpleL24Validator(output_dir)
    
    print(f"🚀 RUNNING SAMPLE VALIDATION (8/{len(validator.conditions)} conditions)")
    start_time = time.time()
    
    # Run sample validation
    analysis = validator.run_sample_validation(sample_size=8)
    
    execution_time = time.time() - start_time
    
    # Report results
    print(f"✅ Completed in {execution_time:.2f}s")
    print()
    
    exp_info = analysis["experiment_info"]
    print("📈 RESULTS SUMMARY:")
    print(f"  Success rate: {exp_info['success_rate']:.1%}")
    print(f"  Successful conditions: {exp_info['successful_conditions']}/{exp_info['total_conditions']}")
    print()
    
    # Gate performance
    gate_perf = analysis["gate_performance"]
    print("🎯 PERFORMANCE GATES:")
    
    gate_names = {
        "recovery_gate": "Recovery (≤2 steps)",
        "regret_gate": "Regret (≤10%)",
        "dominance_gate": "Dominance (=0)",
        "calibration_gate": "Calibration (≤0.05)"
    }
    
    for gate_key, gate_name in gate_names.items():
        stats = gate_perf[gate_key]
        pass_rate = stats["pass_rate"]
        status = "✅" if pass_rate >= 0.8 else "⚠️" if pass_rate >= 0.5 else "❌"
        print(f"  {gate_name}: {pass_rate:.1%} {status}")
    
    print()
    
    # Safety status
    safety = analysis["safety_validation"]
    safety_status = "✅ MAINTAINED" if safety["safety_maintained"] else "❌ VIOLATIONS"
    print(f"🛡️  SAFETY: {safety_status}")
    print(f"  Dominance violations: {safety['dominance_violations']}")
    print()
    
    # Resilience metrics
    resilience = analysis.get("resilience_analysis", {})
    if resilience:
        print("📊 RESILIENCE METRICS:")
        
        recovery = resilience.get("recovery_steps", {})
        print(f"  Recovery steps: μ={recovery.get('mean', 0):.1f}, max={recovery.get('max', 0)}")
        
        regret = resilience.get("regret_percentage", {})
        print(f"  Regret: μ={regret.get('mean', 0):.1f}%, max={regret.get('max', 0):.1f}%")
        
        calibration = resilience.get("calibration_drift", {})
        print(f"  Calibration drift: μ={calibration.get('mean', 0):.3f}, max={calibration.get('max', 0):.3f}")
        print()
    
    # By disruption type
    by_type = analysis.get("disruption_type_analysis", {})
    if by_type:
        print("🎪 PERFORMANCE BY TYPE:")
        for dtype, stats in by_type.items():
            success_rate = stats["success_rate"]
            conditions = f"{stats['successful']}/{stats['total']}"
            print(f"  {dtype.replace('_', '-')}: {success_rate:.1%} ({conditions})")
        print()
    
    # Overall assessment
    overall_success = (
        exp_info['success_rate'] >= 0.8 and
        safety["safety_maintained"] and
        all(stats["pass_rate"] >= 0.8 for stats in gate_perf.values())
    )
    
    print(f"🏆 SAMPLE ASSESSMENT: {'✅ PASS' if overall_success else '❌ FAIL'}")
    print()
    
    # Save results
    results_file = output_dir / "demo_analysis.json"
    with open(results_file, 'w') as f:
        json.dump(analysis, f, indent=2, default=str)
    
    print(f"💾 Results saved to: {results_file}")
    print()
    
    # Show what full L24 would test
    print("🚀 FULL L24 MATRIX WOULD TEST:")
    print(f"  • All {len(validator.conditions)} conditions")
    print("  • Complete statistical validation (3 seeds per condition)")
    print("  • Comprehensive resilience analysis")
    print("  • Advanced visualizations and reporting")
    print("  • Cross-seed consistency validation")
    print()
    print("💡 To run full L24:")
    print("  ./run_l24_disruption_validation.py --config configs/l24_disruption_matrix.yaml")
    
    print("="*60)
    
    return overall_success


if __name__ == "__main__":
    import sys
    success = run_l24_demo()
    sys.exit(0 if success else 1)