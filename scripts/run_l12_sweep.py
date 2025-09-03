#!/usr/bin/env python3
"""
L12 Parameter Sweep for LRM V5 Systematic Failure Analysis

Executes 12-variant parameter sweep across scheduler configurations,
collecting comprehensive diagnostic data to identify architectural vs
parameter-specific failure modes.

Usage:
    python scripts/run_l12_sweep.py --config configs/lrm_v5_l12_sweep.yaml
"""

import json
import os
import sys
import time
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Dict, List, Any, Optional
import tempfile
import yaml
import subprocess
import logging

# Setup logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


@dataclass
class VariantResult:
    """Results from a single parameter variant"""

    name: str
    config: Dict[str, Any]
    success_rate_by_template: Dict[str, float]
    overall_success_rate: float
    probe_efficiency: float
    brier_score: float
    ece_score: float
    budget_violations: int
    dominance_violations: int
    diagnostic_data: Dict[str, Any]
    execution_time_s: float
    failed: bool = False
    error_message: Optional[str] = None


@dataclass
class SweepResults:
    """Complete L12 sweep results"""

    total_variants: int
    variants_executed: int
    variants_failed: int
    failure_threshold: float
    systematic_failure_detected: bool
    variant_results: List[VariantResult]
    cross_variant_analysis: Dict[str, Any]
    diagnostic_summary: Dict[str, Any]


def load_sweep_config(config_path: str) -> Dict[str, Any]:
    """Load the L12 sweep configuration"""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def create_variant_config(base_config: Dict, variant: Dict) -> Dict[str, Any]:
    """Create evaluation config for a specific parameter variant"""
    config = base_config.copy()

    # Update policy parameters based on variant
    if "scheduler" in variant:
        config["policy"]["epistemics"]["scheduler"] = variant["scheduler"]
    if "categorical_temp" in variant:
        config["policy"]["robust_bayes"]["categorical_temp"] = variant[
            "categorical_temp"
        ]
    if "entropy_lock_tau" in variant:
        config["policy"]["epistemics"]["entropy_lock_tau"] = variant["entropy_lock_tau"]
    if "max_probes_per_floor" in variant:
        config["policy"]["epistemics"]["max_probes_per_floor"] = variant[
            "max_probes_per_floor"
        ]

    return config


def run_single_variant(
    variant_config: Dict, variant_name: str, base_path: str
) -> VariantResult:
    """Execute a single parameter variant and collect results"""
    start_time = time.time()

    try:
        # Create temporary config file
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".yaml", delete=False
        ) as tmp_config:
            yaml.dump(variant_config, tmp_config)
            tmp_config_path = tmp_config.name

        # Create variant-specific output paths
        variant_dir = Path(f"{base_path}/artifacts/reports/lrm_v5_l12_variants")
        variant_dir.mkdir(parents=True, exist_ok=True)

        variant_report = variant_dir / f"{variant_name}_eval.json"
        variant_metrics = variant_dir / f"{variant_name}_metrics.jsonl"

        # Update config with variant-specific outputs
        variant_config["outputs"] = {
            "report_json": str(variant_report),
            "step_metrics": str(variant_metrics),
        }

        # Write updated config
        with open(tmp_config_path, "w") as f:
            yaml.dump(variant_config, f)

        logger.info(f"Executing variant: {variant_name}")

        # Execute evaluation
        cmd = [
            sys.executable,
            "scripts/eval_lrm.py",
            "--config",
            tmp_config_path,
            "--ckpt",
            "artifacts/models/lrm_v5/ckpt_best.pt",
        ]

        result = subprocess.run(cmd, cwd=base_path, capture_output=True, text=True)

        if result.returncode != 0:
            error_msg = f"Evaluation failed: {result.stderr}"
            logger.error(f"Variant {variant_name} failed: {error_msg}")
            return VariantResult(
                name=variant_name,
                config=variant_config,
                success_rate_by_template={},
                overall_success_rate=0.0,
                probe_efficiency=0.0,
                brier_score=1.0,
                ece_score=1.0,
                budget_violations=0,
                dominance_violations=0,
                diagnostic_data={},
                execution_time_s=time.time() - start_time,
                failed=True,
                error_message=error_msg,
            )

        # Load results
        with open(variant_report, "r") as f:
            eval_results = json.load(f)

        # Extract key metrics
        template_success = {}
        for template, data in eval_results.get(
            "unlock_success_by_template", {}
        ).items():
            template_success[template] = data.get("success_rate", 0.0)

        # Collect diagnostic data
        diagnostic_data = {
            "voi_ablation": eval_results.get("voi_ablation", {}),
            "leakage_guard": eval_results.get("leakage_guard", {}),
            "reprobe_on_shift": eval_results.get("reprobe_on_shift", {}),
            "median_epistemics_per_floor": eval_results.get(
                "median_epistemics_per_floor", 0
            ),
            "query_reduction_vs_v4": eval_results.get("query_reduction_vs_v4", {}),
        }

        execution_time = time.time() - start_time

        result_obj = VariantResult(
            name=variant_name,
            config=variant_config,
            success_rate_by_template=template_success,
            overall_success_rate=eval_results.get("overall_success", {}).get(
                "rate", 0.0
            ),
            probe_efficiency=eval_results.get("probe_efficiency_avg", 0.0),
            brier_score=eval_results.get("brier", 1.0),
            ece_score=eval_results.get("ece", 1.0),
            budget_violations=eval_results.get("budget_violation_rate", 0)
            * eval_results.get("floors_evaluated", 0),
            dominance_violations=eval_results.get("dominance_violation_rate", 0)
            * eval_results.get("floors_evaluated", 0),
            diagnostic_data=diagnostic_data,
            execution_time_s=execution_time,
            failed=False,
        )

        logger.info(
            f"Variant {variant_name} completed: {result_obj.overall_success_rate:.3f} success rate"
        )

        # Cleanup
        os.unlink(tmp_config_path)

        return result_obj

    except Exception as e:
        error_msg = f"Exception during variant execution: {str(e)}"
        logger.error(f"Variant {variant_name} failed with exception: {error_msg}")
        return VariantResult(
            name=variant_name,
            config=variant_config,
            success_rate_by_template={},
            overall_success_rate=0.0,
            probe_efficiency=0.0,
            brier_score=1.0,
            ece_score=1.0,
            budget_violations=0,
            dominance_violations=0,
            diagnostic_data={},
            execution_time_s=time.time() - start_time,
            failed=True,
            error_message=error_msg,
        )


def analyze_cross_variant_patterns(results: List[VariantResult]) -> Dict[str, Any]:
    """Analyze failure patterns across all variants"""

    if not results:
        return {"error": "No variant results to analyze"}

    # Success rate analysis
    success_rates = [r.overall_success_rate for r in results if not r.failed]
    template_patterns = {}

    # Per-template cross-variant analysis
    for template in ["numeric", "symbolic", "blocks", "combo"]:
        template_rates = []
        for result in results:
            if not result.failed and template in result.success_rate_by_template:
                template_rates.append(result.success_rate_by_template[template])

        if template_rates:
            template_patterns[template] = {
                "mean_success_rate": sum(template_rates) / len(template_rates),
                "min_success_rate": min(template_rates),
                "max_success_rate": max(template_rates),
                "variance": sum(
                    (r - sum(template_rates) / len(template_rates)) ** 2
                    for r in template_rates
                )
                / len(template_rates),
            }

    # Parameter effectiveness analysis
    scheduler_performance = {}
    temp_performance = {}

    for result in results:
        if result.failed:
            continue

        # Scheduler analysis
        scheduler = (
            result.config.get("policy", {})
            .get("epistemics", {})
            .get("scheduler", "unknown")
        )
        if scheduler not in scheduler_performance:
            scheduler_performance[scheduler] = []
        scheduler_performance[scheduler].append(result.overall_success_rate)

        # Temperature analysis
        temp = (
            result.config.get("policy", {})
            .get("robust_bayes", {})
            .get("categorical_temp", 0.4)
        )
        if temp not in temp_performance:
            temp_performance[temp] = []
        temp_performance[temp].append(result.overall_success_rate)

    return {
        "overall_performance": {
            "mean_success_rate": sum(success_rates) / len(success_rates)
            if success_rates
            else 0,
            "success_rate_range": [min(success_rates), max(success_rates)]
            if success_rates
            else [0, 0],
            "variants_executed": len([r for r in results if not r.failed]),
            "variants_failed": len([r for r in results if r.failed]),
        },
        "template_patterns": template_patterns,
        "scheduler_effectiveness": {
            scheduler: {
                "mean_performance": sum(rates) / len(rates),
                "sample_count": len(rates),
            }
            for scheduler, rates in scheduler_performance.items()
        },
        "temperature_effectiveness": {
            temp: {
                "mean_performance": sum(rates) / len(rates),
                "sample_count": len(rates),
            }
            for temp, rates in temp_performance.items()
        },
    }


def generate_systematic_failure_analysis(sweep_results: SweepResults) -> Dict[str, Any]:
    """Generate comprehensive failure analysis for architectural investigation"""

    analysis = {
        "executive_summary": {},
        "failure_classification": {},
        "architectural_indicators": {},
        "parameter_sensitivity": {},
        "diagnostic_insights": {},
        "recommendations": {},
    }

    # Executive summary
    successful_variants = [r for r in sweep_results.variant_results if not r.failed]
    if successful_variants:
        best_variant = max(successful_variants, key=lambda r: r.overall_success_rate)
        worst_variant = min(successful_variants, key=lambda r: r.overall_success_rate)

        analysis["executive_summary"] = {
            "systematic_failure_confirmed": sweep_results.systematic_failure_detected,
            "total_variants_tested": sweep_results.variants_executed,
            "best_variant_performance": {
                "name": best_variant.name,
                "success_rate": best_variant.overall_success_rate,
                "config": best_variant.config,
            },
            "worst_variant_performance": {
                "name": worst_variant.name,
                "success_rate": worst_variant.overall_success_rate,
            },
            "performance_spread": best_variant.overall_success_rate
            - worst_variant.overall_success_rate,
        }

    # Failure classification
    template_failures = {}
    for template in ["numeric", "symbolic", "blocks", "combo"]:
        template_success_rates = []
        for result in successful_variants:
            if template in result.success_rate_by_template:
                template_success_rates.append(result.success_rate_by_template[template])

        if template_success_rates:
            avg_success = sum(template_success_rates) / len(template_success_rates)
            template_failures[template] = {
                "avg_success_across_variants": avg_success,
                "consistently_failing": avg_success < 0.3,
                "parameter_sensitive": max(template_success_rates)
                - min(template_success_rates)
                > 0.2,
            }

    analysis["failure_classification"] = {
        "universal_failure": all(
            tf.get("consistently_failing", False) for tf in template_failures.values()
        ),
        "template_specific_failures": template_failures,
        "parameter_invariant_failures": len(
            [
                tf
                for tf in template_failures.values()
                if not tf.get("parameter_sensitive", True)
            ]
        )
        > 2,
    }

    # Diagnostic insights from VOI and scheduler data
    voi_insights = {}
    scheduler_insights = {}

    for result in successful_variants:
        diag = result.diagnostic_data

        # VOI ablation analysis
        voi_ablation = diag.get("voi_ablation", {})
        if voi_ablation:
            probe_enabled = voi_ablation.get("probe_enabled_success", 0)
            probe_disabled = voi_ablation.get("probe_disabled_success", 0)
            voi_drop = probe_enabled - probe_disabled

            voi_insights[result.name] = {
                "voi_provides_benefit": voi_drop > 0.05,  # 5% threshold
                "voi_drop": voi_drop,
                "probe_enabled_success": probe_enabled,
                "probe_disabled_success": probe_disabled,
            }

    analysis["diagnostic_insights"] = {
        "voi_effectiveness": voi_insights,
        "consistent_voi_failure": len(
            [v for v in voi_insights.values() if not v["voi_provides_benefit"]]
        )
        > len(voi_insights) * 0.8,
        "scheduler_correlation_issues": any(
            result.probe_efficiency < 0.02 for result in successful_variants
        ),
    }

    # Recommendations based on failure patterns
    recommendations = []

    if analysis["failure_classification"]["universal_failure"]:
        recommendations.append(
            "CRITICAL: Universal template failure indicates fundamental architectural issue"
        )
        recommendations.append(
            "Investigate: VOI head training convergence and label quality"
        )
        recommendations.append("Investigate: Scheduler-to-action mapping effectiveness")

    if analysis["diagnostic_insights"]["consistent_voi_failure"]:
        recommendations.append(
            "VOI system providing minimal benefit - investigate label generation process"
        )

    if analysis["failure_classification"]["parameter_invariant_failures"]:
        recommendations.append(
            "Parameter-invariant failures suggest architectural rather than tuning issues"
        )

    analysis["recommendations"] = recommendations

    return analysis


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Run L12 parameter sweep for LRM V5")
    parser.add_argument("--config", required=True, help="Path to sweep configuration")
    parser.add_argument("--base-path", default=".", help="Base project path")

    args = parser.parse_args()

    # Load configuration
    config = load_sweep_config(args.config)
    base_path = Path(args.base_path).resolve()

    logger.info(
        f"Starting L12 parameter sweep with {len(config['sweep_variants'])} variants"
    )

    # Execute all variants
    variant_results = []

    for i, variant in enumerate(config["sweep_variants"]):
        variant_name = variant["name"]
        logger.info(
            f"Executing variant {i + 1}/{len(config['sweep_variants'])}: {variant_name}"
        )

        # Create variant-specific config
        variant_config = create_variant_config(config, variant)

        # Run variant
        result = run_single_variant(variant_config, variant_name, str(base_path))
        variant_results.append(result)

        # Early termination if all variants failing catastrophically
        if len(variant_results) >= 4:  # Check after first 4 variants
            successful_results = [r for r in variant_results if not r.failed]
            if successful_results:
                max_success = max(r.overall_success_rate for r in successful_results)
                if max_success < 0.20:  # Less than 20% success
                    logger.warning(
                        "Early termination: All variants showing catastrophic failure"
                    )
                    break

    # Analyze results
    cross_variant_analysis = analyze_cross_variant_patterns(variant_results)

    # Check systematic failure condition
    successful_variants = [r for r in variant_results if not r.failed]
    failure_threshold = config.get("failure_threshold", 0.60)
    systematic_failure = True

    if successful_variants:
        max_success = max(r.overall_success_rate for r in successful_variants)
        systematic_failure = max_success < failure_threshold

    # Create sweep results
    sweep_results = SweepResults(
        total_variants=len(config["sweep_variants"]),
        variants_executed=len(variant_results),
        variants_failed=len([r for r in variant_results if r.failed]),
        failure_threshold=failure_threshold,
        systematic_failure_detected=systematic_failure,
        variant_results=variant_results,
        cross_variant_analysis=cross_variant_analysis,
        diagnostic_summary={},
    )

    # Generate systematic failure analysis
    failure_analysis = generate_systematic_failure_analysis(sweep_results)

    # Save results
    os.makedirs(f"{base_path}/artifacts/reports", exist_ok=True)
    os.makedirs(f"{base_path}/artifacts/diag", exist_ok=True)

    # Save sweep results
    with open(f"{base_path}/{config['outputs']['sweep_report']}", "w") as f:
        # Convert results to JSON-serializable format
        results_dict = {
            "total_variants": sweep_results.total_variants,
            "variants_executed": sweep_results.variants_executed,
            "variants_failed": sweep_results.variants_failed,
            "failure_threshold": sweep_results.failure_threshold,
            "systematic_failure_detected": sweep_results.systematic_failure_detected,
            "variant_results": [
                asdict(result) for result in sweep_results.variant_results
            ],
            "cross_variant_analysis": sweep_results.cross_variant_analysis,
            "diagnostic_summary": sweep_results.diagnostic_summary,
        }
        json.dump(results_dict, f, indent=2)

    # Save failure analysis
    with open(f"{base_path}/{config['outputs']['failure_analysis']}", "w") as f:
        json.dump(failure_analysis, f, indent=2)

    # Log summary
    logger.info("=" * 60)
    logger.info("L12 PARAMETER SWEEP COMPLETE")
    logger.info("=" * 60)
    logger.info(
        f"Variants executed: {sweep_results.variants_executed}/{sweep_results.total_variants}"
    )
    logger.info(
        f"Systematic failure detected: {sweep_results.systematic_failure_detected}"
    )

    if successful_variants:
        best_result = max(successful_variants, key=lambda r: r.overall_success_rate)
        logger.info(
            f"Best variant: {best_result.name} ({best_result.overall_success_rate:.3f} success)"
        )

        avg_success = sum(r.overall_success_rate for r in successful_variants) / len(
            successful_variants
        )
        logger.info(f"Average success rate: {avg_success:.3f}")

    logger.info(f"Results saved to: {config['outputs']['sweep_report']}")
    logger.info(f"Failure analysis saved to: {config['outputs']['failure_analysis']}")

    if sweep_results.systematic_failure_detected:
        logger.critical(
            "SYSTEMATIC FAILURE CONFIRMED - Architectural investigation required"
        )
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
