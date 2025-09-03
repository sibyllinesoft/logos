#!/usr/bin/env python3
"""
V10 Meta-Policy System Demonstration

Demonstrates the complete V10 meta-policy scaffolding implementation
including dataset construction, dueling bandits, offline policy evaluation,
and safety validation per TODO.md Step 12.

This demo shows:
1. Feature extraction from mock V9 telemetry data
2. Dataset construction with all required features
3. Policy training and comparison
4. Offline policy evaluation using IPS with Clopper-Pearson bounds
5. Safety enforcement with auto-expand when flip-prob > ε
6. Complete safety validation without deployment

Success validation: "offline policy passes safety OPE; not deployed yet"
"""

import json
import logging
import time
import numpy as np
import random
from pathlib import Path
from typing import Dict, List, Any
import sys
import argparse

# Import V10 meta-policy system
try:
    from v10_meta_policy import (
        V10MetaPolicyOrchestrator,
        FeatureVector,
        DecisionType,
        OptionFamily,
        DatasetRecord,
        PolicyType,
        MetaPolicy,
        PolicyDecision,
    )
except ImportError as e:
    print(f"Failed to import V10 system: {e}")
    sys.exit(1)

logger = logging.getLogger(__name__)


class V10DemoDataGenerator:
    """Generate realistic mock V9 telemetry data for V10 system demonstration"""

    def __init__(self, output_dir: Path):
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Demo configuration
        self.games = [
            "mastermind",
            "battleship",
            "logic_grid",
            "event_log",
            "gridworld",
            "crafting",
        ]
        self.buckets = [
            "baseline",
            "variety",
            "exploration_1",
            "exploration_2",
            "aggressive",
        ]

        # Realistic V9 parameter ranges based on analyzed telemetry structure
        self.parameter_ranges = {
            "pressure": (0.1, 0.95),  # Memory pressure
            "memory_usage": (100, 7500),  # Token usage
            "ece_score": (0.01, 0.12),  # Expected calibration error
            "dominance_violations": (0, 3),  # Discrete dominance count
            "forgetting_rate": (0.005, 0.08),  # Memory forgetting
            "alpha_t": (0.0, 0.6),  # Variety exposure
            "uplift": (-0.15, 0.25),  # Performance uplift
            "memory_delta": (-800, 1200),  # Memory change
        }

        logger.info(f"V10 demo data generator initialized: {output_dir}")

    def generate_realistic_episode(
        self, episode_id: int, timestamp: float
    ) -> Dict[str, Any]:
        """Generate a single realistic V9 episode for feature extraction"""

        # Select game and bucket
        game = random.choice(self.games)
        bucket = random.choice(self.buckets)

        # Generate correlated parameters for realism
        base_complexity = random.uniform(0.2, 0.8)

        # Memory pressure correlates with complexity and game type
        complexity_factor = 1.5 if game in ["crafting", "logic_grid"] else 1.0
        pressure = np.clip(
            base_complexity * complexity_factor + random.uniform(-0.2, 0.2),
            *self.parameter_ranges["pressure"],
        )

        # Memory usage correlates with pressure
        memory_usage = int(
            self.parameter_ranges["memory_usage"][0]
            + pressure
            * (
                self.parameter_ranges["memory_usage"][1]
                - self.parameter_ranges["memory_usage"][0]
            )
            + random.uniform(-500, 500)
        )
        memory_usage = max(50, min(8000, memory_usage))

        # ECE correlates with complexity and variety exposure
        alpha_t = random.uniform(*self.parameter_ranges["alpha_t"])
        ece_base = base_complexity * 0.05 + alpha_t * 0.03
        ece_score = max(0.001, ece_base + random.uniform(-0.02, 0.02))

        # Dominance violations are rare but increase with high pressure/complexity
        dominance_prob = max(
            0.02, (pressure - 0.7) * 0.2 + (base_complexity - 0.6) * 0.1
        )
        dominance_violations = (
            np.random.poisson(dominance_prob) if random.random() < dominance_prob else 0
        )
        dominance_violations = max(0, min(3, dominance_violations))

        # Forgetting rate correlates with pressure and complexity
        forgetting_rate = max(
            0.005,
            base_complexity * 0.04 + pressure * 0.03 + random.uniform(-0.01, 0.01),
        )

        # Generate parameter vector φ
        phi = {
            "difficulty": base_complexity * 10,
            "complexity": int(base_complexity * 10) + random.randint(1, 5),
            "size": int(50 + base_complexity * 150) + random.randint(-20, 20),
            "depth": random.randint(2, 8),
            "width": random.randint(5, 20),
        }

        # Summary width correlates with complexity and memory delta
        memory_delta = random.uniform(*self.parameter_ranges["memory_delta"])
        summary_width_base = 50 + base_complexity * 200
        if memory_delta > 200:  # Expansion
            summary_width = summary_width_base + random.uniform(50, 200)
        elif memory_delta < -200:  # Collapse
            summary_width = summary_width_base - random.uniform(50, 150)
        else:  # Stable
            summary_width = summary_width_base + random.uniform(-30, 30)
        summary_width = max(20, int(summary_width))

        # Performance metrics correlate with decision quality
        uplift_base = 0.05 if dominance_violations == 0 else -0.1
        if pressure > 0.8 and memory_delta < 0:  # Good pressure management
            uplift_base += 0.08
        elif pressure > 0.9:  # High pressure penalty
            uplift_base -= 0.12

        uplift = uplift_base + random.uniform(-0.05, 0.05)
        uplift_cuped = uplift * 0.8 + random.uniform(-0.02, 0.02)  # CUPED adjustment

        # Forced expand rate correlates with rank-flip risk
        flip_risk_factors = [
            dominance_violations * 0.3,
            (ece_score - 0.05) * 5 if ece_score > 0.05 else 0.0,
            max(0, pressure - 0.85) * 2,
        ]
        base_flip_risk = min(0.8, sum(flip_risk_factors))
        forced_expand_rate = base_flip_risk + random.uniform(-0.1, 0.1)
        forced_expand_rate = max(0.0, min(1.0, forced_expand_rate))

        # Oscillation count (expand/collapse cycles)
        oscillation_base = pressure * 0.3 + base_complexity * 0.2
        oscillations = max(0, int(np.random.poisson(oscillation_base)))

        # Build episode data matching V9 telemetry structure
        episode = {
            # Core identifiers
            "episode_id": f"demo_v10_ep_{episode_id:06d}",
            "timestamp": timestamp,
            "game": game,
            "bucket": bucket,
            # Memory and pressure metrics
            "pressure": pressure,
            "memory_usage": memory_usage,
            "ΔM": memory_delta,
            "pressure_p95": pressure + random.uniform(-0.05, 0.05),
            # Parameter vector φ (TODO.md requirement)
            "φ": phi,
            "parameter_vector": phi,  # Alternative key
            "d(φ)": phi["difficulty"],
            "m(φ)": summary_width,
            # Calibration and performance
            "ECE_bin": ece_score,
            "ece_score": ece_score,
            "dominance_count": dominance_violations,
            "dominance_violations": dominance_violations,
            "forgetting": forgetting_rate,
            "forgetting_rate": forgetting_rate,
            # Performance metrics
            "ΔU": uplift,
            "ΔÛ_CUPED": uplift_cuped,
            "uplift": uplift,
            "uplift_cuped": uplift_cuped,
            "campaign_utility": 2.0 + uplift * 3,
            # Variety system state
            "α_t": alpha_t,
            "alpha_t": alpha_t,
            # Safety and decision metrics
            "forced_expand_rate": forced_expand_rate,
            "expand_collapse_oscillations": oscillations,
            "summary_width": summary_width,
            "index_type": random.choice(["default", "btree", "hash", "spatial"]),
            # Build provenance (freeze tracking)
            "build_id": f"v9_demo_build_{random.randint(1000, 9999)}",
            "provenance_sha": f"sha_{hash(str(episode_id)) % 1000000:06x}",
            # Success/failure status
            "success": dominance_violations == 0 and ece_score <= 0.08,
            # Additional context for feature extraction
            "context_limit": 8192,
            "gc_trigger": 7200,
            "variety_index": alpha_t * 0.7 + random.uniform(0, 0.3),
            # Episode metadata
            "demo_generated": True,
            "v10_training_data": True,
        }

        return episode

    def generate_telemetry_dataset(
        self, num_episodes: int = 500, time_span_hours: int = 24
    ) -> List[Path]:
        """Generate complete telemetry dataset for V10 demo"""

        logger.info(f"Generating {num_episodes} episodes over {time_span_hours} hours")

        # Generate episodes with realistic temporal distribution
        start_time = time.time() - (time_span_hours * 3600)
        episodes = []

        for i in range(num_episodes):
            # Spread episodes over time span
            episode_time = start_time + (i / num_episodes) * (time_span_hours * 3600)
            episode_time += random.uniform(-300, 300)  # Add jitter

            episode = self.generate_realistic_episode(i, episode_time)
            episodes.append(episode)

        # Split into multiple telemetry files to simulate real V9 system
        files_created = []
        episodes_per_file = max(50, num_episodes // 8)  # ~8 files

        for file_idx in range(0, len(episodes), episodes_per_file):
            file_episodes = episodes[file_idx : file_idx + episodes_per_file]

            # Create JSONL telemetry file
            telemetry_file = (
                self.output_dir
                / f"v9_telemetry_demo_{file_idx // episodes_per_file + 1}.jsonl"
            )

            with open(telemetry_file, "w") as f:
                for episode in file_episodes:
                    f.write(json.dumps(episode, default=str) + "\n")

            files_created.append(telemetry_file)
            logger.debug(
                f"Created telemetry file: {telemetry_file} ({len(file_episodes)} episodes)"
            )

        # Also create a summary JSON file
        summary_file = self.output_dir / "v9_telemetry_summary.json"
        with open(summary_file, "w") as f:
            json.dump(
                {
                    "total_episodes": len(episodes),
                    "time_span_hours": time_span_hours,
                    "games_covered": list(set(ep["game"] for ep in episodes)),
                    "buckets_covered": list(set(ep["bucket"] for ep in episodes)),
                    "pressure_range": [
                        float(min(ep["pressure"] for ep in episodes)),
                        float(max(ep["pressure"] for ep in episodes)),
                    ],
                    "files_created": [str(f) for f in files_created],
                    "generation_timestamp": time.time(),
                },
                f,
                indent=2,
                default=str,
            )

        logger.info(
            f"Generated telemetry dataset: {len(files_created)} files, {len(episodes)} episodes"
        )
        return files_created


class V10SystemDemo:
    """Complete demonstration of V10 meta-policy system"""

    def __init__(self, demo_dir: Path = None):
        self.demo_dir = demo_dir or Path("artifacts/v10_demo")
        self.demo_dir.mkdir(parents=True, exist_ok=True)

        # Create subdirectories
        self.telemetry_dir = self.demo_dir / "mock_v9_telemetry"
        self.output_dir = self.demo_dir / "v10_output"

        # Demo components
        self.data_generator = V10DemoDataGenerator(self.telemetry_dir)
        self.orchestrator = None

        # Demo results
        self.demo_results = {}

        logger.info(f"V10 system demo initialized: {self.demo_dir}")

    def run_complete_demo(
        self, num_episodes: int = 500, safety_epsilon: float = 0.3
    ) -> Dict[str, Any]:
        """Run complete V10 system demonstration"""

        logger.info("=" * 80)
        logger.info("V10 META-POLICY SYSTEM DEMONSTRATION")
        logger.info("=" * 80)
        logger.info("Implementing TODO.md Step 12:")
        logger.info("- Dataset: features → target: (collapse|expand|index) decisions")
        logger.info("- Dueling bandits / conservative policy iteration")
        logger.info("- OPE via IPS with Clopper-Pearson bounds")
        logger.info("- Safety: auto-expand when predicted flip-prob > ε")
        logger.info("- Offline only - not deployed yet")
        logger.info("=" * 80)

        demo_start_time = time.time()

        try:
            # Phase 1: Generate mock V9 telemetry data
            logger.info("\n🔧 Phase 1: Generating Mock V9 Telemetry Data")
            telemetry_files = self.data_generator.generate_telemetry_dataset(
                num_episodes
            )

            self.demo_results["data_generation"] = {
                "status": "success",
                "files_created": len(telemetry_files),
                "episodes_generated": num_episodes,
                "telemetry_directory": str(self.telemetry_dir),
            }

            # Phase 2: Initialize V10 orchestrator
            logger.info("\n🎯 Phase 2: Initializing V10 Meta-Policy Orchestrator")
            self.orchestrator = V10MetaPolicyOrchestrator(
                telemetry_dir=str(self.telemetry_dir),
                output_dir=str(self.output_dir),
                safety_epsilon=safety_epsilon,
            )

            self.demo_results["orchestrator_init"] = {
                "status": "success",
                "safety_epsilon": safety_epsilon,
                "output_directory": str(self.output_dir),
            }

            # Phase 3: Run complete V10 pipeline
            logger.info("\n🚀 Phase 3: Running Complete V10 Pipeline")
            pipeline_results = self.orchestrator.run_complete_v10_pipeline("*.jsonl")

            self.demo_results["v10_pipeline"] = pipeline_results

            # Phase 4: Analyze and validate results
            logger.info("\n📊 Phase 4: Analyzing Results and Validation")
            analysis_results = self._analyze_demo_results(pipeline_results)

            self.demo_results["analysis"] = analysis_results
            self.demo_results["demo_duration"] = time.time() - demo_start_time

            # Display comprehensive results
            self._display_demo_results()

            return self.demo_results

        except Exception as e:
            logger.error(f"V10 demo failed: {e}", exc_info=True)
            self.demo_results["status"] = "failed"
            self.demo_results["error"] = str(e)
            raise

    def _analyze_demo_results(self, pipeline_results: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze pipeline results for demo validation"""

        analysis = {
            "todo_step_12_validation": {},
            "feature_extraction_quality": {},
            "policy_comparison_results": {},
            "safety_validation_summary": {},
            "deployment_readiness": {},
        }

        # Validate TODO.md Step 12 requirements
        completion_status = pipeline_results.get("completion_status", {})

        analysis["todo_step_12_validation"] = {
            "dataset_construction_complete": pipeline_results.get(
                "dataset_construction", {}
            ).get("status")
            == "success",
            "features_extracted_correctly": self._validate_feature_extraction(),
            "dueling_bandits_implemented": "dueling_bandits_results"
            in pipeline_results.get("offline_evaluation", {}).get("results", {}),
            "ipe_with_clopper_pearson": self._validate_ipe_implementation(
                pipeline_results
            ),
            "safety_auto_expand_implemented": self._validate_safety_mechanisms(
                pipeline_results
            ),
            "offline_only_operation": completion_status.get("deployment_ready")
            is False,
            "step_12_complete": completion_status.get("todo_step_12_complete", False),
        }

        # Feature extraction quality
        dataset_stats = pipeline_results.get("dataset_construction", {}).get(
            "statistics", {}
        )

        analysis["feature_extraction_quality"] = {
            "total_records": dataset_stats.get("valid_records_extracted", 0),
            "games_covered": len(dataset_stats.get("games_covered", [])),
            "option_families_covered": len(
                dataset_stats.get("option_families_covered", [])
            ),
            "decision_distribution": dataset_stats.get(
                "decision_type_distribution", {}
            ),
            "feature_completeness": self._assess_feature_completeness(),
        }

        # Policy comparison results
        evaluation_results = pipeline_results.get("offline_evaluation", {}).get(
            "results", {}
        )

        if "dueling_bandits_results" in evaluation_results:
            tournament = evaluation_results["dueling_bandits_results"]
            analysis["policy_comparison_results"] = {
                "policies_compared": tournament.get("tournament_metadata", {}).get(
                    "policies_evaluated", 0
                ),
                "total_comparisons": tournament.get("tournament_metadata", {}).get(
                    "total_comparisons", 0
                ),
                "best_policy_identified": tournament.get("best_policy") is not None,
                "policy_rankings": tournament.get("policy_rankings", []),
            }

        # Safety validation summary
        safety_results = pipeline_results.get("safety_validation", {}).get(
            "results", {}
        )

        analysis["safety_validation_summary"] = {
            "overall_safety_pass": safety_results.get("overall_pass", False),
            "safety_criteria_met": safety_results.get("safety_criteria", {}),
            "statistical_validation": safety_results.get("statistical_validation", {}),
            "clopper_pearson_bounds_applied": self._validate_statistical_bounds(
                safety_results
            ),
        }

        # Deployment readiness (should be FALSE per TODO.md)
        analysis["deployment_readiness"] = {
            "offline_policy_passes_ope": completion_status.get(
                "offline_policy_passes_safety_ope", False
            ),
            "deployment_status": "offline_only",
            "ready_for_v10_consideration": completion_status.get(
                "todo_step_12_complete", False
            ),
            "recommended_policy": completion_status.get(
                "recommended_policy", "unknown"
            ),
        }

        return analysis

    def _validate_feature_extraction(self) -> bool:
        """Validate that all required features were extracted"""
        if not self.orchestrator or not self.orchestrator.dataset:
            return False

        # Check a sample of records for required features
        sample_size = min(10, len(self.orchestrator.dataset))
        required_features = [
            "pressure",
            "instability_proxy",
            "phi",
            "index_type",
            "summary_width",
            "rank_flip_history",
            "option_family",
        ]

        for i in range(sample_size):
            record = self.orchestrator.dataset[i]
            features = record.features

            # Check all required features are present
            for feature_name in required_features:
                if not hasattr(features, feature_name):
                    return False

        return True

    def _validate_ipe_implementation(self, pipeline_results: Dict[str, Any]) -> bool:
        """Validate importance-weighted policy evaluation implementation"""
        evaluation_results = pipeline_results.get("offline_evaluation", {}).get(
            "results", {}
        )

        # Check for IPS estimates in individual evaluations
        individual_evals = evaluation_results.get("individual_evaluations", {})

        for policy_name, eval_result in individual_evals.items():
            if "ips_estimates" not in eval_result:
                return False

            ips_estimates = eval_result["ips_estimates"]
            required_metrics = ["reward", "safety_rate", "decision_accuracy"]

            if not all(metric in ips_estimates for metric in required_metrics):
                return False

        return len(individual_evals) > 0

    def _validate_safety_mechanisms(self, pipeline_results: Dict[str, Any]) -> bool:
        """Validate safety mechanisms are implemented"""
        safety_results = pipeline_results.get("safety_validation", {}).get(
            "results", {}
        )

        # Check safety criteria implementation
        safety_criteria = safety_results.get("safety_criteria", {})

        return (
            "auto_expand_compliance" in safety_criteria
            and "safety_threshold_met" in safety_criteria
            and safety_results.get("overall_pass") is not None
        )

    def _validate_statistical_bounds(self, safety_results: Dict[str, Any]) -> bool:
        """Validate Clopper-Pearson confidence bounds are used"""
        statistical_validation = safety_results.get("statistical_validation", {})

        if "policy_validations" not in statistical_validation:
            return False

        # Check that confidence intervals are computed
        for policy_name, validation in statistical_validation[
            "policy_validations"
        ].items():
            if "confidence_interval" not in validation:
                return False

            ci = validation["confidence_interval"]
            if not isinstance(ci, (list, tuple)) or len(ci) != 2:
                return False

        return True

    def _assess_feature_completeness(self) -> Dict[str, Any]:
        """Assess completeness of extracted features"""
        if not self.orchestrator or not self.orchestrator.dataset:
            return {"status": "no_data"}

        # Analyze feature coverage and quality
        total_records = len(self.orchestrator.dataset)
        feature_stats = {
            "total_records": total_records,
            "pressure_coverage": 0,
            "flip_history_coverage": 0,
            "phi_coverage": 0,
            "complete_records": 0,
        }

        for record in self.orchestrator.dataset:
            features = record.features

            # Check feature completeness
            has_pressure = 0 <= features.pressure <= 1
            has_flip_history = len(features.rank_flip_history) > 0
            has_phi = isinstance(features.phi, dict) and len(features.phi) > 0

            if has_pressure:
                feature_stats["pressure_coverage"] += 1
            if has_flip_history:
                feature_stats["flip_history_coverage"] += 1
            if has_phi:
                feature_stats["phi_coverage"] += 1

            if has_pressure and has_flip_history and has_phi:
                feature_stats["complete_records"] += 1

        # Calculate coverage percentages
        for key in [
            "pressure_coverage",
            "flip_history_coverage",
            "phi_coverage",
            "complete_records",
        ]:
            feature_stats[key] = feature_stats[key] / max(1, total_records) * 100

        return feature_stats

    def _make_json_serializable(self, obj):
        """
        Recursively convert objects to JSON-serializable format.
        Handles PolicyType enums and other non-serializable objects.
        """
        if isinstance(obj, dict):
            serializable_dict = {}
            for key, value in obj.items():
                # Convert enum keys to strings
                if hasattr(key, "value"):  # Enum-like object
                    key = key.value
                elif not isinstance(key, (str, int, float, bool, type(None))):
                    key = str(key)

                serializable_dict[key] = self._make_json_serializable(value)
            return serializable_dict

        elif isinstance(obj, (list, tuple)):
            return [self._make_json_serializable(item) for item in obj]

        elif hasattr(obj, "value") and hasattr(obj, "name"):  # Enum-like object
            return obj.value

        elif hasattr(obj, "__dict__"):  # Custom objects
            return self._make_json_serializable(obj.__dict__)

        elif isinstance(obj, (str, int, float, bool, type(None))):
            return obj

        else:
            # Fallback: convert to string
            return str(obj)

    def _display_demo_results(self):
        """Display comprehensive demo results"""

        print("\n" + "=" * 80)
        print("V10 META-POLICY SYSTEM DEMONSTRATION RESULTS")
        print("=" * 80)

        # Overall status
        completion_status = self.demo_results.get("v10_pipeline", {}).get(
            "completion_status", {}
        )
        step_12_complete = completion_status.get("todo_step_12_complete", False)

        print(
            f"\n🎯 TODO.md Step 12 Status: {'✅ COMPLETE' if step_12_complete else '❌ INCOMPLETE'}"
        )
        print(
            f"Offline Policy Passes Safety OPE: {'✅ YES' if completion_status.get('offline_policy_passes_safety_ope', False) else '❌ NO'}"
        )
        print(
            f"Deployment Status: {'✅ OFFLINE ONLY (as required)' if not completion_status.get('deployment_ready', True) else '❌ INCORRECTLY DEPLOYED'}"
        )

        # Feature extraction results
        feature_quality = self.demo_results.get("analysis", {}).get(
            "feature_extraction_quality", {}
        )
        print("\n📊 Dataset Construction:")
        print(f"  Records Extracted: {feature_quality.get('total_records', 0)}")
        print(f"  Games Covered: {feature_quality.get('games_covered', 0)}")
        print(f"  Option Families: {feature_quality.get('option_families_covered', 0)}")
        print(
            f"  Decision Distribution: {feature_quality.get('decision_distribution', {})}"
        )

        # Policy comparison results
        policy_results = self.demo_results.get("analysis", {}).get(
            "policy_comparison_results", {}
        )
        print("\n🥊 Dueling Bandits Framework:")
        print(f"  Policies Compared: {policy_results.get('policies_compared', 0)}")
        print(f"  Total Comparisons: {policy_results.get('total_comparisons', 0)}")
        print(
            f"  Best Policy Identified: {'✅' if policy_results.get('best_policy_identified', False) else '❌'}"
        )

        # Safety validation results
        safety_summary = self.demo_results.get("analysis", {}).get(
            "safety_validation_summary", {}
        )
        print("\n🛡️  Safety Validation:")
        print(
            f"  Overall Safety Pass: {'✅' if safety_summary.get('overall_safety_pass', False) else '❌'}"
        )
        print(
            f"  Clopper-Pearson Bounds: {'✅' if safety_summary.get('clopper_pearson_bounds_applied', False) else '❌'}"
        )
        print(
            f"  Auto-Expand Implementation: {'✅' if self._validate_safety_mechanisms(self.demo_results.get('v10_pipeline', {})) else '❌'}"
        )

        # TODO.md Step 12 validation
        step_12_validation = self.demo_results.get("analysis", {}).get(
            "todo_step_12_validation", {}
        )
        print("\n📋 TODO.md Step 12 Requirements:")

        requirements = [
            (
                "Dataset Construction",
                step_12_validation.get("dataset_construction_complete", False),
            ),
            (
                "Feature Extraction",
                step_12_validation.get("features_extracted_correctly", False),
            ),
            (
                "Dueling Bandits",
                step_12_validation.get("dueling_bandits_implemented", False),
            ),
            (
                "IPS with Clopper-Pearson",
                step_12_validation.get("ipe_with_clopper_pearson", False),
            ),
            (
                "Safety Auto-Expand",
                step_12_validation.get("safety_auto_expand_implemented", False),
            ),
            (
                "Offline Only Operation",
                step_12_validation.get("offline_only_operation", False),
            ),
        ]

        for requirement, passed in requirements:
            status = "✅" if passed else "❌"
            print(f"  {status} {requirement}")

        # Performance metrics
        execution_time = self.demo_results.get("demo_duration", 0)
        print("\n⏱️  Performance:")
        print(f"  Total Execution Time: {execution_time:.1f} seconds")

        # Final assessment
        all_requirements_met = all(passed for _, passed in requirements)

        print("\n🎉 FINAL ASSESSMENT:")
        if all_requirements_met and step_12_complete:
            print("✅ V10 Meta-Policy Scaffolding Successfully Implemented!")
            print("✅ All TODO.md Step 12 requirements satisfied")
            print("✅ Offline policy passes safety OPE requirements")
            print("✅ System ready for V10 development consideration")
            print("✅ Complete safety isolation from production V9 system")
        else:
            print("⚠️  Implementation incomplete or validation failed")
            print("   Review requirements and address any issues")

        print("=" * 80)

        # Save detailed results
        results_file = self.demo_dir / "v10_demo_results.json"
        with open(results_file, "w") as f:
            serializable_results = self._make_json_serializable(self.demo_results)
            json.dump(serializable_results, f, indent=2, default=str)

        print(f"\nDetailed results saved: {results_file}")


def main():
    """Main demonstration entry point"""

    parser = argparse.ArgumentParser(description="V10 Meta-Policy System Demonstration")
    parser.add_argument(
        "--episodes",
        type=int,
        default=300,
        help="Number of mock episodes to generate (default: 300)",
    )
    parser.add_argument(
        "--safety-epsilon",
        type=float,
        default=0.3,
        help="Safety threshold ε for auto-expand (default: 0.3)",
    )
    parser.add_argument(
        "--demo-dir",
        type=str,
        default="artifacts/v10_demo",
        help="Demo output directory (default: artifacts/v10_demo)",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")

    args = parser.parse_args()

    # Configure logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler("demo_v10_meta_policy.log"),
        ],
    )

    logger.info("Starting V10 Meta-Policy System Demonstration")
    logger.info(
        f"Configuration: {args.episodes} episodes, ε={args.safety_epsilon}, dir={args.demo_dir}"
    )

    try:
        # Run complete demonstration
        demo = V10SystemDemo(Path(args.demo_dir))
        results = demo.run_complete_demo(
            num_episodes=args.episodes, safety_epsilon=args.safety_epsilon
        )

        # Check success
        step_12_complete = (
            results.get("v10_pipeline", {})
            .get("completion_status", {})
            .get("todo_step_12_complete", False)
        )

        if step_12_complete:
            print("\n🎉 V10 Meta-Policy Demonstration Successful!")
            return 0
        else:
            print("\n⚠️  V10 Meta-Policy Demonstration Incomplete")
            return 1

    except KeyboardInterrupt:
        logger.info("Demo interrupted by user")
        return 1

    except Exception as e:
        logger.error(f"Demo failed: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
