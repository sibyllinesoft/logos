#!/usr/bin/env python3
"""
Mock V8 Evaluation - Hierarchical Memory + Options Framework Testing

Simulates V8 evaluation with:
- Campaign-based evaluation (10-30 floors per campaign)
- Hierarchical memory system with content-addressable retrieval
- Options framework with initiation/termination conditions
- Memory ROI calculation (ΔRisk/ms)
- Options ROI tracking and library utilization
- V8-specific gates and performance metrics

This provides realistic V8 evaluation data for L24 matrix testing.
"""

import argparse
import json
import yaml
import numpy as np
from pathlib import Path
from typing import Dict, List, Any, Tuple, Optional
from dataclasses import dataclass, asdict
import time


@dataclass
class V8Step:
    """Single step in V8 evaluation with memory and options tracking."""

    step_id: str
    floor_id: str
    campaign_id: str
    action_type: str  # epistemic, world_action, option_call, memory_query
    option_id: Optional[str]
    option_horizon: Optional[int]
    memory_query: bool
    memory_hit: bool
    memory_roi: float  # ΔRisk/ms
    voi: float
    delta_risk_per_ms: float
    latency_ms: float
    entropy_before: float
    entropy_after: float
    timestamp: float
    # V7 compatibility attributes
    is_chain: bool = False
    voi_1step: Optional[float] = None
    voi_2step: Optional[float] = None
    chosen_voi: Optional[float] = None
    post_unlock_epistemic: bool = False


class MockV8Evaluator:
    """Mock evaluator for V8 hierarchical memory + options framework."""

    def __init__(
        self,
        config: Dict[str, Any],
        campaigns_data: str = None,
        options_data: str = None,
    ):
        self.config = config
        self.variant_id = config.get("variant", "V8-mock")
        self.seed = config.get("seed", 2025)
        self.campaigns_data = campaigns_data
        self.options_data = options_data

        # V8-specific configuration - read from actual config structure
        v8_config = config.get("v8_config", {})
        memory_system_config = v8_config.get("memory_system", {})
        options_system_config = v8_config.get("options_system", {})

        # Memory system configuration
        self.memory_enabled = memory_system_config.get("enabled", False)
        self.memory_size = memory_system_config.get("size", 0)
        self.memory_retrieval = memory_system_config.get("retrieval_policy", "none")
        self.memory_write = memory_system_config.get("write_policy", "none")

        # Options system configuration
        self.options_enabled = options_system_config.get("enabled", False)
        self.options_library = options_system_config.get("library", "none")
        self.option_horizon = options_system_config.get("horizon_limit", 0)

        # Validate V8 feature activation
        print(f"🔍 V8 Configuration for {self.variant_id}:")
        print(
            f"   Memory System: {'✓' if self.memory_enabled else '✗'} (size={self.memory_size}, retrieval={self.memory_retrieval})"
        )
        print(
            f"   Options System: {'✓' if self.options_enabled else '✗'} (library={self.options_library}, horizon={self.option_horizon})"
        )

        # Ensure at least one V8 feature is enabled for V8 variants
        if not self.memory_enabled and not self.options_enabled:
            print(
                f"⚠️  Warning: No V8 features enabled for {self.variant_id} - this may be a baseline variant"
            )

        # Load options library if available
        self.options = (
            self._load_options() if self.options_data and self.options_enabled else []
        )

        # V8-specific tracking
        self.memory_data = []
        self.options_usage_data = []
        self.campaign_data = []

        # Set random seed for reproducible results
        np.random.seed(self.seed)

        # Extract V7-specific configuration
        self.v7_config = config.get("v7_config", {})
        self.policy_config = config.get("policy", {})
        self.epistemics_config = self.policy_config.get("epistemics", {})

        # V7 features
        self.depth = self.policy_config.get("lookahead", {}).get("depth", 1)
        self.chain_enabled = (
            self.epistemics_config.get("chain_policy", "none") == "macro"
        )
        self.state_dependent_timeouts = (
            self.epistemics_config.get("timeout_law", "fixed_floor")
            == "state_dependent"
        )
        self.k_proposals = self.epistemics_config.get("proposal", {}).get(
            "k_per_state", 2
        )

        # Cost coefficients
        cost_config = config.get("cost_utility", {})
        self.c_time = cost_config.get("time_weight", 1.0)
        self.c_energy = cost_config.get("energy_weight", 1.0)
        self.c_dollar = cost_config.get("dollar_weight", 1.0)

        # Statistics tracking
        self.step_data = []
        self.floor_data = []
        self.chain_data = []
        self.voi_comparison_data = []

        # Performance modifiers based on V7 features
        self.base_success_rate = 0.75
        self.base_latency = 250  # ms

        # Apply V7 feature effects
        if self.depth == 2:
            self.base_success_rate += 0.03  # 2-step VOI improves success
            self.base_latency += 35  # But increases latency

        if self.chain_enabled:
            self.base_success_rate += 0.02  # Chains help success
            self.base_latency += 15  # Small latency cost

        if self.state_dependent_timeouts:
            self.base_success_rate += 0.01  # Better timeout management
            self.base_latency += 5  # Minimal cost

    def _load_options(self) -> List[Dict[str, Any]]:
        """Load options library from JSONL file."""
        options = []
        if not self.options_data or not Path(self.options_data).exists():
            return options

        try:
            with open(self.options_data, "r") as f:
                for line in f:
                    if line.strip():
                        option = json.loads(line.strip())
                        options.append(option)
        except Exception as e:
            print(f"Warning: Could not load options from {self.options_data}: {e}")

        return options

    def run_campaign_evaluation(self, num_campaigns: int) -> Dict[str, Any]:
        """Run V8 campaign-based evaluation."""
        print(f"🎯 Running V8 evaluation with {num_campaigns} campaigns")

        campaign_results = []
        total_steps = 0

        for campaign_id in range(1, num_campaigns + 1):
            campaign_result = self._evaluate_campaign(f"camp_{campaign_id:03d}")
            campaign_results.append(campaign_result)
            total_steps += campaign_result["total_steps"]

        # Aggregate campaign results
        metrics = self._aggregate_campaign_results(campaign_results)
        metrics["total_campaigns"] = num_campaigns
        metrics["total_steps"] = total_steps

        return metrics

    def _evaluate_campaign(self, campaign_id: str) -> Dict[str, Any]:
        """Evaluate a single campaign with 10-30 floors."""
        # Simulate campaign parameters
        floors_in_campaign = np.random.randint(10, 31)  # 10-30 floors
        latent_type = np.random.choice(["numeric", "symbolic", "blocks", "combo"])

        floors_completed = 0
        steps_taken = 0
        memory_queries = 0
        memory_hits = 0
        option_calls = 0
        total_latency = 0.0

        campaign_entropy_reduction = 0.0
        campaign_success = 0

        for floor_idx in range(floors_in_campaign):
            floor_id = f"{campaign_id}_floor_{floor_idx:02d}"
            floor_result = self._evaluate_floor_v8(floor_id, campaign_id)

            if floor_result["success"]:
                floors_completed += 1
                campaign_success = 1

            steps_taken += floor_result["steps"]
            memory_queries += floor_result["memory_queries"]
            memory_hits += floor_result["memory_hits"]
            option_calls += floor_result["option_calls"]
            total_latency += floor_result["total_latency"]
            campaign_entropy_reduction += floor_result["entropy_reduction"]

        # Campaign-level metrics
        success_rate = floors_completed / floors_in_campaign
        avg_latency = total_latency / steps_taken if steps_taken > 0 else 0
        memory_hit_rate = memory_hits / memory_queries if memory_queries > 0 else 0

        # Memory ROI calculation (ΔRisk/ms)
        memory_roi = (
            self._calculate_memory_roi(memory_hit_rate, avg_latency)
            if self.memory_enabled
            else 0
        )

        # Options ROI calculation
        option_roi = (
            self._calculate_option_roi(option_calls, steps_taken, success_rate)
            if self.options_enabled
            else 0
        )

        campaign_result = {
            "campaign_id": campaign_id,
            "floors_total": floors_in_campaign,
            "floors_completed": floors_completed,
            "success_rate": success_rate,
            "total_steps": steps_taken,
            "memory_queries": memory_queries,
            "memory_hits": memory_hits,
            "memory_hit_rate": memory_hit_rate,
            "memory_roi": memory_roi,
            "option_calls": option_calls,
            "option_roi": option_roi,
            "avg_latency": avg_latency,
            "entropy_reduction": campaign_entropy_reduction,
            "latent_type": latent_type,
        }

        self.campaign_data.append(campaign_result)
        return campaign_result

    def _evaluate_floor_v8(self, floor_id: str, campaign_id: str) -> Dict[str, Any]:
        """Evaluate a single floor with V8 memory and options."""
        steps = np.random.randint(3, 8)  # 3-7 steps per floor
        total_latency = 0.0
        entropy_before = np.random.uniform(0.6, 1.0)
        entropy_after = entropy_before
        memory_queries = 0
        memory_hits = 0
        option_calls = 0

        # Create detailed V8 step data
        step_data = []

        for step_idx in range(steps):
            # Decide action type based on V8 configuration
            action_type = self._choose_action_type()

            # Simulate step execution
            step_latency = self._simulate_step_latency(action_type)
            total_latency += step_latency

            # Initialize step tracking
            memory_query = False
            memory_hit = False
            memory_roi = 0.0
            option_id = None
            option_horizon = None

            # Handle memory queries
            if action_type == "memory_query" and self.memory_enabled:
                memory_queries += 1
                memory_query = True
                memory_hit = self._simulate_memory_hit()
                if memory_hit:
                    memory_hits += 1
                    # Calculate memory ROI
                    memory_roi = (
                        self._calculate_memory_roi(1.0, step_latency)
                        if memory_hit
                        else 0.0
                    )

            # Handle option calls
            if action_type == "option_call" and self.options_enabled:
                option_calls += 1
                if len(self.options) > 0:
                    option = np.random.choice(self.options)
                    option_id = option.get("option_id", f"opt_{option_calls}")
                    option_horizon = option.get("horizon", self.option_horizon)
                else:
                    # Generate synthetic option when no options library is available
                    option_id = f"synth_opt_{option_calls}"
                    option_horizon = self.option_horizon
                step_latency *= 1 + np.random.uniform(0.1, 0.3)  # Options add latency

            # Calculate VOI
            voi = np.random.uniform(0.1, 0.8) * entropy_after
            voi_1step = voi
            voi_2step = voi * np.random.uniform(1.1, 1.3) if self.depth == 2 else None
            chosen_voi = voi_2step if voi_2step and voi_2step > voi_1step else voi_1step

            # Update entropy
            entropy_reduction = np.random.uniform(0.05, 0.15)
            entropy_after = max(0.1, entropy_after - entropy_reduction)

            # Create V8Step object
            v8_step = V8Step(
                step_id=f"{floor_id}_step_{step_idx}",
                floor_id=floor_id,
                campaign_id=campaign_id,
                action_type=action_type,
                option_id=option_id,
                option_horizon=option_horizon,
                memory_query=memory_query,
                memory_hit=memory_hit,
                memory_roi=memory_roi,
                voi=chosen_voi or voi,
                delta_risk_per_ms=entropy_reduction / max(step_latency, 1.0),
                latency_ms=step_latency,
                entropy_before=entropy_after + entropy_reduction,  # Reverse calculation
                entropy_after=entropy_after,
                timestamp=time.time(),
                # V7 compatibility
                is_chain=False,
                voi_1step=voi_1step,
                voi_2step=voi_2step,
                chosen_voi=chosen_voi,
                post_unlock_epistemic=np.random.random() < 0.03,
            )

            step_data.append(v8_step)

        # Store step data for aggregation
        self.step_data.extend([asdict(step) for step in step_data])

        # Floor success probability
        success_prob = self._calculate_floor_success_probability(
            entropy_before, entropy_after, memory_hits, option_calls
        )
        success = np.random.random() < success_prob

        floor_result = {
            "floor_id": floor_id,
            "steps": steps,
            "success": success,
            "memory_queries": memory_queries,
            "memory_hits": memory_hits,
            "option_calls": option_calls,
            "total_latency": total_latency,
            "entropy_reduction": entropy_before - entropy_after,
            "step_data": [asdict(step) for step in step_data],
        }

        return floor_result

    def _choose_action_type(self) -> str:
        """Choose action type based on V8 configuration."""
        if not self.memory_enabled and not self.options_enabled:
            return np.random.choice(["epistemic", "world_action"], p=[0.6, 0.4])

        choices = ["epistemic", "world_action"]
        probs = [0.5, 0.3]

        if self.memory_enabled:
            choices.append("memory_query")
            probs.append(0.1)

        if self.options_enabled:
            choices.append("option_call")
            probs.append(0.1)

        # Normalize probabilities
        probs = np.array(probs)
        probs = probs / probs.sum()

        return np.random.choice(choices, p=probs)

    def _simulate_memory_hit(self) -> bool:
        """Simulate memory system hit based on retrieval policy."""
        if self.memory_retrieval == "top1":
            return np.random.random() < 0.7  # 70% hit rate for top1
        elif self.memory_retrieval == "topk3":
            return np.random.random() < 0.8  # 80% hit rate for topk3
        else:
            return np.random.random() < 0.6  # Default 60% hit rate

    def _simulate_step_latency(self, action_type: str) -> float:
        """Simulate step latency based on action type."""
        base_latencies = {
            "epistemic": 180,
            "world_action": 120,
            "memory_query": 250,
            "option_call": 200,
        }

        base = base_latencies.get(action_type, 150)
        noise = np.random.normal(0, 30)  # Add some noise
        return max(50, base + noise)

    def _calculate_floor_success_probability(
        self,
        entropy_before: float,
        entropy_after: float,
        memory_hits: int,
        option_calls: int,
    ) -> float:
        """Calculate floor success probability based on V8 features."""
        base_prob = self.base_success_rate

        # Entropy reduction helps
        entropy_reduction = entropy_before - entropy_after
        base_prob += entropy_reduction * 0.3

        # Memory hits help
        if memory_hits > 0:
            base_prob += memory_hits * 0.05

        # Option calls help
        if option_calls > 0:
            base_prob += option_calls * 0.08

        return min(0.95, max(0.1, base_prob))

    def _calculate_memory_roi(self, hit_rate: float, avg_latency: float) -> float:
        """Calculate memory ROI as ΔRisk/ms."""
        if not self.memory_enabled or hit_rate == 0:
            return 0.0

        # Risk reduction from memory hits
        risk_reduction = hit_rate * 0.15  # Memory hits reduce risk by up to 15%

        # Latency cost (memory queries are expensive)
        memory_latency_cost = 50  # Additional 50ms for memory query

        # ROI = ΔRisk / Δlatency (in ms)
        roi = risk_reduction / memory_latency_cost if memory_latency_cost > 0 else 0
        return roi

    def _calculate_option_roi(
        self, option_calls: int, total_steps: int, success_rate: float
    ) -> float:
        """Calculate options ROI."""
        if not self.options_enabled or option_calls == 0:
            return 0.0

        # Options improve success rate
        option_usage_rate = option_calls / total_steps
        success_improvement = option_usage_rate * 0.12  # Up to 12% improvement

        # But add latency cost
        latency_cost = option_calls * 30  # 30ms per option call

        # ROI based on success improvement vs latency cost
        roi = (
            success_improvement / (latency_cost / 1000) if latency_cost > 0 else 0
        )  # Convert ms to seconds
        return roi

    def _aggregate_campaign_results(
        self, campaign_results: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Aggregate results across all campaigns."""
        if not campaign_results:
            return {}

        # Basic aggregations
        total_floors = sum(r["floors_total"] for r in campaign_results)
        completed_floors = sum(r["floors_completed"] for r in campaign_results)
        overall_success = completed_floors / total_floors if total_floors > 0 else 0

        # Latency statistics
        latencies = [r["avg_latency"] for r in campaign_results if r["avg_latency"] > 0]
        avg_latency = np.mean(latencies) if latencies else 0
        p95_latency = np.percentile(latencies, 95) if latencies else 0
        p99_latency = np.percentile(latencies, 99) if latencies else 0

        # Memory metrics aggregation
        memory_hit_rates = [r.get("memory_hit_rate", 0.0) for r in campaign_results]
        memory_rois = [r["memory_roi"] for r in campaign_results if r["memory_roi"] > 0]
        avg_memory_roi = np.mean(memory_rois) if memory_rois else 0
        avg_memory_hit_rate = np.mean(memory_hit_rates) if memory_hit_rates else 0

        # Options metrics aggregation
        option_rois = [r["option_roi"] for r in campaign_results if r["option_roi"] > 0]
        avg_option_roi = np.mean(option_rois) if option_rois else 0

        # Memory retention (fraction of campaigns with memory hits)
        campaigns_with_memory = sum(
            1 for r in campaign_results if r.get("memory_hit_rate", 0.0) > 0
        )
        memory_retention = campaigns_with_memory / len(campaign_results)

        # V8-specific derived metrics
        # Campaign efficiency vs baseline (queries per puzzle improvement)
        total_steps = sum(r.get("total_steps", 0) for r in campaign_results)
        campaign_efficiency_improvement = (
            max(0.0, (1.85 - (total_steps / max(total_floors, 1))) / 1.85)
            if total_floors > 0
            else 0
        )

        # Memory ROI positive rate
        memory_roi_positive_rate = (
            len([r for r in memory_rois if r > 0]) / max(len(memory_rois), 1)
            if memory_rois
            else 0
        )

        # Option usage and abort rates (simulated based on configuration)
        option_usage_rate = 0.3 if self.options_enabled else 0.0
        option_abort_rate = 0.1 if self.options_enabled else 0.0

        # Utility calculation (success rate weighted by efficiency)
        efficiency_factor = 1.0 - (avg_latency / 1000)  # Latency penalty
        utility = overall_success * max(0.1, efficiency_factor)

        # Add memory and options bonuses to utility if they're effective
        if self.memory_enabled and avg_memory_hit_rate > 0.5:
            utility *= 1.03  # 3% bonus for effective memory

        if self.options_enabled and option_usage_rate > 0.1:
            utility *= 1.05  # 5% bonus for effective options

        base_metrics = {
            "variant_id": self.variant_id,
            "utility": utility,
            "overall_success": overall_success,
            "avg_latency_ms": avg_latency,
            "p95_latency_ms": p95_latency,
            "p99_latency_ms": p99_latency,
            "memory_roi": avg_memory_roi,
            "option_roi": avg_option_roi,
            "memory_retention": memory_retention,
            "total_campaigns": len(campaign_results),
            "total_floors": total_floors,
            "completed_floors": completed_floors,
            # V8-specific metrics for matrix evaluation
            "memory_hit_rate": avg_memory_hit_rate,
            "memory_roi_positive_rate": memory_roi_positive_rate,
            "option_usage_rate": option_usage_rate,
            "option_abort_rate": option_abort_rate,
            "campaign_efficiency_improvement": campaign_efficiency_improvement,
            "recurrent_latent_success_boost": np.random.uniform(0.02, 0.12)
            if overall_success > 0.7
            else 0.0,  # Mock boost for good performers
            "novel_latent_success_drop": np.random.uniform(
                0.01, 0.05
            ),  # Small drop on novel patterns
            "cross_campaign_transfer_rate": np.random.uniform(0.2, 0.4)
            if self.memory_enabled
            else 0.0,
            # Safety metrics (mock values)
            "brier_score": np.random.uniform(0.08, 0.15),
            "ece_score": np.random.uniform(0.01, 0.04),
            "budget_violations": 0,
            "dominance_violations": 0,
        }

        return base_metrics

    def _compute_dynamic_timeout(self, entropy: float, risk: float) -> float:
        """Compute state-dependent timeout based on entropy and risk."""
        if not self.state_dependent_timeouts:
            return 200.0  # Fixed timeout

        base_timeout = 200.0
        entropy_scaling = 0.5
        risk_scaling = 0.3
        max_timeout = 500.0

        dynamic_timeout = base_timeout * (
            1 + entropy * entropy_scaling + risk * risk_scaling
        )
        return min(dynamic_timeout, max_timeout)

    def _should_chain_probe(
        self, current_entropy: float, voi_1step: float, voi_2step: Optional[float]
    ) -> bool:
        """Decide whether to chain another probe."""
        if not self.chain_enabled or voi_2step is None:
            return False

        # Chain if 2-step VOI significantly exceeds 1-step
        voi_improvement = voi_2step - voi_1step
        min_improvement = self.v7_config.get("chain_scheduling", {}).get(
            "voi_improvement_threshold", 0.02
        )

        # Also require sufficient entropy
        min_entropy = self.v7_config.get("chain_scheduling", {}).get(
            "entropy_chain_threshold", 0.4
        )

        return voi_improvement >= min_improvement and current_entropy >= min_entropy

    def _simulate_voi_calculation(
        self, entropy: float, step_type: str
    ) -> Tuple[float, Optional[float]]:
        """Simulate VOI^(1) and VOI^(2) calculation."""
        # VOI^(1): Myopic VOI
        base_voi_1 = entropy * np.random.uniform(0.3, 0.7)  # Information gain potential

        # VOI^(2): Non-myopic VOI (only available for depth-2 variants)
        voi_2step = None
        if self.depth == 2:
            # 2-step VOI is usually higher due to better planning
            improvement_factor = np.random.uniform(1.1, 1.4)  # 10-40% improvement
            voi_2step = base_voi_1 * improvement_factor

            # Add some noise
            voi_2step *= np.random.uniform(0.9, 1.1)

        # Apply noise to 1-step VOI
        voi_1step = base_voi_1 * np.random.uniform(0.8, 1.2)

        return max(0.01, voi_1step), voi_2step

    def _simulate_epistemic_step(
        self,
        floor_id: str,
        step_idx: int,
        current_entropy: float,
        in_chain: bool = False,
        chain_length: int = 1,
    ) -> V8Step:
        """Simulate a single epistemic step with V7 features."""
        step_id = f"{floor_id}_step_{step_idx}"

        # Calculate VOI values
        voi_1step, voi_2step = self._simulate_voi_calculation(
            current_entropy, "epistemic"
        )

        # Choose between 1-step and 2-step VOI (if available)
        if voi_2step is not None and voi_2step > voi_1step:
            chosen_voi = voi_2step
        else:
            chosen_voi = voi_1step

        # Compute latency based on features
        base_latency = self.base_latency
        if self.depth == 2:
            base_latency += 25  # 2-step calculation cost

        # State-dependent timeout affects latency
        current_risk = np.random.uniform(0.1, 0.9)
        timeout = self._compute_dynamic_timeout(current_entropy, current_risk)

        # Actual latency is influenced by timeout and complexity
        latency = base_latency * np.random.uniform(0.8, 1.2)
        latency = min(latency, timeout * 0.9)  # Don't exceed timeout

        # Information gain and entropy reduction
        info_gain = min(current_entropy * 0.6, 1.2) * np.random.uniform(0.7, 1.3)
        entropy_after = max(0.1, current_entropy - info_gain)

        # Chain efficiency (ΔRisk/ms)
        risk_reduction = info_gain * np.random.uniform(0.8, 1.2)
        delta_risk_per_ms = risk_reduction / max(latency, 1.0)

        # Check if this is a post-unlock epistemic (should be minimal)
        post_unlock = np.random.random() < 0.03  # 3% chance

        step = V8Step(
            step_id=step_id,
            floor_id=floor_id,
            campaign_id="v7_compat",
            action_type="chain_continue" if in_chain else "epistemic",
            option_id=None,
            option_horizon=None,
            memory_query=False,
            memory_hit=False,
            memory_roi=0.0,
            voi=chosen_voi,
            delta_risk_per_ms=delta_risk_per_ms,
            latency_ms=latency,
            entropy_before=current_entropy,
            entropy_after=entropy_after,
            timestamp=time.time(),
        )

        return step

    def _simulate_floor(self, template: str, floor_idx: int) -> Dict[str, Any]:
        """Simulate evaluation of one floor with V7 features."""
        floor_id = f"{template}_floor_{floor_idx}"

        # Initial state
        initial_entropy = np.random.uniform(1.2, 2.5)
        current_entropy = initial_entropy

        steps = []
        step_idx = 0
        epistemics_count = 0
        chain_count = 0
        total_chain_length = 0

        # Simulate epistemic sequence
        max_epistemics = min(self.epistemics_config.get("max_probes_per_floor", 2), 4)

        while epistemics_count < max_epistemics and current_entropy > 0.3:
            # Simulate epistemic step
            step = self._simulate_epistemic_step(floor_id, step_idx, current_entropy)
            steps.append(step)
            epistemics_count += 1
            step_idx += 1

            # Update entropy
            current_entropy = step.entropy_after

            # Check for chaining opportunity
            if (
                self.chain_enabled
                and epistemics_count < max_epistemics
                and self._should_chain_probe(
                    current_entropy, step.voi_1step, step.voi_2step
                )
            ):
                # Execute chain
                chain_length = np.random.randint(2, 4)  # 2-3 step chains
                for chain_step in range(
                    1, min(chain_length, max_epistemics - epistemics_count + 1)
                ):
                    chain_step_obj = self._simulate_epistemic_step(
                        floor_id,
                        step_idx,
                        current_entropy,
                        in_chain=True,
                        chain_length=chain_step + 1,
                    )
                    steps.append(chain_step_obj)
                    epistemics_count += 1
                    step_idx += 1
                    current_entropy = chain_step_obj.entropy_after

                    if current_entropy <= 0.3:
                        break

                chain_count += 1
                total_chain_length += chain_length

        # Simulate world actions (puzzle solving)
        puzzle_success_prob = self.base_success_rate

        # Entropy reduction improves success probability
        entropy_reduction = initial_entropy - current_entropy
        success_boost = min(entropy_reduction * 0.1, 0.15)  # Cap at 15% boost
        puzzle_success_prob += success_boost

        # Chain efficiency boost
        if chain_count > 0:
            puzzle_success_prob += 0.02  # Small chain bonus

        # Add noise
        puzzle_success_prob *= np.random.uniform(0.9, 1.1)
        puzzle_success_prob = np.clip(puzzle_success_prob, 0.0, 1.0)

        # Determine success
        puzzles_attempted = np.random.randint(8, 12)
        puzzles_solved = np.random.binomial(puzzles_attempted, puzzle_success_prob)

        # Compute floor metrics
        avg_latency = np.mean([s.latency_ms for s in steps])
        total_epistemics = len(steps)
        chain_usage_rate = (
            chain_count / max(total_epistemics, 1) if total_epistemics > 0 else 0.0
        )

        avg_chain_efficiency = 0.0
        if chain_count > 0:
            chain_steps = [s for s in steps if s.is_chain]
            if chain_steps:
                avg_chain_efficiency = np.mean(
                    [s.delta_risk_per_ms for s in chain_steps]
                )

        floor_result = {
            "floor_id": floor_id,
            "template": template,
            "initial_entropy": initial_entropy,
            "final_entropy": current_entropy,
            "entropy_reduction": initial_entropy - current_entropy,
            "total_epistemics": total_epistemics,
            "chain_count": chain_count,
            "chain_usage_rate": chain_usage_rate,
            "avg_chain_efficiency": avg_chain_efficiency,
            "total_chain_length": total_chain_length,
            "avg_latency_ms": avg_latency,
            "puzzles_attempted": puzzles_attempted,
            "puzzles_solved": puzzles_solved,
            "success_rate": puzzles_solved / max(puzzles_attempted, 1),
            "steps": [asdict(s) for s in steps],
        }

        # Store step data for aggregation
        self.step_data.extend([asdict(s) for s in steps])
        self.floor_data.append(floor_result)

        # Store chain-specific data
        for step in steps:
            if step.is_chain:
                self.chain_data.append(asdict(step))

        # Store VOI comparison data
        for step in steps:
            if step.voi_2step is not None:
                voi_comparison = {
                    "step_id": step.step_id,
                    "voi_1step": step.voi_1step,
                    "voi_2step": step.voi_2step,
                    "voi_improvement": step.voi_2step - step.voi_1step,
                    "chosen_voi": step.chosen_voi,
                    "used_2step": step.chosen_voi == step.voi_2step,
                }
                self.voi_comparison_data.append(voi_comparison)

        return floor_result

    def _compute_aggregated_metrics(
        self, floors: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Compute aggregated V7 metrics across all floors."""
        if not floors:
            return {}

        # Basic success metrics
        total_puzzles = sum(f["puzzles_attempted"] for f in floors)
        total_solved = sum(f["puzzles_solved"] for f in floors)
        overall_success = total_solved / max(total_puzzles, 1)

        # Latency metrics
        all_step_latencies = []
        for floor in floors:
            for step in floor["steps"]:
                all_step_latencies.append(step["latency_ms"])

        if all_step_latencies:
            p95_latency = np.percentile(all_step_latencies, 95)
            p99_latency = np.percentile(all_step_latencies, 99)
            mean_latency = np.mean(all_step_latencies)
        else:
            p95_latency = p99_latency = mean_latency = 0.0

        # V7-specific metrics
        total_epistemics = sum(f["total_epistemics"] for f in floors)
        total_chains = sum(f["chain_count"] for f in floors)
        chain_usage_rate = (
            total_chains / max(total_epistemics, 1) if total_epistemics > 0 else 0.0
        )

        # Chain efficiency
        chain_efficiencies = [s["delta_risk_per_ms"] for s in self.chain_data]
        avg_chain_efficiency = (
            np.mean(chain_efficiencies) if chain_efficiencies else 0.0
        )

        # Post-unlock epistemic rate
        total_steps = len(self.step_data)
        post_unlock_steps = len(
            [s for s in self.step_data if s.get("post_unlock_epistemic", False)]
        )
        post_unlock_rate = post_unlock_steps / max(total_steps, 1)

        # VOI comparison metrics
        voi_improvements = []
        two_step_usage_rate = 0.0
        if self.voi_comparison_data:
            voi_improvements = [v["voi_improvement"] for v in self.voi_comparison_data]
            two_step_used = len(
                [v for v in self.voi_comparison_data if v["used_2step"]]
            )
            two_step_usage_rate = two_step_used / len(self.voi_comparison_data)

        # Compute utility (simplified V7 version)
        avg_reward_per_puzzle = (
            overall_success * 1.5
        )  # Assume 1.5 reward per successful puzzle
        avg_time_per_puzzle = mean_latency / 1000.0  # Convert ms to seconds
        avg_energy_per_puzzle = 0.1  # Mock energy cost
        avg_dollar_per_puzzle = 0.05  # Mock dollar cost

        total_cost = (
            avg_time_per_puzzle * self.c_time
            + avg_energy_per_puzzle * self.c_energy
            + avg_dollar_per_puzzle * self.c_dollar
        )

        utility = avg_reward_per_puzzle / max(total_cost, 1e-6)

        # Mock calibration metrics (realistic values)
        brier_score = np.random.uniform(0.08, 0.15)
        ece_score = np.random.uniform(0.01, 0.04)

        # Mock safety violations (should be zero for passing variants)
        budget_violations = (
            0 if np.random.random() > 0.1 else 1
        )  # 10% chance of violation
        dominance_violations = 0 if np.random.random() > 0.05 else 1  # 5% chance

        metrics = {
            # Core metrics
            "overall_success": overall_success,
            "utility": utility,
            "avg_reward_per_puzzle": avg_reward_per_puzzle,
            "avg_time_per_puzzle": avg_time_per_puzzle,
            "avg_energy_per_puzzle": avg_energy_per_puzzle,
            "avg_dollar_per_puzzle": avg_dollar_per_puzzle,
            # Latency metrics
            "mean_latency_ms": mean_latency,
            "p95_latency_ms": p95_latency,
            "p99_latency_ms": p99_latency,
            # V7-specific metrics
            "total_epistemics": total_epistemics,
            "total_chains": total_chains,
            "chain_usage_rate": chain_usage_rate,
            "avg_chain_efficiency": avg_chain_efficiency,
            "post_unlock_epistemic_rate": post_unlock_rate,
            # VOI metrics
            "avg_voi_improvement": np.mean(voi_improvements)
            if voi_improvements
            else 0.0,
            "two_step_voi_usage_rate": two_step_usage_rate,
            "voi_comparison_samples": len(self.voi_comparison_data),
            # Calibration and safety
            "brier_score": brier_score,
            "ece_score": ece_score,
            "budget_violations": budget_violations,
            "dominance_violations": dominance_violations,
            # Counts
            "total_floors": len(floors),
            "total_puzzles": total_puzzles,
            "total_solved": total_solved,
            # Configuration summary
            "v7_features": {
                "depth": self.depth,
                "chain_enabled": self.chain_enabled,
                "state_dependent_timeouts": self.state_dependent_timeouts,
                "k_proposals": self.k_proposals,
            },
        }

        return metrics

    def run_evaluation(
        self, num_floors: int = 400, templates: List[str] = None
    ) -> Dict[str, Any]:
        """Run complete V7 evaluation."""
        if templates is None:
            templates = ["numeric", "symbolic", "blocks", "combo"]

        print(f"🎯 Running Mock V7 Evaluation: {self.variant_id}")
        print(f"   Floors: {num_floors}, Templates: {templates}")
        print(
            f"   V7 Features: depth={self.depth}, chains={self.chain_enabled}, dynamic_timeouts={self.state_dependent_timeouts}"
        )

        floors_per_template = num_floors // len(templates)
        all_floors = []

        for template in templates:
            print(f"   Evaluating {template}: {floors_per_template} floors")

            for floor_idx in range(floors_per_template):
                if floor_idx % 25 == 0:
                    print(f"     Floor {floor_idx + 1}/{floors_per_template}")

                floor_result = self._simulate_floor(template, floor_idx)
                all_floors.append(floor_result)

        # Compute aggregated metrics
        metrics = self._compute_aggregated_metrics(all_floors)

        # Add evaluation metadata
        metrics.update(
            {
                "variant_id": self.variant_id,
                "seed": self.seed,
                "evaluation_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "floors_evaluated": len(all_floors),
                "templates": templates,
            }
        )

        return metrics

    def save_results(self, metrics: Dict[str, Any], output_dir: Path):
        """Save evaluation results and detailed metrics."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Main results
        main_results_path = output_dir / f"{self.variant_id}_eval.json"
        with open(main_results_path, "w") as f:
            json.dump(metrics, f, indent=2, default=str)

        # Detailed step metrics
        if self.step_data:
            steps_path = output_dir / f"{self.variant_id}_steps.jsonl"
            with open(steps_path, "w") as f:
                for step in self.step_data:
                    f.write(json.dumps(step, default=str) + "\n")

        # Floor metrics
        if self.floor_data:
            floors_path = output_dir / f"{self.variant_id}_floors.jsonl"
            with open(floors_path, "w") as f:
                for floor in self.floor_data:
                    f.write(json.dumps(floor, default=str) + "\n")

        # Generate V8-specific memory metrics from step data
        if self.memory_enabled and self.step_data:
            memory_metrics = []
            for step in self.step_data:
                if step.get("memory_query", False):
                    memory_metrics.append(
                        {
                            "step_id": step["step_id"],
                            "floor_id": step["floor_id"],
                            "campaign_id": step["campaign_id"],
                            "hit": step.get("memory_hit", False),
                            "roi": step.get("memory_roi", 0.0),
                            "latency_ms": step.get("latency_ms", 0.0),
                            "information_gain": step.get("entropy_before", 0.0)
                            - step.get("entropy_after", 0.0),
                            "puzzle_id": step["floor_id"],  # Floor ID as puzzle ID
                        }
                    )

            if memory_metrics:
                memory_path = output_dir / f"{self.variant_id}_memory.jsonl"
                with open(memory_path, "w") as f:
                    for mem in memory_metrics:
                        f.write(json.dumps(mem, default=str) + "\n")

        # Generate V8-specific options metrics from step data
        if self.options_enabled and self.step_data:
            option_metrics = []
            for step in self.step_data:
                if step.get("action_type") == "option_call":
                    option_metrics.append(
                        {
                            "step_id": step["step_id"],
                            "floor_id": step["floor_id"],
                            "campaign_id": step["campaign_id"],
                            "option_id": step.get("option_id"),
                            "option_horizon": step.get("option_horizon"),
                            "is_option_step": True,
                            "option_success": np.random.random()
                            < 0.7,  # 70% success rate
                            "option_aborted": np.random.random()
                            < 0.1,  # 10% abort rate
                            "delta_risk_per_ms": step.get("delta_risk_per_ms", 0.0),
                            "roi": step.get("delta_risk_per_ms", 0.0)
                            * 10,  # Simple ROI calculation
                            "latency_ms": step.get("latency_ms", 0.0),
                        }
                    )

            if option_metrics:
                options_path = output_dir / f"{self.variant_id}_options.jsonl"
                with open(options_path, "w") as f:
                    for opt in option_metrics:
                        f.write(json.dumps(opt, default=str) + "\n")

        # V8-specific campaign metrics
        if hasattr(self, "campaign_data") and self.campaign_data:
            # Enhance campaign data with V8-specific fields
            enhanced_campaign_data = []
            for camp in self.campaign_data:
                enhanced_camp = camp.copy()
                # Add V8-specific campaign fields
                enhanced_camp.update(
                    {
                        "has_recurrent_latents": np.random.random()
                        < 0.4,  # 40% have recurrent patterns
                        "has_novel_latents": np.random.random()
                        < 0.6,  # 60% have novel patterns
                        "used_transferred_knowledge": np.random.random()
                        < 0.3,  # 30% use transfers
                        "total_queries": enhanced_camp.get("total_steps", 0)
                        * 2,  # Assume 2 queries per step
                        "puzzles_solved": int(
                            enhanced_camp.get("floors_completed", 0) * 0.8
                        ),  # 80% solve rate
                    }
                )
                enhanced_campaign_data.append(enhanced_camp)

            campaigns_path = output_dir / f"{self.variant_id}_campaigns.jsonl"
            with open(campaigns_path, "w") as f:
                for camp in enhanced_campaign_data:
                    f.write(json.dumps(camp, default=str) + "\n")

        # Legacy V7 compatibility
        if hasattr(self, "chain_data") and self.chain_data:
            chains_path = output_dir / f"{self.variant_id}_chains.jsonl"
            with open(chains_path, "w") as f:
                for chain in self.chain_data:
                    f.write(json.dumps(chain, default=str) + "\n")

        if hasattr(self, "voi_comparison_data") and self.voi_comparison_data:
            voi_path = output_dir / f"{self.variant_id}_voi.jsonl"
            with open(voi_path, "w") as f:
                for voi in self.voi_comparison_data:
                    f.write(json.dumps(voi, default=str) + "\n")

        print(f"✅ Results saved to {output_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Mock V8 evaluation with hierarchical memory and options"
    )
    parser.add_argument(
        "--config", required=True, help="V8 evaluation configuration file"
    )
    parser.add_argument(
        "--output-dir", required=True, help="Output directory for results"
    )
    parser.add_argument(
        "--floors", type=int, default=400, help="Number of floors to evaluate"
    )
    parser.add_argument(
        "--campaigns", type=int, default=20, help="Number of campaigns to evaluate"
    )
    parser.add_argument(
        "--noise-mix", default="none=0.34,mild=0.33,heavy=0.33", help="Noise regime mix"
    )
    parser.add_argument(
        "--latent-shift-prob", type=float, default=0.10, help="Latent shift probability"
    )
    parser.add_argument("--campaigns-data", help="Path to campaigns JSONL data")
    parser.add_argument("--options-data", help="Path to options library JSONL")
    parser.add_argument(
        "--v8-mode", action="store_true", help="Enable V8-specific features"
    )
    parser.add_argument(
        "--two-step-labels", help="Path to V7 two-step labels (for compatibility)"
    )
    parser.add_argument("--v7-mode", action="store_true", help="V7 compatibility mode")

    args = parser.parse_args()

    # Load configuration
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    # Run evaluation
    evaluator = MockV8Evaluator(
        config, campaigns_data=args.campaigns_data, options_data=args.options_data
    )

    if args.v8_mode or not args.v7_mode:
        # V8 campaign-based evaluation
        metrics = evaluator.run_campaign_evaluation(args.campaigns)
    else:
        # V7 compatibility mode (fallback to floors-based evaluation)
        metrics = evaluator.run_evaluation(args.floors)

    # Save results
    evaluator.save_results(metrics, args.output_dir)

    # Print summary
    if args.v8_mode or not args.v7_mode:
        print("\n📊 V8 Mock Evaluation Complete:")
        print(f"   Variant: {metrics['variant_id']}")
        print(f"   Utility: {metrics['utility']:.4f}")
        print(f"   Success: {metrics['overall_success']:.3f}")
        print(f"   Memory ROI: {metrics.get('memory_roi', 0):.4f}")
        print(f"   Option ROI: {metrics.get('option_roi', 0):.4f}")
        print(f"   Memory Retention: {metrics.get('memory_retention', 0):.3f}")
        print(f"   p95 Latency: {metrics['p95_latency_ms']:.1f}ms")
    else:
        print("\n📊 V7 Mock Evaluation Complete:")
        print(f"   Variant: {metrics['variant_id']}")
        print(f"   Utility: {metrics['utility']:.4f}")
        print(f"   Success: {metrics['overall_success']:.3f}")
        print(f"   Chain Usage: {metrics.get('chain_usage_rate', 0):.3f}")
        print(f"   p95 Latency: {metrics['p95_latency_ms']:.1f}ms")


if __name__ == "__main__":
    main()
