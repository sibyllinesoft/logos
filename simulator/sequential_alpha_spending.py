"""
Sequential Alpha-Spending for Statistical Power Control
======================================================

Implements sequential alpha-spending over 4 twelve-hour looks (A1/A2, B1/B2) 
to maintain family-wise Type-I error control while enabling early stopping.

From TODO.md: "Use sequential alpha-spending over the 4 twelve-hour looks (A1/A2, B1/B2) 
to keep family-wise Type-I error sane; stop early only on LCB(ΔU) > 0 and all struggle 
buckets non-worsening."

Key Components:
1. AlphaSpendingFunction: O'Brien-Fleming spending function implementation
2. SequentialTestManager: Manages sequential looks and alpha allocation
3. EarlyStoppingAnalyzer: Analyzes efficacy, futility, and safety stopping rules
4. PowerAnalysisCalculator: Calculates required power and effect sizes
5. SequentialTestOrchestrator: Orchestrates complete sequential testing workflow
"""

import time
import logging
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional, Tuple, Union
from pathlib import Path
import json
import yaml
from abc import ABC, abstractmethod
from collections import defaultdict
import scipy.stats
from scipy.stats import norm
from scipy.special import ndtr
from enum import Enum
import math

logger = logging.getLogger(__name__)


class StoppingReason(Enum):
    """Reasons for early stopping in sequential testing."""
    EFFICACY_SUCCESS = "efficacy_success"
    FUTILITY_FAILURE = "futility_failure"
    SAFETY_VIOLATION = "safety_violation"
    CONTINUE_TESTING = "continue_testing"
    FINAL_ANALYSIS = "final_analysis"


@dataclass
class LookResult:
    """Result of a sequential testing look."""
    
    look_name: str
    look_number: int
    scheduled_hour: int
    actual_timestamp: float
    
    # Alpha spending
    alpha_spent_cumulative: float
    alpha_spent_incremental: float
    alpha_remaining: float
    
    # Test statistics
    z_statistic: float
    p_value: float
    effect_size_estimate: float
    confidence_interval: Tuple[float, float]
    
    # Stopping decision
    stopping_decision: StoppingReason
    critical_value: float
    
    # Supporting data
    n_episodes: int
    lcb_delta_u: float
    struggle_buckets_status: Dict[str, bool]
    quality_gates_status: Dict[str, bool]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "look_name": self.look_name,
            "look_number": self.look_number,
            "scheduled_hour": self.scheduled_hour,
            "actual_timestamp": self.actual_timestamp,
            "alpha_spent_cumulative": self.alpha_spent_cumulative,
            "alpha_spent_incremental": self.alpha_spent_incremental,
            "alpha_remaining": self.alpha_remaining,
            "z_statistic": self.z_statistic,
            "p_value": self.p_value,
            "effect_size_estimate": self.effect_size_estimate,
            "confidence_interval": list(self.confidence_interval),
            "stopping_decision": self.stopping_decision.value,
            "critical_value": self.critical_value,
            "n_episodes": self.n_episodes,
            "lcb_delta_u": self.lcb_delta_u,
            "struggle_buckets_status": self.struggle_buckets_status,
            "quality_gates_status": self.quality_gates_status
        }


class AlphaSpendingFunction(ABC):
    """Abstract base class for alpha spending functions."""
    
    @abstractmethod
    def compute_alpha_spent(
        self, 
        information_fraction: float,
        total_alpha: float = 0.05
    ) -> float:
        """
        Compute cumulative alpha spent at given information fraction.
        
        Args:
            information_fraction: Fraction of total information (0 to 1)
            total_alpha: Total alpha to spend
            
        Returns:
            Cumulative alpha spent
        """
        pass
    
    @abstractmethod
    def compute_critical_value(
        self,
        alpha_spent: float,
        information_fraction: float
    ) -> float:
        """
        Compute critical value for hypothesis test.
        
        Args:
            alpha_spent: Alpha spent at this look
            information_fraction: Information fraction
            
        Returns:
            Critical z-value for rejection
        """
        pass


class OBrienFlemingSpendingFunction(AlphaSpendingFunction):
    """
    O'Brien-Fleming alpha spending function.
    
    Provides conservative early spending with most alpha reserved for later looks.
    Formula: α(t) = 2[1 - Φ(z_{α/2}/√t)] where t is information fraction
    """
    
    def compute_alpha_spent(
        self, 
        information_fraction: float,
        total_alpha: float = 0.05
    ) -> float:
        """Compute O'Brien-Fleming alpha spending."""
        
        if information_fraction <= 0:
            return 0.0
        if information_fraction >= 1:
            return total_alpha
        
        # z_{α/2} critical value for two-sided test
        z_alpha_half = norm.ppf(1 - total_alpha / 2)
        
        # O'Brien-Fleming formula
        alpha_spent = 2 * (1 - ndtr(z_alpha_half / np.sqrt(information_fraction)))
        
        return min(alpha_spent, total_alpha)
    
    def compute_critical_value(
        self,
        alpha_spent: float,
        information_fraction: float
    ) -> float:
        """Compute critical value for O'Brien-Fleming boundary."""
        
        if alpha_spent <= 0:
            return np.inf
        
        # Two-sided critical value
        z_critical = norm.ppf(1 - alpha_spent / 2)
        
        # Adjust for information fraction (O'Brien-Fleming boundary)
        boundary_value = z_critical / np.sqrt(information_fraction)
        
        return boundary_value


class LanDeMetsSpendingFunction(AlphaSpendingFunction):
    """
    Lan-DeMets alpha spending function with flexible spending rate.
    
    More flexible than O'Brien-Fleming, allows customizable spending pattern.
    """
    
    def __init__(self, spending_parameter: float = 0.5):
        """
        Initialize with spending parameter.
        
        Args:
            spending_parameter: Controls spending rate (0.5 = moderate, 0.1 = conservative)
        """
        self.spending_parameter = spending_parameter
    
    def compute_alpha_spent(
        self,
        information_fraction: float,
        total_alpha: float = 0.05
    ) -> float:
        """Compute Lan-DeMets alpha spending."""
        
        if information_fraction <= 0:
            return 0.0
        if information_fraction >= 1:
            return total_alpha
        
        # Lan-DeMets spending pattern
        alpha_spent = total_alpha * (information_fraction ** self.spending_parameter)
        
        return alpha_spent
    
    def compute_critical_value(
        self,
        alpha_spent: float,
        information_fraction: float
    ) -> float:
        """Compute critical value for Lan-DeMets boundary."""
        
        if alpha_spent <= 0:
            return np.inf
        
        # Standard critical value
        z_critical = norm.ppf(1 - alpha_spent / 2)
        
        return z_critical


class PowerAnalysisCalculator:
    """
    Calculates statistical power and required sample sizes for sequential testing.
    """
    
    def __init__(
        self,
        baseline_episodes_per_day: int = 1300,
        target_power: float = 0.80,
        type_i_error: float = 0.05
    ):
        self.baseline_episodes_per_day = baseline_episodes_per_day
        self.target_power = target_power
        self.type_i_error = type_i_error
        
        logger.info(
            f"Power analysis calculator initialized: episodes/day={baseline_episodes_per_day}, "
            f"power={target_power}, α={type_i_error}"
        )
    
    def calculate_required_sample_size(
        self,
        effect_size: float,
        allocation_ratio: float = 1.0
    ) -> int:
        """
        Calculate required sample size for detecting effect size.
        
        Args:
            effect_size: Standardized effect size to detect
            allocation_ratio: Ratio of treatment to control allocation
            
        Returns:
            Required total sample size
        """
        
        # Critical values
        z_alpha = norm.ppf(1 - self.type_i_error / 2)  # Two-sided
        z_beta = norm.ppf(self.target_power)
        
        # Sample size formula for two-group comparison
        variance_factor = (1 + 1/allocation_ratio) / allocation_ratio
        
        n_per_group = ((z_alpha + z_beta) ** 2) * variance_factor / (effect_size ** 2)
        total_n = n_per_group * (1 + allocation_ratio)
        
        return int(np.ceil(total_n))
    
    def calculate_detectable_effect_size(
        self,
        sample_size: int,
        allocation_ratio: float = 1.0
    ) -> float:
        """
        Calculate detectable effect size for given sample size.
        
        Args:
            sample_size: Available total sample size
            allocation_ratio: Allocation ratio
            
        Returns:
            Minimum detectable effect size
        """
        
        # Critical values
        z_alpha = norm.ppf(1 - self.type_i_error / 2)
        z_beta = norm.ppf(self.target_power)
        
        # Effective sample size per group
        n_per_group = sample_size / (1 + allocation_ratio)
        variance_factor = (1 + 1/allocation_ratio) / allocation_ratio
        
        # Effect size calculation
        effect_size = (z_alpha + z_beta) * np.sqrt(variance_factor / n_per_group)
        
        return effect_size
    
    def calculate_power_at_effect_size(
        self,
        effect_size: float,
        sample_size: int,
        allocation_ratio: float = 1.0
    ) -> float:
        """
        Calculate statistical power for detecting given effect size.
        
        Args:
            effect_size: Effect size to detect
            sample_size: Available sample size
            allocation_ratio: Allocation ratio
            
        Returns:
            Statistical power (0-1)
        """
        
        # Critical value
        z_alpha = norm.ppf(1 - self.type_i_error / 2)
        
        # Effective sample size and variance
        n_per_group = sample_size / (1 + allocation_ratio)
        variance_factor = (1 + 1/allocation_ratio) / allocation_ratio
        
        # Non-centrality parameter
        ncp = effect_size * np.sqrt(n_per_group / variance_factor)
        
        # Power calculation
        power = 1 - norm.cdf(z_alpha - ncp)
        
        return power
    
    def get_power_analysis_summary(
        self,
        expected_effect_size: float,
        available_episodes: int
    ) -> Dict[str, Any]:
        """Get comprehensive power analysis summary."""
        
        required_n = self.calculate_required_sample_size(expected_effect_size)
        detectable_effect = self.calculate_detectable_effect_size(available_episodes)
        achieved_power = self.calculate_power_at_effect_size(
            expected_effect_size, available_episodes
        )
        
        return {
            "target_parameters": {
                "expected_effect_size": expected_effect_size,
                "target_power": self.target_power,
                "type_i_error": self.type_i_error
            },
            "sample_size_analysis": {
                "available_episodes": available_episodes,
                "required_episodes": required_n,
                "sample_size_adequate": available_episodes >= required_n
            },
            "power_analysis": {
                "achieved_power": achieved_power,
                "power_adequate": achieved_power >= self.target_power,
                "detectable_effect_size": detectable_effect,
                "effect_size_realistic": detectable_effect <= expected_effect_size * 1.2
            },
            "recommendation": (
                "sufficient_power" if (achieved_power >= self.target_power and available_episodes >= required_n)
                else "insufficient_power"
            )
        }


class EarlyStoppingAnalyzer:
    """
    Analyzes early stopping conditions for efficacy, futility, and safety.
    
    Implements stopping rules from TODO.md:
    - Efficacy: LCB(ΔU) > 0 and all struggle buckets non-worsening
    - Futility: P(success at final look) < 0.10
    - Safety: any quality gate failure (immediate)
    """
    
    def __init__(self):
        logger.info("Early stopping analyzer initialized")
    
    def analyze_stopping_conditions(
        self,
        lcb_delta_u: float,
        struggle_buckets_status: Dict[str, bool],
        quality_gates_status: Dict[str, bool],
        current_power: float,
        information_fraction: float
    ) -> Tuple[StoppingReason, Dict[str, Any]]:
        """
        Analyze all early stopping conditions.
        
        Args:
            lcb_delta_u: Lower confidence bound of treatment effect
            struggle_buckets_status: Per-bucket struggle mass status
            quality_gates_status: Quality gate pass/fail status
            current_power: Current statistical power
            information_fraction: Current information fraction
            
        Returns:
            (stopping_reason, analysis_details)
        """
        
        analysis_details = {
            "efficacy_analysis": {},
            "futility_analysis": {},
            "safety_analysis": {}
        }
        
        # 1. Safety stopping (highest priority)
        safety_result = self._analyze_safety_stopping(quality_gates_status)
        analysis_details["safety_analysis"] = safety_result
        
        if safety_result["stop_for_safety"]:
            return StoppingReason.SAFETY_VIOLATION, analysis_details
        
        # 2. Efficacy stopping
        efficacy_result = self._analyze_efficacy_stopping(
            lcb_delta_u, struggle_buckets_status
        )
        analysis_details["efficacy_analysis"] = efficacy_result
        
        if efficacy_result["stop_for_efficacy"]:
            return StoppingReason.EFFICACY_SUCCESS, analysis_details
        
        # 3. Futility stopping
        futility_result = self._analyze_futility_stopping(
            current_power, information_fraction
        )
        analysis_details["futility_analysis"] = futility_result
        
        if futility_result["stop_for_futility"]:
            return StoppingReason.FUTILITY_FAILURE, analysis_details
        
        # 4. Continue testing
        return StoppingReason.CONTINUE_TESTING, analysis_details
    
    def _analyze_safety_stopping(
        self, 
        quality_gates_status: Dict[str, bool]
    ) -> Dict[str, Any]:
        """Analyze safety stopping conditions."""
        
        # Check for any quality gate failures
        failed_gates = [gate for gate, passed in quality_gates_status.items() if not passed]
        stop_for_safety = len(failed_gates) > 0
        
        return {
            "stop_for_safety": stop_for_safety,
            "failed_gates": failed_gates,
            "total_gates": len(quality_gates_status),
            "gates_passed": sum(quality_gates_status.values()),
            "reason": (
                "Quality gate failures detected" if stop_for_safety 
                else "All quality gates passing"
            )
        }
    
    def _analyze_efficacy_stopping(
        self,
        lcb_delta_u: float,
        struggle_buckets_status: Dict[str, bool]
    ) -> Dict[str, Any]:
        """Analyze efficacy stopping conditions."""
        
        # Condition 1: LCB(ΔU) > 0
        lcb_positive = lcb_delta_u > 0.0
        
        # Condition 2: All struggle buckets non-worsening
        all_buckets_ok = all(struggle_buckets_status.values())
        
        # Both conditions required for efficacy stopping
        stop_for_efficacy = lcb_positive and all_buckets_ok
        
        worsening_buckets = [
            bucket for bucket, ok in struggle_buckets_status.items() if not ok
        ]
        
        return {
            "stop_for_efficacy": stop_for_efficacy,
            "lcb_delta_u": lcb_delta_u,
            "lcb_positive": lcb_positive,
            "all_buckets_non_worsening": all_buckets_ok,
            "worsening_buckets": worsening_buckets,
            "total_buckets": len(struggle_buckets_status),
            "reason": (
                f"LCB(ΔU)={lcb_delta_u:.4f}>0 and all struggle buckets OK" if stop_for_efficacy
                else f"LCB(ΔU)={lcb_delta_u:.4f} or struggle buckets worsening: {worsening_buckets}"
            )
        }
    
    def _analyze_futility_stopping(
        self,
        current_power: float,
        information_fraction: float
    ) -> Dict[str, Any]:
        """Analyze futility stopping conditions."""
        
        # TODO.md threshold: P(success at final look) < 0.10
        futility_threshold = 0.10
        
        # Estimate probability of success at final look
        # This is a simplified model - real implementation would use conditional power
        remaining_information = 1.0 - information_fraction
        
        if remaining_information <= 0:
            # At final analysis
            prob_final_success = current_power
        else:
            # Rough approximation: scale current power by remaining information
            prob_final_success = current_power * (1.0 + remaining_information)
            prob_final_success = min(prob_final_success, 1.0)
        
        stop_for_futility = prob_final_success < futility_threshold
        
        return {
            "stop_for_futility": stop_for_futility,
            "prob_final_success": prob_final_success,
            "futility_threshold": futility_threshold,
            "current_power": current_power,
            "information_fraction": information_fraction,
            "remaining_information": remaining_information,
            "reason": (
                f"P(success at final)={prob_final_success:.3f} < {futility_threshold}" if stop_for_futility
                else f"P(success at final)={prob_final_success:.3f} ≥ {futility_threshold}"
            )
        }


class SequentialTestManager:
    """
    Manages sequential testing with alpha spending across multiple looks.
    
    Coordinates the four looks (A1/A2, B1/B2) with proper alpha allocation.
    """
    
    def __init__(
        self,
        total_alpha: float = 0.05,
        spending_function: str = "obrien_fleming",
        look_schedule: List[Dict[str, Any]] = None
    ):
        self.total_alpha = total_alpha
        self.alpha_remaining = total_alpha
        
        # Initialize spending function
        if spending_function == "obrien_fleming":
            self.spending_function = OBrienFlemingSpendingFunction()
        elif spending_function == "lan_demets":
            self.spending_function = LanDeMetsSpendingFunction()
        else:
            raise ValueError(f"Unknown spending function: {spending_function}")
        
        # Default look schedule from TODO.md
        if look_schedule is None:
            look_schedule = [
                {"name": "A1", "hour": 12, "information_fraction": 0.25},
                {"name": "A2", "hour": 24, "information_fraction": 0.50},
                {"name": "B1", "hour": 36, "information_fraction": 0.75},
                {"name": "B2", "hour": 48, "information_fraction": 1.00}
            ]
        
        self.look_schedule = look_schedule
        self.total_looks = len(look_schedule)
        
        # Tracking
        self.completed_looks: List[LookResult] = []
        self.current_look_index = 0
        self.trial_stopped = False
        self.stopping_reason: Optional[StoppingReason] = None
        
        # Initialize analyzers
        self.power_calculator = PowerAnalysisCalculator()
        self.stopping_analyzer = EarlyStoppingAnalyzer()
        
        logger.info(
            f"Sequential test manager initialized: {len(look_schedule)} looks, "
            f"spending_function={spending_function}, total_α={total_alpha}"
        )
    
    def conduct_look(
        self,
        look_data: Dict[str, Any]
    ) -> LookResult:
        """
        Conduct a sequential testing look.
        
        Args:
            look_data: Data for current look including effect estimates and metrics
            
        Returns:
            LookResult with analysis and stopping decision
        """
        
        if self.trial_stopped:
            raise ValueError("Trial already stopped - cannot conduct additional looks")
        
        if self.current_look_index >= len(self.look_schedule):
            raise ValueError("All planned looks completed")
        
        current_look_config = self.look_schedule[self.current_look_index]
        look_name = current_look_config["name"]
        information_fraction = current_look_config["information_fraction"]
        
        logger.info(f"Conducting look {look_name} (info_fraction={information_fraction:.2f})")
        
        # Calculate alpha spending
        cumulative_alpha = self.spending_function.compute_alpha_spent(
            information_fraction, self.total_alpha
        )
        
        # Incremental alpha for this look
        previous_alpha = (
            self.completed_looks[-1].alpha_spent_cumulative 
            if self.completed_looks else 0.0
        )
        incremental_alpha = cumulative_alpha - previous_alpha
        
        # Critical value for this look
        critical_value = self.spending_function.compute_critical_value(
            incremental_alpha, information_fraction
        )
        
        # Extract test statistics
        effect_estimate = look_data.get('effect_estimate', 0.0)
        effect_variance = look_data.get('effect_variance', 1.0)
        n_episodes = look_data.get('n_episodes', 0)
        
        # Compute z-statistic
        z_statistic = effect_estimate / np.sqrt(effect_variance) if effect_variance > 0 else 0.0
        
        # P-value (two-sided)
        p_value = 2 * (1 - norm.cdf(abs(z_statistic)))
        
        # Confidence interval
        z_alpha_half = norm.ppf(1 - incremental_alpha / 2)
        ci_half_width = z_alpha_half * np.sqrt(effect_variance)
        confidence_interval = (
            effect_estimate - ci_half_width,
            effect_estimate + ci_half_width
        )
        
        # Early stopping analysis
        stopping_reason, stopping_details = self.stopping_analyzer.analyze_stopping_conditions(
            lcb_delta_u=look_data.get('lcb_delta_u', 0.0),
            struggle_buckets_status=look_data.get('struggle_buckets_status', {}),
            quality_gates_status=look_data.get('quality_gates_status', {}),
            current_power=look_data.get('current_power', 0.5),
            information_fraction=information_fraction
        )
        
        # Check statistical significance against sequential boundary
        if abs(z_statistic) > critical_value and stopping_reason == StoppingReason.CONTINUE_TESTING:
            stopping_reason = StoppingReason.EFFICACY_SUCCESS
        
        # Final look handling
        if self.current_look_index == len(self.look_schedule) - 1:
            stopping_reason = StoppingReason.FINAL_ANALYSIS
        
        # Create look result
        look_result = LookResult(
            look_name=look_name,
            look_number=self.current_look_index + 1,
            scheduled_hour=current_look_config["hour"],
            actual_timestamp=time.time(),
            alpha_spent_cumulative=cumulative_alpha,
            alpha_spent_incremental=incremental_alpha,
            alpha_remaining=self.total_alpha - cumulative_alpha,
            z_statistic=z_statistic,
            p_value=p_value,
            effect_size_estimate=effect_estimate,
            confidence_interval=confidence_interval,
            stopping_decision=stopping_reason,
            critical_value=critical_value,
            n_episodes=n_episodes,
            lcb_delta_u=look_data.get('lcb_delta_u', 0.0),
            struggle_buckets_status=look_data.get('struggle_buckets_status', {}),
            quality_gates_status=look_data.get('quality_gates_status', {})
        )
        
        # Record look result
        self.completed_looks.append(look_result)
        self.alpha_remaining = self.total_alpha - cumulative_alpha
        
        # Update trial status
        if stopping_reason != StoppingReason.CONTINUE_TESTING:
            self.trial_stopped = True
            self.stopping_reason = stopping_reason
            
            logger.info(
                f"Sequential trial stopped at look {look_name}: {stopping_reason.value}"
            )
        else:
            self.current_look_index += 1
            logger.info(
                f"Look {look_name} completed: continue to next look "
                f"(α_remaining={self.alpha_remaining:.4f})"
            )
        
        return look_result
    
    def get_trial_status(self) -> Dict[str, Any]:
        """Get current trial status."""
        
        next_look = None
        if not self.trial_stopped and self.current_look_index < len(self.look_schedule):
            next_look = self.look_schedule[self.current_look_index]
        
        return {
            "trial_stopped": self.trial_stopped,
            "stopping_reason": self.stopping_reason.value if self.stopping_reason else None,
            "completed_looks": len(self.completed_looks),
            "total_looks": self.total_looks,
            "current_look_index": self.current_look_index,
            "next_look": next_look,
            "alpha_spent_total": sum(look.alpha_spent_incremental for look in self.completed_looks),
            "alpha_remaining": self.alpha_remaining,
            "look_results": [look.to_dict() for look in self.completed_looks]
        }


class SequentialTestOrchestrator:
    """
    Orchestrates complete sequential testing workflow.
    
    Coordinates power analysis, look scheduling, and comprehensive reporting.
    """
    
    def __init__(
        self,
        config: Dict[str, Any] = None
    ):
        self.config = config or {}
        
        # Extract configuration
        self.expected_effect_size = self.config.get('expected_effect_size', 0.015)  # 1.5pp
        self.detectable_effect_size = self.config.get('detectable_effect_size', 0.02)   # 2pp  
        self.power = self.config.get('power', 0.80)
        self.type_i_error = self.config.get('type_i_error', 0.05)
        self.episodes_per_day = self.config.get('episodes_per_day', 1300)
        
        # Look schedule from config or default
        self.look_schedule = self.config.get('look_schedule', [
            {"name": "A1", "hour": 12, "information_fraction": 0.25, "alpha_spent": 0.005},
            {"name": "A2", "hour": 24, "information_fraction": 0.50, "alpha_spent": 0.015},
            {"name": "B1", "hour": 36, "information_fraction": 0.75, "alpha_spent": 0.035},
            {"name": "B2", "hour": 48, "information_fraction": 1.00, "alpha_spent": 0.05}
        ])
        
        # Initialize components
        self.power_calculator = PowerAnalysisCalculator(
            baseline_episodes_per_day=self.episodes_per_day,
            target_power=self.power,
            type_i_error=self.type_i_error
        )
        
        self.test_manager = SequentialTestManager(
            total_alpha=self.type_i_error,
            spending_function=self.config.get('spending_function', 'obrien_fleming'),
            look_schedule=self.look_schedule
        )
        
        # Execution tracking
        self.start_time: Optional[float] = None
        self.orchestrator_log: List[Dict[str, Any]] = []
        
        logger.info(
            f"Sequential test orchestrator initialized: "
            f"expected_effect={self.expected_effect_size}, power={self.power}"
        )
    
    def start_sequential_testing(self) -> Dict[str, Any]:
        """Start sequential testing protocol."""
        
        self.start_time = time.time()
        
        # Conduct power analysis
        total_episodes = self.episodes_per_day * 2  # 48 hours = 2 days
        power_analysis = self.power_calculator.get_power_analysis_summary(
            self.expected_effect_size, total_episodes
        )
        
        start_result = {
            "start_time": self.start_time,
            "configuration": self.config,
            "power_analysis": power_analysis,
            "look_schedule": self.look_schedule,
            "sequential_testing_started": True
        }
        
        # Log start
        self.orchestrator_log.append({
            "timestamp": self.start_time,
            "event": "sequential_testing_started",
            "data": start_result
        })
        
        logger.info(
            f"Sequential testing started: power_adequate={power_analysis['power_analysis']['power_adequate']}, "
            f"sample_adequate={power_analysis['sample_size_analysis']['sample_size_adequate']}"
        )
        
        return start_result
    
    def conduct_scheduled_look(
        self,
        look_hour: int,
        episode_data: Dict[str, Any],
        performance_metrics: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Conduct a scheduled sequential testing look.
        
        Args:
            look_hour: Hour at which look is conducted
            episode_data: Episode data for analysis
            performance_metrics: Performance metrics for stopping decisions
            
        Returns:
            Look result with stopping decision
        """
        
        # Find matching look in schedule
        scheduled_look = None
        for look_config in self.look_schedule:
            if look_config["hour"] == look_hour:
                scheduled_look = look_config
                break
        
        if scheduled_look is None:
            raise ValueError(f"No look scheduled for hour {look_hour}")
        
        # Prepare look data
        look_data = {
            "effect_estimate": performance_metrics.get('effect_estimate', 0.0),
            "effect_variance": performance_metrics.get('effect_variance', 1.0),
            "n_episodes": len(episode_data.get('episodes', [])),
            "lcb_delta_u": performance_metrics.get('lcb_delta_u', 0.0),
            "struggle_buckets_status": performance_metrics.get('struggle_buckets_status', {}),
            "quality_gates_status": performance_metrics.get('quality_gates_status', {}),
            "current_power": performance_metrics.get('current_power', 0.5)
        }
        
        # Conduct look
        look_result = self.test_manager.conduct_look(look_data)
        
        # Get trial status
        trial_status = self.test_manager.get_trial_status()
        
        # Log look result
        log_entry = {
            "timestamp": time.time(),
            "event": "look_conducted",
            "look_name": look_result.look_name,
            "look_hour": look_hour,
            "stopping_decision": look_result.stopping_decision.value,
            "data": look_result.to_dict()
        }
        self.orchestrator_log.append(log_entry)
        
        result = {
            "look_result": look_result.to_dict(),
            "trial_status": trial_status,
            "log_entry": log_entry
        }
        
        logger.info(
            f"Look {look_result.look_name} conducted: "
            f"decision={look_result.stopping_decision.value}, "
            f"z={look_result.z_statistic:.3f}, "
            f"α_spent={look_result.alpha_spent_cumulative:.4f}"
        )
        
        return result
    
    def get_comprehensive_summary(self) -> Dict[str, Any]:
        """Get comprehensive sequential testing summary."""
        
        trial_status = self.test_manager.get_trial_status()
        
        # Power analysis summary
        total_episodes = self.episodes_per_day * 2
        power_analysis = self.power_calculator.get_power_analysis_summary(
            self.expected_effect_size, total_episodes
        )
        
        # Execution summary
        elapsed_time = (time.time() - self.start_time) / 3600 if self.start_time else 0
        
        return {
            "execution_summary": {
                "start_time": self.start_time,
                "elapsed_hours": elapsed_time,
                "total_log_entries": len(self.orchestrator_log)
            },
            "trial_status": trial_status,
            "power_analysis": power_analysis,
            "configuration": self.config,
            "orchestrator_log": self.orchestrator_log[-5:],  # Recent entries
            "recommendation": self._generate_final_recommendation(trial_status, power_analysis)
        }
    
    def _generate_final_recommendation(
        self,
        trial_status: Dict[str, Any],
        power_analysis: Dict[str, Any]
    ) -> Dict[str, str]:
        """Generate final recommendation based on trial results."""
        
        if not trial_status["trial_stopped"]:
            return {
                "status": "ongoing",
                "recommendation": "Continue sequential testing according to schedule"
            }
        
        stopping_reason = trial_status["stopping_reason"]
        
        if stopping_reason == "efficacy_success":
            return {
                "status": "success",
                "recommendation": "Proceed with epsilon=0.20 promotion - efficacy demonstrated"
            }
        elif stopping_reason == "safety_violation":
            return {
                "status": "safety_stop",
                "recommendation": "Halt epsilon advancement - safety violations detected"
            }
        elif stopping_reason == "futility_failure":
            return {
                "status": "futility_stop",
                "recommendation": "Consider alternative approaches - futility boundary crossed"
            }
        else:
            return {
                "status": "completed",
                "recommendation": "Review final analysis results for promotion decision"
            }
    
    def export_sequential_analysis_log(self, output_dir: str) -> Dict[str, str]:
        """Export sequential analysis logs."""
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Export comprehensive summary
        summary_path = output_path / "sequential_testing_summary.json"
        with open(summary_path, 'w') as f:
            json.dump(self.get_comprehensive_summary(), f, indent=2)
        
        # Export detailed orchestrator log
        log_path = output_path / "sequential_testing_log.json"
        with open(log_path, 'w') as f:
            json.dump(self.orchestrator_log, f, indent=2)
        
        return {
            "summary": str(summary_path),
            "detailed_log": str(log_path)
        }


# Example usage and testing
def create_sequential_test_orchestrator(config: Dict[str, Any] = None) -> SequentialTestOrchestrator:
    """Create sequential test orchestrator with configuration."""
    
    default_config = {
        "expected_effect_size": 0.015,  # 1.5pp absolute ΔU
        "detectable_effect_size": 0.02,  # 2pp absolute ΔU
        "power": 0.80,
        "type_i_error": 0.05,
        "episodes_per_day": 1300,
        "spending_function": "obrien_fleming",
        "look_schedule": [
            {"name": "A1", "hour": 12, "information_fraction": 0.25},
            {"name": "A2", "hour": 24, "information_fraction": 0.50}, 
            {"name": "B1", "hour": 36, "information_fraction": 0.75},
            {"name": "B2", "hour": 48, "information_fraction": 1.00}
        ]
    }
    
    if config:
        default_config.update(config)
    
    return SequentialTestOrchestrator(default_config)


def demo_sequential_testing():
    """Demo sequential testing with mock data progression."""
    
    # Create orchestrator
    orchestrator = create_sequential_test_orchestrator()
    
    # Start sequential testing
    start_result = orchestrator.start_sequential_testing()
    print(f"Sequential testing started: {start_result['sequential_testing_started']}")
    
    # Mock progressive improvement in effect size
    base_effect = 0.010  # Start below target
    
    for look_hour in [12, 24, 36, 48]:
        # Progressive effect size improvement
        effect_estimate = base_effect + (look_hour / 48) * 0.008  # Improve to ~1.8% by end
        
        episode_data = {"episodes": [f"ep_{i}" for i in range(look_hour * 27)]}  # ~27 per hour
        
        performance_metrics = {
            "effect_estimate": effect_estimate,
            "effect_variance": 0.001,  # Standard variance
            "lcb_delta_u": effect_estimate - 1.96 * np.sqrt(0.001),  # 95% CI lower bound
            "struggle_buckets_status": {
                "phi_simple": True,
                "phi_medium": True, 
                "phi_complex": look_hour >= 24,  # Improvement over time
                "psi_baseline": True,
                "psi_variant": True
            },
            "quality_gates_status": {
                "dominance_violations": True,
                "budget_violations": True,
                "ir_validity": True,
                "success_rate": True,
                "calibration_ece": True
            },
            "current_power": 0.75 + (look_hour / 48) * 0.15  # Improving power
        }
        
        # Conduct look
        look_result = orchestrator.conduct_scheduled_look(
            look_hour, episode_data, performance_metrics
        )
        
        decision = look_result["look_result"]["stopping_decision"]
        print(f"Look at {look_hour}h: decision={decision}, effect={effect_estimate:.4f}")
        
        # Check if trial stopped
        if look_result["trial_status"]["trial_stopped"]:
            print(f"Trial stopped: {look_result['trial_status']['stopping_reason']}")
            break
    
    # Get final summary
    summary = orchestrator.get_comprehensive_summary()
    print(f"Final recommendation: {summary['recommendation']}")
    
    return orchestrator


if __name__ == "__main__":
    # Run demo
    demo_orchestrator = demo_sequential_testing()