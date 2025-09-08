"""
ARC Transfer Evaluation System

Evaluates transfer from new domains (Graph-Go PD, Dist-Est, GraphOpt) to ARC tasks.
Critical for Stage 1+ promotion gates: must show ΔU LCB > 0 for ARC transfer.

From TODO.md:
- "ARC relevance check: Compute transfer uplift to ARC curated+OOD (GGV LCB>0)"
- "Show ΔU transfer to ARC decoy rejection and VOI quality (CUPED)"
- "Evaluate transfer to ARC 'composition' families (GGV LCB>0)"

Uses CUPED variance reduction and Lower Confidence Bound (LCB) for robust evaluation.
"""

import numpy as np
import logging
from typing import Dict, List, Tuple, Optional, NamedTuple
from dataclasses import dataclass, field
from collections import defaultdict
from enum import Enum
import time
import json
from pathlib import Path
import scipy.stats as stats
from sklearn.linear_model import LinearRegression


class ARCFamily(Enum):
    """ARC task families relevant for different domain transfers"""
    CURATED = "arc_curated"           # High-quality curated tasks
    OOD = "arc_ood"                   # Out-of-distribution tasks  
    COMPOSITION = "arc_composition"    # GraphOpt-relevant composition tasks
    SEGMENTATION = "arc_segmentation"  # Graph-Go PD spatial reasoning tasks
    DECOY_REJECTION = "arc_decoy"     # Dist-Est calibration tasks
    PATTERN_MATCHING = "arc_pattern"   # General pattern recognition


@dataclass
class TransferResult:
    """Individual transfer evaluation result"""
    domain_source: str                # e.g., "graph_go_pd"
    arc_family: ARCFamily
    baseline_performance: float       # Performance without domain training
    transfer_performance: float      # Performance with domain training
    delta_u: float                   # Transfer uplift (transfer - baseline)
    delta_u_lcb: float              # Lower confidence bound for ΔU
    p_value: float                  # Statistical significance
    sample_size: int                # Number of evaluation samples
    
    # CUPED variance reduction
    cuped_delta_u: float            # CUPED-adjusted transfer uplift
    cuped_lcb: float               # CUPED-adjusted LCB
    variance_reduction: float       # CUPED variance reduction %
    
    # Additional metrics
    effect_size: float             # Cohen's d or similar
    confidence_interval: Tuple[float, float]  # 95% CI for ΔU


@dataclass
class ARCEvaluationConfig:
    """Configuration for ARC transfer evaluation"""
    
    # Sample sizes
    baseline_samples: int = 200      # Samples for baseline measurement
    transfer_samples: int = 200      # Samples for transfer measurement
    
    # Statistical parameters
    confidence_level: float = 0.95   # For confidence intervals
    lcb_alpha: float = 0.05         # LCB alpha (5% lower tail)
    min_effect_size: float = 0.1    # Minimum meaningful effect size
    
    # CUPED parameters
    enable_cuped: bool = True       # Use CUPED variance reduction
    cuped_covariates: List[str] = field(default_factory=lambda: [
        "task_difficulty", "episode_length", "prior_performance"
    ])
    
    # Domain-specific thresholds
    promotion_thresholds: Dict[str, float] = field(default_factory=lambda: {
        "graph_go_pd": 0.02,         # 2% minimum transfer for PD
        "dist_est": 0.015,           # 1.5% minimum for distribution estimation
        "graph_opt": 0.025,          # 2.5% minimum for graph optimization
        "poker": 0.01                # 1% minimum for poker (micro-dose)
    })


class CUPEDProcessor:
    """
    Controlled-experiment Using Pre-Experiment Data (CUPED) for variance reduction.
    
    Reduces variance in A/B testing by using pre-experiment covariates.
    Critical for detecting small transfer effects with statistical confidence.
    """
    
    def __init__(self, covariates: List[str]):
        self.covariates = covariates
        self.regression_model = None
        self.theta_fitted = False
        
    def fit_control_variate(self, pre_data: np.ndarray, outcomes: np.ndarray):
        """
        Fit control variate model: θ = argmin E[(Y - θ^T X)^2]
        
        Args:
            pre_data: [N, K] array of pre-experiment covariates
            outcomes: [N] array of experimental outcomes
        """
        
        self.regression_model = LinearRegression()
        self.regression_model.fit(pre_data, outcomes)
        self.theta_fitted = True
        
        logging.info(f"CUPED control variate fitted: R² = {self.regression_model.score(pre_data, outcomes):.4f}")
    
    def apply_cuped_adjustment(self, treatment_outcomes: np.ndarray, 
                              treatment_covariates: np.ndarray,
                              control_outcomes: np.ndarray,
                              control_covariates: np.ndarray) -> Tuple[float, float, float]:
        """
        Apply CUPED variance reduction to treatment effect estimation.
        
        Returns:
            cuped_delta: CUPED-adjusted treatment effect
            cuped_variance: CUPED-adjusted variance
            variance_reduction: Percentage variance reduction
        """
        
        if not self.theta_fitted:
            raise ValueError("Must fit control variate model first")
        
        # Compute control variate predictions
        treatment_pred = self.regression_model.predict(treatment_covariates)
        control_pred = self.regression_model.predict(control_covariates)
        
        # Compute CUPED-adjusted outcomes
        # Y_cuped = Y - θ^T(X - μ_X) where μ_X is mean of covariates
        covariate_mean = np.mean(np.vstack([treatment_covariates, control_covariates]), axis=0)
        
        treatment_adjustment = self.regression_model.predict(treatment_covariates - covariate_mean)
        control_adjustment = self.regression_model.predict(control_covariates - covariate_mean)
        
        treatment_cuped = treatment_outcomes - treatment_adjustment
        control_cuped = control_outcomes - control_adjustment
        
        # Compute CUPED treatment effect and variance
        cuped_delta = np.mean(treatment_cuped) - np.mean(control_cuped)
        
        # Pooled variance for CUPED-adjusted outcomes
        pooled_var_cuped = (np.var(treatment_cuped, ddof=1) / len(treatment_cuped) + 
                           np.var(control_cuped, ddof=1) / len(control_cuped))
        
        # Original treatment effect variance (for comparison)
        pooled_var_original = (np.var(treatment_outcomes, ddof=1) / len(treatment_outcomes) + 
                              np.var(control_outcomes, ddof=1) / len(control_outcomes))
        
        # Variance reduction percentage
        variance_reduction = max(0, (pooled_var_original - pooled_var_cuped) / pooled_var_original * 100)
        
        return cuped_delta, pooled_var_cuped, variance_reduction


class ARCTransferEvaluator:
    """
    Main ARC transfer evaluation system.
    
    Evaluates transfer from new domains to ARC families using robust statistical methods
    with CUPED variance reduction and LCB-based promotion gates.
    """
    
    def __init__(self, config: ARCEvaluationConfig):
        self.config = config
        self.cuped_processor = CUPEDProcessor(config.cuped_covariates) if config.enable_cuped else None
        
        # Historical data for baseline comparison
        self.baseline_data: Dict[ARCFamily, List[float]] = defaultdict(list)
        self.transfer_results: Dict[str, List[TransferResult]] = defaultdict(list)
        
        logging.info("ARCTransferEvaluator initialized with CUPED variance reduction")
    
    def load_baseline_performance(self, arc_family: ARCFamily, performance_data: List[float]):
        """Load historical baseline performance for an ARC family"""
        self.baseline_data[arc_family].extend(performance_data)
        logging.info(f"Loaded {len(performance_data)} baseline samples for {arc_family.value}")
    
    def evaluate_domain_transfer(self, domain_name: str, arc_family: ARCFamily,
                                 baseline_scores: List[float],
                                 transfer_scores: List[float],
                                 baseline_covariates: Optional[np.ndarray] = None,
                                 transfer_covariates: Optional[np.ndarray] = None) -> TransferResult:
        """
        Evaluate transfer from a domain to an ARC family.
        
        Args:
            domain_name: Name of source domain (e.g., "graph_go_pd")
            arc_family: Target ARC family
            baseline_scores: Performance scores without domain training
            transfer_scores: Performance scores with domain training  
            baseline_covariates: Pre-experiment covariates for baseline [N, K]
            transfer_covariates: Pre-experiment covariates for transfer [N, K]
            
        Returns:
            TransferResult with statistical analysis
        """
        
        baseline_scores = np.array(baseline_scores)
        transfer_scores = np.array(transfer_scores)
        
        # Basic transfer metrics
        baseline_mean = np.mean(baseline_scores)
        transfer_mean = np.mean(transfer_scores)
        delta_u = transfer_mean - baseline_mean
        
        # Statistical test (Welch's t-test for unequal variances)
        t_stat, p_value = stats.ttest_ind(transfer_scores, baseline_scores, equal_var=False)
        
        # Effect size (Cohen's d)
        pooled_std = np.sqrt(((len(transfer_scores) - 1) * np.var(transfer_scores, ddof=1) + 
                             (len(baseline_scores) - 1) * np.var(baseline_scores, ddof=1)) / 
                            (len(transfer_scores) + len(baseline_scores) - 2))
        effect_size = delta_u / pooled_std if pooled_std > 0 else 0.0
        
        # Confidence interval for ΔU
        se_delta = np.sqrt(np.var(transfer_scores, ddof=1) / len(transfer_scores) + 
                          np.var(baseline_scores, ddof=1) / len(baseline_scores))
        
        t_critical = stats.t.ppf(1 - (1 - self.config.confidence_level) / 2, 
                                len(transfer_scores) + len(baseline_scores) - 2)
        
        ci_lower = delta_u - t_critical * se_delta
        ci_upper = delta_u + t_critical * se_delta
        
        # Lower confidence bound (LCB) for promotion decision
        lcb_quantile = self.config.lcb_alpha
        delta_u_lcb = delta_u - stats.t.ppf(1 - lcb_quantile, len(transfer_scores) + len(baseline_scores) - 2) * se_delta
        
        # CUPED adjustment if enabled and covariates provided
        cuped_delta_u = delta_u
        cuped_lcb = delta_u_lcb
        variance_reduction = 0.0
        
        if (self.config.enable_cuped and baseline_covariates is not None and 
            transfer_covariates is not None):
            
            try:
                # Fit control variate on combined data
                all_scores = np.concatenate([baseline_scores, transfer_scores])
                all_covariates = np.vstack([baseline_covariates, transfer_covariates])
                
                self.cuped_processor.fit_control_variate(all_covariates, all_scores)
                
                # Apply CUPED adjustment
                cuped_delta_u, cuped_variance, variance_reduction = self.cuped_processor.apply_cuped_adjustment(
                    transfer_scores, transfer_covariates,
                    baseline_scores, baseline_covariates
                )
                
                # CUPED-adjusted LCB
                cuped_se = np.sqrt(cuped_variance)
                cuped_lcb = cuped_delta_u - stats.t.ppf(1 - lcb_quantile, 
                                                       len(transfer_scores) + len(baseline_scores) - 2) * cuped_se
                
                logging.info(f"CUPED applied: ΔU {delta_u:.4f} → {cuped_delta_u:.4f}, "
                           f"variance reduction {variance_reduction:.1f}%")
                
            except Exception as e:
                logging.warning(f"CUPED adjustment failed: {e}, using standard metrics")
        
        # Create result
        result = TransferResult(
            domain_source=domain_name,
            arc_family=arc_family,
            baseline_performance=baseline_mean,
            transfer_performance=transfer_mean,
            delta_u=delta_u,
            delta_u_lcb=delta_u_lcb,
            p_value=p_value,
            sample_size=len(baseline_scores) + len(transfer_scores),
            cuped_delta_u=cuped_delta_u,
            cuped_lcb=cuped_lcb,
            variance_reduction=variance_reduction,
            effect_size=effect_size,
            confidence_interval=(ci_lower, ci_upper)
        )
        
        # Store result
        self.transfer_results[domain_name].append(result)
        
        logging.info(f"Transfer evaluation: {domain_name} → {arc_family.value}")
        logging.info(f"  ΔU: {delta_u:.4f} (LCB: {delta_u_lcb:.4f})")
        logging.info(f"  CUPED ΔU: {cuped_delta_u:.4f} (LCB: {cuped_lcb:.4f})")
        logging.info(f"  p-value: {p_value:.6f}, effect size: {effect_size:.3f}")
        
        return result
    
    def check_promotion_eligibility(self, domain_name: str) -> Dict[str, any]:
        """
        Check if a domain meets promotion criteria based on ARC transfer.
        
        Returns promotion decision with detailed rationale.
        """
        
        if domain_name not in self.transfer_results:
            return {
                "eligible": False,
                "reason": f"No transfer results available for {domain_name}",
                "results": []
            }
        
        results = self.transfer_results[domain_name]
        threshold = self.config.promotion_thresholds.get(domain_name, 0.02)
        
        # Check each ARC family transfer
        family_checks = []
        overall_eligible = True
        
        for result in results:
            # Use CUPED-adjusted metrics if available, otherwise standard
            lcb = result.cuped_lcb if result.variance_reduction > 0 else result.delta_u_lcb
            delta_u = result.cuped_delta_u if result.variance_reduction > 0 else result.delta_u
            
            family_eligible = lcb >= threshold
            overall_eligible = overall_eligible and family_eligible
            
            family_checks.append({
                "arc_family": result.arc_family.value,
                "delta_u": delta_u,
                "lcb": lcb,
                "threshold": threshold,
                "eligible": family_eligible,
                "p_value": result.p_value,
                "effect_size": result.effect_size,
                "sample_size": result.sample_size,
                "variance_reduction": result.variance_reduction
            })
        
        # Overall decision
        decision = {
            "eligible": overall_eligible,
            "domain": domain_name,
            "threshold": threshold,
            "family_results": family_checks,
            "summary": {
                "total_families": len(family_checks),
                "families_passing": sum(1 for f in family_checks if f["eligible"]),
                "avg_delta_u": np.mean([f["delta_u"] for f in family_checks]),
                "min_lcb": min([f["lcb"] for f in family_checks]),
                "avg_variance_reduction": np.mean([f["variance_reduction"] for f in family_checks])
            }
        }
        
        if overall_eligible:
            decision["reason"] = f"All ARC families meet LCB ≥ {threshold:.3f} threshold"
        else:
            failing_families = [f["arc_family"] for f in family_checks if not f["eligible"]]
            decision["reason"] = f"Families failing threshold: {failing_families}"
            decision["recommended_action"] = "Cap ε and tune parameters (κ_D/partner mix)"
        
        logging.info(f"Promotion check for {domain_name}: {'PASS' if overall_eligible else 'FAIL'}")
        logging.info(f"  {decision['summary']['families_passing']}/{decision['summary']['total_families']} families passing")
        logging.info(f"  Min LCB: {decision['summary']['min_lcb']:.4f}, Threshold: {threshold:.3f}")
        
        return decision
    
    def generate_transfer_matrix(self, domains: List[str]) -> Dict:
        """
        Generate comprehensive transfer matrix for all domains and ARC families.
        
        Critical for Stage 8 artifacts: "Transfer matrices (GGV/IV/TR)"
        """
        
        matrix = {}
        
        for domain in domains:
            if domain not in self.transfer_results:
                continue
                
            domain_results = {}
            
            for result in self.transfer_results[domain]:
                family_key = result.arc_family.value
                
                # Use CUPED metrics if available
                delta_u = result.cuped_delta_u if result.variance_reduction > 0 else result.delta_u
                lcb = result.cuped_lcb if result.variance_reduction > 0 else result.delta_u_lcb
                
                domain_results[family_key] = {
                    "delta_u": delta_u,
                    "lcb": lcb,
                    "p_value": result.p_value,
                    "effect_size": result.effect_size,
                    "baseline_performance": result.baseline_performance,
                    "transfer_performance": result.transfer_performance,
                    "variance_reduction": result.variance_reduction,
                    "sample_size": result.sample_size,
                    "confidence_interval": result.confidence_interval
                }
            
            matrix[domain] = domain_results
        
        # Add summary statistics
        matrix["summary"] = {
            "evaluation_timestamp": time.time(),
            "total_evaluations": sum(len(results) for results in self.transfer_results.values()),
            "avg_variance_reduction": np.mean([
                result.variance_reduction 
                for results in self.transfer_results.values() 
                for result in results
            ]) if self.transfer_results else 0.0
        }
        
        return matrix
    
    def save_results(self, filepath: str):
        """Save all transfer evaluation results to file"""
        
        # Convert results to serializable format
        serializable_results = {}
        
        for domain, results in self.transfer_results.items():
            serializable_results[domain] = []
            
            for result in results:
                result_dict = {
                    "domain_source": result.domain_source,
                    "arc_family": result.arc_family.value,
                    "baseline_performance": result.baseline_performance,
                    "transfer_performance": result.transfer_performance,
                    "delta_u": result.delta_u,
                    "delta_u_lcb": result.delta_u_lcb,
                    "p_value": result.p_value,
                    "sample_size": result.sample_size,
                    "cuped_delta_u": result.cuped_delta_u,
                    "cuped_lcb": result.cuped_lcb,
                    "variance_reduction": result.variance_reduction,
                    "effect_size": result.effect_size,
                    "confidence_interval": result.confidence_interval
                }
                serializable_results[domain].append(result_dict)
        
        # Save to file
        save_data = {
            "transfer_results": serializable_results,
            "config": {
                "baseline_samples": self.config.baseline_samples,
                "transfer_samples": self.config.transfer_samples,
                "confidence_level": self.config.confidence_level,
                "lcb_alpha": self.config.lcb_alpha,
                "promotion_thresholds": self.config.promotion_thresholds,
                "cuped_enabled": self.config.enable_cuped
            },
            "timestamp": time.time()
        }
        
        with open(filepath, 'w') as f:
            json.dump(save_data, f, indent=2)
        
        logging.info(f"Transfer evaluation results saved to {filepath}")


# Example usage and testing
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    print("🎯 ARC TRANSFER EVALUATION SYSTEM")
    print("=" * 50)
    
    # Initialize evaluator
    config = ARCEvaluationConfig(
        baseline_samples=200,
        transfer_samples=200,
        promotion_thresholds={
            "graph_go_pd": 0.02,
            "dist_est": 0.015,
            "graph_opt": 0.025
        }
    )
    
    evaluator = ARCTransferEvaluator(config)
    
    # Simulate transfer evaluation for Graph-Go PD
    print("\n📊 Simulating Graph-Go PD → ARC transfer evaluation")
    
    # Generate realistic baseline and transfer scores
    np.random.seed(42)
    
    # Simulate baseline ARC performance
    baseline_curated = np.random.normal(0.65, 0.15, 200)
    baseline_segmentation = np.random.normal(0.55, 0.12, 200)
    
    # Simulate transfer performance (with improvement)
    transfer_curated = np.random.normal(0.68, 0.14, 200)  # +3% improvement
    transfer_segmentation = np.random.normal(0.59, 0.11, 200)  # +4% improvement
    
    # Generate covariates for CUPED
    baseline_covariates = np.random.normal(0, 1, (200, 3))
    transfer_covariates = np.random.normal(0.1, 1, (200, 3))  # Slightly different distribution
    
    # Evaluate transfers
    result_curated = evaluator.evaluate_domain_transfer(
        "graph_go_pd", ARCFamily.CURATED,
        baseline_curated, transfer_curated,
        baseline_covariates, transfer_covariates
    )
    
    result_segmentation = evaluator.evaluate_domain_transfer(
        "graph_go_pd", ARCFamily.SEGMENTATION,
        baseline_segmentation, transfer_segmentation,
        baseline_covariates, transfer_covariates
    )
    
    # Check promotion eligibility
    print(f"\n🚦 Promotion eligibility check:")
    decision = evaluator.check_promotion_eligibility("graph_go_pd")
    
    print(f"Domain: {decision['domain']}")
    print(f"Eligible: {'✅ PASS' if decision['eligible'] else '❌ FAIL'}")
    print(f"Reason: {decision['reason']}")
    
    for family_result in decision["family_results"]:
        status = "✅" if family_result["eligible"] else "❌"
        print(f"  {status} {family_result['arc_family']}: "
              f"ΔU={family_result['delta_u']:.4f}, "
              f"LCB={family_result['lcb']:.4f}")
    
    # Generate transfer matrix
    print(f"\n📈 Transfer matrix:")
    matrix = evaluator.generate_transfer_matrix(["graph_go_pd"])
    
    for domain, families in matrix.items():
        if domain != "summary":
            print(f"{domain}:")
            for family, metrics in families.items():
                print(f"  {family}: ΔU={metrics['delta_u']:.4f}, "
                      f"LCB={metrics['lcb']:.4f}, "
                      f"p={metrics['p_value']:.4f}")
    
    print(f"\n🎉 ARC transfer evaluation system ready for Stage-1 promotion gates!")