"""
Priority Management for Replay Buffer

Implements priority calculation, sampling strategies, and decay mechanisms
for the prioritized replay system. Manages the complex priority dynamics
needed for effective policy distillation.
"""

import time
import math
import logging
from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Tuple
from collections import defaultdict, deque

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class PriorityConfig:
    """Configuration for priority calculation and sampling"""
    
    # Priority calculation weights
    alpha: float = 0.1           # Entropy change weight {0.1, 0.3}
    gamma: float = 0.01          # Cost magnitude weight {0.01, 0.05}
    
    # Sampling parameters
    tau: float = 0.5             # Temperature parameter {0.5, 0.9}
    min_priority: float = 1e-6   # Minimum priority to avoid zero probability
    
    # Decay parameters
    decay_rate: float = 0.99     # Priority decay rate per time unit
    decay_interval: float = 3600 # Decay interval in seconds (1 hour)
    
    # Advanced priority features
    recency_bonus: float = 0.1   # Bonus for recent experiences
    diversity_bonus: float = 0.05 # Bonus for undersampled game types
    
    # Normalization
    normalize_priorities: bool = True
    priority_clipping: float = 10.0  # Maximum priority value


class PriorityTracker:
    """Tracks priority statistics and dynamics over time"""
    
    def __init__(self, window_size: int = 10000):
        self.window_size = window_size
        
        # Priority history
        self.priority_history: deque = deque(maxlen=window_size)
        self.td_error_history: deque = deque(maxlen=window_size)
        self.entropy_history: deque = deque(maxlen=window_size)
        self.cost_history: deque = deque(maxlen=window_size)
        
        # Sampling statistics
        self.sample_counts_by_priority: Dict[float, int] = defaultdict(int)
        self.sample_efficiency: deque = deque(maxlen=1000)
        
    def record_priority(self, priority: float, td_error: float, 
                       entropy_change: float, cost_magnitude: float) -> None:
        """Record priority calculation components"""
        self.priority_history.append(priority)
        self.td_error_history.append(td_error)
        self.entropy_history.append(entropy_change)
        self.cost_history.append(cost_magnitude)
    
    def record_sample_efficiency(self, efficiency: float) -> None:
        """Record sampling efficiency metric"""
        self.sample_efficiency.append(efficiency)
    
    def get_priority_statistics(self) -> Dict[str, float]:
        """Get comprehensive priority statistics"""
        if not self.priority_history:
            return {}
        
        priorities = list(self.priority_history)
        td_errors = list(self.td_error_history)
        entropies = list(self.entropy_history)
        costs = list(self.cost_history)
        
        return {
            'avg_priority': np.mean(priorities),
            'std_priority': np.std(priorities),
            'min_priority': np.min(priorities),
            'max_priority': np.max(priorities),
            'median_priority': np.median(priorities),
            
            'avg_td_error': np.mean(td_errors),
            'std_td_error': np.std(td_errors),
            
            'avg_entropy_change': np.mean(entropies),
            'std_entropy_change': np.std(entropies),
            
            'avg_cost_magnitude': np.mean(costs),
            'std_cost_magnitude': np.std(costs),
            
            'avg_sampling_efficiency': np.mean(self.sample_efficiency) if self.sample_efficiency else 0.0
        }


class PriorityManager:
    """
    Manages priority calculation, sampling, and decay for replay buffer
    
    Implements the core priority formula: p = |δ| + α*ΔH + γ*|Δcost|
    with additional features like recency bonuses and diversity incentives.
    """
    
    def __init__(self, config: PriorityConfig):
        self.config = config
        self.tracker = PriorityTracker()
        
        # Sampling statistics
        self.game_sample_counts: Dict[str, int] = defaultdict(int)
        self.total_samples = 0
        
        # Dynamic adjustment
        self.priority_scale_factor = 1.0
        self.last_decay_time = time.time()
        
        logger.info(f"PriorityManager initialized with α={config.alpha}, γ={config.gamma}, τ={config.tau}")
    
    def compute_priority(self, td_error: float, entropy_change: float, 
                        cost_magnitude: float, experience_age: float = 0.0,
                        game_type: str = "", is_recent: bool = False) -> float:
        """
        Compute priority using the full formula with bonuses
        
        Priority = |δ| + α*ΔH + γ*|Δcost| + recency_bonus + diversity_bonus
        
        Args:
            td_error: Temporal difference error magnitude
            entropy_change: Change in entropy (ΔH)
            cost_magnitude: Total cost magnitude (|Δcost|)
            experience_age: Age of experience in seconds
            game_type: Type of cognitive game
            is_recent: Whether this is a recent experience
            
        Returns:
            Priority value for sampling
        """
        
        # Core priority calculation
        base_priority = abs(td_error) + self.config.alpha * entropy_change + self.config.gamma * cost_magnitude
        
        # Recency bonus (decays with age)
        recency_bonus = 0.0
        if is_recent and experience_age < 3600:  # Within last hour
            age_factor = math.exp(-experience_age / 1800)  # Decay over 30 minutes
            recency_bonus = self.config.recency_bonus * age_factor
        
        # Diversity bonus (for undersampled game types)
        diversity_bonus = 0.0
        if game_type:
            total_game_samples = sum(self.game_sample_counts.values())
            if total_game_samples > 0:
                game_sample_rate = self.game_sample_counts[game_type] / total_game_samples
                expected_rate = 1.0 / len(self.game_sample_counts)  # Uniform expectation
                
                if game_sample_rate < expected_rate:
                    # Boost undersampled games
                    diversity_bonus = self.config.diversity_bonus * (expected_rate - game_sample_rate)
        
        # Combined priority
        total_priority = base_priority + recency_bonus + diversity_bonus
        
        # Apply scale factor
        total_priority *= self.priority_scale_factor
        
        # Clipping
        total_priority = min(total_priority, self.config.priority_clipping)
        
        # Ensure minimum priority
        total_priority = max(total_priority, self.config.min_priority)
        
        # Record for statistics
        self.tracker.record_priority(total_priority, td_error, entropy_change, cost_magnitude)
        
        return total_priority
    
    def compute_sampling_weight(self, priority: float, tau: Optional[float] = None) -> float:
        """
        Compute sampling weight from priority
        
        Weight = priority^τ where τ controls exploration/exploitation balance
        - τ = 0: uniform sampling
        - τ = 1: fully prioritized sampling  
        - τ ∈ (0,1): balanced sampling
        """
        if tau is None:
            tau = self.config.tau
        
        weight = priority ** tau
        
        # Numerical stability
        if weight <= 0:
            weight = self.config.min_priority ** tau
        
        return weight
    
    def normalize_priorities(self, priorities: List[float]) -> List[float]:
        """Normalize priorities to valid probability distribution"""
        if not priorities or not self.config.normalize_priorities:
            return priorities
        
        # Convert to numpy for efficiency
        p_array = np.array(priorities)
        
        # Remove zeros and negative values
        p_array = np.maximum(p_array, self.config.min_priority)
        
        # Normalize to sum to 1
        total = np.sum(p_array)
        if total > 0:
            normalized = p_array / total
        else:
            # Uniform distribution if all zeros
            normalized = np.ones_like(p_array) / len(p_array)
        
        return normalized.tolist()
    
    def apply_decay(self, current_priority: float, experience_age: float) -> float:
        """Apply time-based decay to priority"""
        
        # Exponential decay based on age
        decay_intervals = experience_age / self.config.decay_interval
        decay_factor = self.config.decay_rate ** decay_intervals
        
        decayed_priority = current_priority * decay_factor
        
        # Ensure minimum priority
        return max(decayed_priority, self.config.min_priority)
    
    def record_samples(self, sampled_experiences: List[Any]) -> None:
        """Record sampling statistics for analysis"""
        self.total_samples += len(sampled_experiences)
        
        # Update game sample counts
        for exp in sampled_experiences:
            if hasattr(exp, 'game_type'):
                self.game_sample_counts[exp.game_type] += 1
        
        # Compute sampling efficiency
        if len(sampled_experiences) > 1:
            priorities = [exp.priority for exp in sampled_experiences if hasattr(exp, 'priority')]
            if priorities:
                priority_variance = np.var(priorities)
                efficiency = priority_variance / (np.mean(priorities) + 1e-6)
                self.tracker.record_sample_efficiency(efficiency)
    
    def adjust_scale_factor(self, target_avg_priority: float = 1.0) -> None:
        """Dynamically adjust priority scale factor to maintain target average"""
        
        stats = self.tracker.get_priority_statistics()
        current_avg = stats.get('avg_priority', 1.0)
        
        if current_avg > 0:
            adjustment_ratio = target_avg_priority / current_avg
            
            # Gradual adjustment to avoid instability
            self.priority_scale_factor *= (1.0 + 0.1 * (adjustment_ratio - 1.0))
            
            # Bounds checking
            self.priority_scale_factor = max(0.1, min(10.0, self.priority_scale_factor))
            
            logger.debug(f"Priority scale factor adjusted to {self.priority_scale_factor:.3f}")
    
    def get_optimal_tau(self, performance_history: List[float]) -> float:
        """
        Determine optimal temperature parameter based on performance
        
        Args:
            performance_history: List of recent performance metrics
            
        Returns:
            Recommended tau value
        """
        if len(performance_history) < 10:
            return self.config.tau
        
        # Analyze performance variance
        performance_var = np.var(performance_history)
        performance_mean = np.mean(performance_history)
        
        # If performance is too variable, increase exploration (lower tau)
        # If performance is stable but low, increase exploitation (higher tau)
        
        cv = performance_var / (performance_mean + 1e-6)  # Coefficient of variation
        
        if cv > 0.3:  # High variance, need more exploration
            optimal_tau = max(0.3, self.config.tau - 0.1)
        elif cv < 0.1 and performance_mean > 0:  # Stable performance, can exploit more
            optimal_tau = min(0.9, self.config.tau + 0.1)
        else:
            optimal_tau = self.config.tau
        
        logger.info(f"Optimal tau calculated: {optimal_tau} (current: {self.config.tau}, cv: {cv:.3f})")
        return optimal_tau
    
    def compute_importance_weights(self, sampled_priorities: List[float],
                                 total_experiences: int) -> List[float]:
        """
        Compute importance sampling weights for bias correction
        
        Weight_i = (N * P_i)^(-β) where β anneals from 0 to 1
        """
        if not sampled_priorities:
            return []
        
        # Convert to sampling probabilities
        total_priority = sum(sampled_priorities)
        probabilities = [p / total_priority for p in sampled_priorities]
        
        # Compute importance weights
        weights = []
        for prob in probabilities:
            weight = (total_experiences * prob) ** (-self.config.tau)
            weights.append(weight)
        
        # Normalize weights (max weight = 1 for stability)
        max_weight = max(weights)
        if max_weight > 0:
            weights = [w / max_weight for w in weights]
        
        return weights
    
    def get_priority_distribution_analysis(self) -> Dict[str, Any]:
        """Analyze current priority distribution for debugging"""
        
        if not self.tracker.priority_history:
            return {}
        
        priorities = list(self.tracker.priority_history)
        
        # Compute percentiles
        percentiles = [10, 25, 50, 75, 90, 95, 99]
        priority_percentiles = {
            f'p{p}': np.percentile(priorities, p) for p in percentiles
        }
        
        # Compute entropy of priority distribution
        # Bin priorities for entropy calculation
        hist, _ = np.histogram(priorities, bins=50)
        hist_normalized = hist / np.sum(hist)
        priority_entropy = -np.sum(hist_normalized * np.log2(hist_normalized + 1e-10))
        
        # Game diversity analysis
        game_diversity = 0.0
        if self.game_sample_counts:
            total_samples = sum(self.game_sample_counts.values())
            game_probs = [count / total_samples for count in self.game_sample_counts.values()]
            game_diversity = -sum(p * np.log2(p) for p in game_probs if p > 0)
        
        return {
            'priority_percentiles': priority_percentiles,
            'priority_entropy': priority_entropy,
            'game_diversity': game_diversity,
            'priority_scale_factor': self.priority_scale_factor,
            'game_sample_distribution': dict(self.game_sample_counts),
            'total_samples_recorded': self.total_samples
        }
    
    def reset_statistics(self) -> None:
        """Reset all statistics and counters"""
        self.tracker = PriorityTracker()
        self.game_sample_counts.clear()
        self.total_samples = 0
        self.priority_scale_factor = 1.0
        
        logger.info("Priority manager statistics reset")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get comprehensive priority management statistics"""
        base_stats = self.tracker.get_priority_statistics()
        distribution_stats = self.get_priority_distribution_analysis()
        
        return {
            **base_stats,
            **distribution_stats,
            'config': {
                'alpha': self.config.alpha,
                'gamma': self.config.gamma,
                'tau': self.config.tau,
                'decay_rate': self.config.decay_rate,
                'recency_bonus': self.config.recency_bonus,
                'diversity_bonus': self.config.diversity_bonus
            }
        }