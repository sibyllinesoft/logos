"""
Replay Buffer Implementation

Implements the core replay buffer with prioritized sampling, cross-game
reservoir sampling, and efficient memory management for policy distillation.
"""

import time
import random
import logging
import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple, Iterator
from collections import defaultdict, deque

from lrm.ir.types import Action
from .priority import PriorityManager, PriorityConfig


logger = logging.getLogger(__name__)


@dataclass
class Experience:
    """Single experience tuple for replay buffer"""
    
    # Core MCTS experience data
    state: Any                    # Game state
    action: Action                # Action taken
    next_state: Any              # Resulting state
    reward: float                # Immediate reward
    done: bool                   # Terminal state flag
    
    # VOI-specific data
    entropy_change: float        # ΔH for priority calculation
    cost_magnitude: float        # |Δcost| for priority calculation
    td_error: float             # |δ| temporal difference error
    
    # Search tree context
    visit_count: int            # Number of times state was visited
    utility_estimate: float     # Final utility estimate from MCTS
    depth: int                  # Depth in search tree
    
    # Metadata
    game_type: str              # Which cognitive game this came from
    search_iteration: int       # Which search iteration generated this
    timestamp: float = field(default_factory=time.time)
    
    # Priority and sampling
    priority: float = 0.0       # Current priority for sampling
    times_sampled: int = 0      # How many times this experience was sampled
    last_sampled: float = 0.0   # When this was last sampled
    
    def compute_priority(self, alpha: float = 0.1, gamma: float = 0.01) -> float:
        """
        Compute priority: p = |δ| + α*ΔH + γ*|Δcost|
        
        Args:
            alpha: Entropy change weight
            gamma: Cost magnitude weight
            
        Returns:
            Priority value for sampling
        """
        priority = abs(self.td_error) + alpha * self.entropy_change + gamma * self.cost_magnitude
        
        # Ensure minimum priority to avoid zero probability
        return max(priority, 1e-6)
    
    def get_sampling_weight(self, tau: float = 0.5) -> float:
        """
        Get sampling weight: w = p^τ
        
        Args:
            tau: Temperature parameter {0.5, 0.9}
            
        Returns:
            Sampling weight
        """
        return self.priority ** tau
    
    def update_priority(self, new_td_error: float, alpha: float = 0.1, gamma: float = 0.01) -> None:
        """Update priority with new TD error"""
        self.td_error = new_td_error
        self.priority = self.compute_priority(alpha, gamma)
    
    def age_in_seconds(self) -> float:
        """Get age of experience in seconds"""
        return time.time() - self.timestamp


@dataclass
class BufferStats:
    """Statistics for replay buffer analysis"""
    total_experiences: int = 0
    total_samples: int = 0
    avg_priority: float = 0.0
    priority_std: float = 0.0
    
    # Per-game statistics
    experiences_by_game: Dict[str, int] = field(default_factory=dict)
    avg_age_by_game: Dict[str, float] = field(default_factory=dict)
    
    # Sampling statistics
    sample_diversity: float = 0.0  # Entropy of game type sampling
    priority_concentration: float = 0.0  # How concentrated priorities are
    
    # Memory statistics
    buffer_utilization: float = 0.0
    oldest_experience_age: float = 0.0
    newest_experience_age: float = 0.0


class ReplayBuffer:
    """
    Prioritized replay buffer with cross-game reservoir sampling
    
    Features:
    - Priority-based sampling with configurable temperature
    - Cross-game diversity maintenance via reservoir sampling
    - Automatic decay of old experiences
    - Memory-efficient circular buffer structure
    - Comprehensive statistics tracking
    """
    
    def __init__(self, 
                 capacity: int = 100000,
                 priority_config: Optional[PriorityConfig] = None,
                 enable_reservoir: bool = True,
                 reservoir_ratio: float = 0.2,
                 decay_rate: float = 0.99):
        
        self.capacity = capacity
        self.priority_manager = PriorityManager(priority_config or PriorityConfig())
        self.enable_reservoir = enable_reservoir
        self.reservoir_ratio = reservoir_ratio
        self.decay_rate = decay_rate
        
        # Storage
        self.experiences: deque = deque(maxlen=capacity)
        self.priority_indices = {}  # Maps experience id to priority index
        
        # Reservoir sampling for cross-game diversity
        if enable_reservoir:
            self.reservoir_size = int(capacity * reservoir_ratio)
            self.reservoir: deque = deque(maxlen=self.reservoir_size)
            self.reservoir_count_by_game = defaultdict(int)
        
        # Statistics
        self.total_added = 0
        self.total_sampled = 0
        self.priority_updates = 0
        
        # Indexing for efficient sampling
        self._rebuild_indices()
        
        logger.info(f"ReplayBuffer initialized with capacity={capacity}, reservoir={'enabled' if enable_reservoir else 'disabled'}")
    
    def add(self, experience: Experience) -> None:
        """Add experience to buffer with priority computation"""
        
        # Compute initial priority
        experience.priority = experience.compute_priority(
            alpha=self.priority_manager.config.alpha,
            gamma=self.priority_manager.config.gamma
        )
        
        # Add to main buffer
        if len(self.experiences) >= self.capacity:
            # Remove oldest if at capacity
            removed = self.experiences.popleft()
            self._remove_from_indices(removed)
        
        self.experiences.append(experience)
        self.total_added += 1
        
        # Add to reservoir if enabled
        if self.enable_reservoir:
            self._reservoir_add(experience)
        
        # Update indices
        self._add_to_indices(experience)
        
        # Periodic decay
        if self.total_added % 1000 == 0:
            self._apply_priority_decay()
    
    def sample(self, batch_size: int, tau: float = None) -> List[Experience]:
        """
        Sample batch of experiences using priority-based sampling
        
        Args:
            batch_size: Number of experiences to sample
            tau: Temperature parameter for sampling (uses config default if None)
            
        Returns:
            List of sampled experiences
        """
        if not self.experiences:
            return []
        
        if tau is None:
            tau = self.priority_manager.config.tau
        
        batch_size = min(batch_size, len(self.experiences))
        
        # Compute sampling weights
        weights = []
        experiences = list(self.experiences)
        
        for exp in experiences:
            weight = exp.get_sampling_weight(tau)
            weights.append(weight)
        
        # Normalize weights
        total_weight = sum(weights)
        if total_weight > 0:
            probabilities = [w / total_weight for w in weights]
        else:
            # Uniform sampling if all weights are zero
            probabilities = [1.0 / len(weights)] * len(weights)
        
        # Sample with replacement based on priorities
        sampled_indices = np.random.choice(
            len(experiences), 
            size=batch_size, 
            p=probabilities, 
            replace=True
        )
        
        sampled_experiences = []
        current_time = time.time()
        
        for idx in sampled_indices:
            exp = experiences[idx]
            exp.times_sampled += 1
            exp.last_sampled = current_time
            sampled_experiences.append(exp)
        
        self.total_sampled += batch_size
        
        # Update sampling statistics
        self.priority_manager.record_samples([experiences[i] for i in sampled_indices])
        
        return sampled_experiences
    
    def sample_balanced(self, batch_size: int, games: List[str] = None) -> List[Experience]:
        """
        Sample balanced batch across game types
        
        Args:
            batch_size: Total batch size
            games: Specific games to sample from (all games if None)
            
        Returns:
            Balanced batch of experiences
        """
        if not self.experiences:
            return []
        
        # Group experiences by game
        experiences_by_game = defaultdict(list)
        for exp in self.experiences:
            if games is None or exp.game_type in games:
                experiences_by_game[exp.game_type].append(exp)
        
        if not experiences_by_game:
            return []
        
        # Calculate samples per game
        game_types = list(experiences_by_game.keys())
        samples_per_game = batch_size // len(game_types)
        remainder = batch_size % len(game_types)
        
        sampled_experiences = []
        
        for i, game_type in enumerate(game_types):
            game_experiences = experiences_by_game[game_type]
            if not game_experiences:
                continue
            
            # Add extra sample to first few games for remainder
            game_batch_size = samples_per_game + (1 if i < remainder else 0)
            game_batch_size = min(game_batch_size, len(game_experiences))
            
            # Sample from this game using priorities
            game_batch = self._sample_from_list(game_experiences, game_batch_size)
            sampled_experiences.extend(game_batch)
        
        return sampled_experiences
    
    def _sample_from_list(self, experiences: List[Experience], batch_size: int) -> List[Experience]:
        """Sample from a specific list of experiences using priorities"""
        if batch_size >= len(experiences):
            return experiences.copy()
        
        # Compute weights
        weights = [exp.get_sampling_weight(self.priority_manager.config.tau) for exp in experiences]
        total_weight = sum(weights)
        
        if total_weight > 0:
            probabilities = [w / total_weight for w in weights]
        else:
            probabilities = [1.0 / len(weights)] * len(weights)
        
        # Sample
        indices = np.random.choice(len(experiences), size=batch_size, p=probabilities, replace=False)
        return [experiences[i] for i in indices]
    
    def update_priorities(self, experiences: List[Experience], new_td_errors: List[float]) -> None:
        """Update priorities for a batch of experiences"""
        for exp, td_error in zip(experiences, new_td_errors):
            exp.update_priority(
                td_error, 
                alpha=self.priority_manager.config.alpha,
                gamma=self.priority_manager.config.gamma
            )
        
        self.priority_updates += len(experiences)
        self._rebuild_indices()  # Rebuild indices after priority updates
    
    def _reservoir_add(self, experience: Experience) -> None:
        """Add experience to reservoir using reservoir sampling algorithm"""
        game_type = experience.game_type
        
        # Track game counts
        self.reservoir_count_by_game[game_type] += 1
        
        # Reservoir sampling: accept with probability k/n where k=reservoir_size, n=total_seen
        total_seen_for_game = self.reservoir_count_by_game[game_type]
        
        if len(self.reservoir) < self.reservoir_size:
            # Room in reservoir, just add
            self.reservoir.append(experience)
        else:
            # Reservoir full, replace with probability
            accept_prob = self.reservoir_size / total_seen_for_game
            if random.random() < accept_prob:
                # Replace random element
                replace_idx = random.randint(0, len(self.reservoir) - 1)
                self.reservoir[replace_idx] = experience
    
    def _apply_priority_decay(self) -> None:
        """Apply decay to old experience priorities"""
        current_time = time.time()
        
        for exp in self.experiences:
            age_factor = self.decay_rate ** (exp.age_in_seconds() / 3600.0)  # Decay per hour
            exp.priority *= age_factor
            
            # Ensure minimum priority
            exp.priority = max(exp.priority, 1e-6)
    
    def _add_to_indices(self, experience: Experience) -> None:
        """Add experience to priority indices for efficient sampling"""
        exp_id = id(experience)
        self.priority_indices[exp_id] = len(self.experiences) - 1
    
    def _remove_from_indices(self, experience: Experience) -> None:
        """Remove experience from priority indices"""
        exp_id = id(experience)
        if exp_id in self.priority_indices:
            del self.priority_indices[exp_id]
    
    def _rebuild_indices(self) -> None:
        """Rebuild all indices (called after bulk operations)"""
        self.priority_indices.clear()
        for i, exp in enumerate(self.experiences):
            self.priority_indices[id(exp)] = i
    
    def get_stats(self) -> BufferStats:
        """Compute comprehensive buffer statistics"""
        if not self.experiences:
            return BufferStats()
        
        experiences = list(self.experiences)
        
        # Basic stats
        priorities = [exp.priority for exp in experiences]
        avg_priority = np.mean(priorities)
        priority_std = np.std(priorities)
        
        # Per-game stats
        game_counts = defaultdict(int)
        game_ages = defaultdict(list)
        
        for exp in experiences:
            game_counts[exp.game_type] += 1
            game_ages[exp.game_type].append(exp.age_in_seconds())
        
        avg_age_by_game = {
            game: np.mean(ages) for game, ages in game_ages.items()
        }
        
        # Sample diversity (entropy of game types)
        total_exp = len(experiences)
        game_probs = [count / total_exp for count in game_counts.values()]
        sample_diversity = -sum(p * np.log2(p) for p in game_probs if p > 0)
        
        # Priority concentration (how concentrated the priority distribution is)
        total_priority = sum(priorities)
        if total_priority > 0:
            priority_probs = [p / total_priority for p in priorities]
            priority_concentration = -sum(p * np.log2(p) for p in priority_probs if p > 0)
        else:
            priority_concentration = 0.0
        
        # Age statistics
        ages = [exp.age_in_seconds() for exp in experiences]
        oldest_age = max(ages) if ages else 0.0
        newest_age = min(ages) if ages else 0.0
        
        return BufferStats(
            total_experiences=len(experiences),
            total_samples=self.total_sampled,
            avg_priority=avg_priority,
            priority_std=priority_std,
            experiences_by_game=dict(game_counts),
            avg_age_by_game=avg_age_by_game,
            sample_diversity=sample_diversity,
            priority_concentration=priority_concentration,
            buffer_utilization=len(experiences) / self.capacity,
            oldest_experience_age=oldest_age,
            newest_experience_age=newest_age
        )
    
    def clear(self) -> None:
        """Clear all experiences from buffer"""
        self.experiences.clear()
        self.priority_indices.clear()
        
        if self.enable_reservoir:
            self.reservoir.clear()
            self.reservoir_count_by_game.clear()
        
        logger.info("ReplayBuffer cleared")
    
    def save_to_disk(self, filepath: str) -> None:
        """Save buffer to disk for persistence"""
        import pickle
        
        data = {
            'experiences': list(self.experiences),
            'config': self.priority_manager.config,
            'stats': {
                'total_added': self.total_added,
                'total_sampled': self.total_sampled,
                'priority_updates': self.priority_updates
            }
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
        
        logger.info(f"ReplayBuffer saved to {filepath}")
    
    def load_from_disk(self, filepath: str) -> None:
        """Load buffer from disk"""
        import pickle
        
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        
        self.experiences = deque(data['experiences'], maxlen=self.capacity)
        self.total_added = data['stats']['total_added']
        self.total_sampled = data['stats']['total_sampled']
        self.priority_updates = data['stats']['priority_updates']
        
        self._rebuild_indices()
        
        logger.info(f"ReplayBuffer loaded from {filepath} with {len(self.experiences)} experiences")
    
    def __len__(self) -> int:
        """Return number of experiences in buffer"""
        return len(self.experiences)
    
    def __iter__(self) -> Iterator[Experience]:
        """Iterate over all experiences"""
        return iter(self.experiences)