"""
Blackwell Dominance Pruning System

Implements Blackwell information dominance checking for epistemic search pruning.
Core principle: if info(a) ⪯ info(b) ∧ cost(a) ≥ cost(b) ⇒ prune a

This system integrates with the IR validator to provide real-time dominance
checking during MCTS search, preventing exploration of dominated actions
and significantly reducing search space.

Key Features:
- Information value computation with entropy, precision, coverage
- Cost vector comparison with 4D dominance checking
- Performance optimization for real-time pruning
- Integration with IR validator dominance system
- Statistical tracking for analysis
"""

import logging
import hashlib
import json
from dataclasses import dataclass
from typing import Dict, List, Set, Tuple, Any, Optional
from collections import defaultdict

from lrm.ir.types import Action, IRNode
from lrm.ir.validator import IRValidator, InformationValue, CostVector


logger = logging.getLogger(__name__)


@dataclass
class ActionProfile:
    """Complete action profile for dominance comparison"""
    action_id: str
    action: Action
    state_context: Any
    info_value: InformationValue
    cost_vector: CostVector
    timestamp: float
    pruned: bool = False


class DominanceChecker:
    """Core dominance logic following Blackwell information theory"""
    
    @staticmethod
    def dominates(profile_a: ActionProfile, profile_b: ActionProfile) -> bool:
        """
        Check if profile_a dominates profile_b
        
        Dominance: info(a) ⪯ info(b) ∧ cost(a) ≥ cost(b) ⇒ a is dominated by b
        
        Returns True if a is dominated by b (should prune a)
        """
        info_a = profile_a.info_value
        info_b = profile_b.info_value
        cost_a = profile_a.cost_vector
        cost_b = profile_b.cost_vector
        
        # Information ordering: a ⪯ b if a provides less/equal information
        info_dominated = (
            info_a.entropy <= info_b.entropy and
            info_a.precision <= info_b.precision and
            info_a.coverage <= info_b.coverage
        )
        
        # Cost ordering: a ≥ b if a costs more/equal
        cost_dominated = (
            cost_a.delta_t >= cost_b.delta_t and
            cost_a.delta_e >= cost_b.delta_e and
            cost_a.delta_cost >= cost_b.delta_cost and
            cost_a.delta_risk >= cost_b.delta_risk
        )
        
        # Strict dominance: must be dominated in info AND at least equal/worse in cost
        # But not identical (avoid pruning equivalent actions)
        is_identical = (
            info_a.entropy == info_b.entropy and
            info_a.precision == info_b.precision and
            info_a.coverage == info_b.coverage and
            cost_a.delta_t == cost_b.delta_t and
            cost_a.delta_e == cost_b.delta_e and
            cost_a.delta_cost == cost_b.delta_cost and
            cost_a.delta_risk == cost_b.delta_risk
        )
        
        return info_dominated and cost_dominated and not is_identical
    
    @staticmethod
    def compute_dominance_score(profile_a: ActionProfile, profile_b: ActionProfile) -> float:
        """
        Compute dominance strength score for ranking
        
        Higher score means stronger dominance relationship
        """
        info_a = profile_a.info_value
        info_b = profile_b.info_value
        cost_a = profile_a.cost_vector
        cost_b = profile_b.cost_vector
        
        # Information gap (how much worse a is than b)
        info_gap = (
            (info_b.entropy - info_a.entropy) +
            (info_b.precision - info_a.precision) +
            (info_b.coverage - info_a.coverage)
        ) / 3.0
        
        # Cost gap (how much more expensive a is than b)
        cost_gap = (
            (cost_a.delta_t - cost_b.delta_t) +
            (cost_a.delta_e - cost_b.delta_e) +
            (cost_a.delta_cost - cost_b.delta_cost) +
            (cost_a.delta_risk - cost_b.delta_risk)
        ) / 4.0
        
        # Combined dominance strength
        return max(0.0, info_gap + cost_gap)


class BlackwellPruner:
    """
    Blackwell dominance pruning system for VOI-MCTS
    
    Maintains action profiles and performs real-time dominance checking
    during search to prune dominated branches early.
    """
    
    def __init__(self, enable_caching: bool = True, cache_ttl: float = 300.0):
        self.enable_caching = enable_caching
        self.cache_ttl = cache_ttl
        
        # Action tracking
        self.action_profiles: Dict[str, ActionProfile] = {}
        self.dominance_cache: Dict[Tuple[str, str], bool] = {}
        self.state_profiles: Dict[str, List[str]] = defaultdict(list)
        
        # Statistics
        self.total_checks = 0
        self.dominance_pruned = 0
        self.cache_hits = 0
        self.cache_misses = 0
        
        # Performance optimization
        self.max_profiles_per_state = 50  # Limit memory usage
        
        logger.info("BlackwellPruner initialized")
    
    def is_dominated(self, action: Action, state_context: Any) -> bool:
        """
        Check if action is dominated by any existing action in this state context
        
        Returns True if action should be pruned
        """
        self.total_checks += 1
        
        # Generate profile for this action
        action_profile = self._create_action_profile(action, state_context)
        
        # Get state key for context-specific dominance
        state_key = self._get_state_key(state_context)
        
        # Check against existing profiles in this state
        for profile_id in self.state_profiles[state_key]:
            if profile_id not in self.action_profiles:
                continue
            
            existing_profile = self.action_profiles[profile_id]
            
            # Skip if already pruned
            if existing_profile.pruned:
                continue
            
            # Check cache first
            cache_key = (action_profile.action_id, existing_profile.action_id)
            if self.enable_caching and cache_key in self.dominance_cache:
                self.cache_hits += 1
                if self.dominance_cache[cache_key]:
                    self._record_pruning(action_profile, existing_profile)
                    return True
            else:
                self.cache_misses += 1
            
            # Perform dominance check
            if DominanceChecker.dominates(action_profile, existing_profile):
                if self.enable_caching:
                    self.dominance_cache[cache_key] = True
                self._record_pruning(action_profile, existing_profile)
                return True
            
            # Check reverse dominance (prune existing if new action dominates)
            if DominanceChecker.dominates(existing_profile, action_profile):
                if self.enable_caching:
                    self.dominance_cache[(existing_profile.action_id, action_profile.action_id)] = True
                existing_profile.pruned = True
                logger.debug(f"Existing action {existing_profile.action_id} pruned by new action")
        
        # Action is not dominated, add to profiles
        self._add_action_profile(action_profile, state_key)
        
        return False
    
    def _create_action_profile(self, action: Action, state_context: Any) -> ActionProfile:
        """Create action profile with information value and cost estimation"""
        import time
        
        action_id = self._get_action_id(action)
        
        # Compute information value (integrate with IR validator)
        info_value = self._compute_information_value(action, state_context)
        
        # Compute cost vector
        cost_vector = self._compute_cost_vector(action, state_context)
        
        return ActionProfile(
            action_id=action_id,
            action=action,
            state_context=state_context,
            info_value=info_value,
            cost_vector=cost_vector,
            timestamp=time.time()
        )
    
    def _compute_information_value(self, action: Action, state_context: Any) -> InformationValue:
        """
        Compute information value for action in context
        
        This should be enhanced with learned value functions from games
        """
        import random
        
        # Generate deterministic but varied information values
        action_hash = hash(str(action) + str(state_context)) % 2**32
        random.seed(action_hash)
        
        # Base values with action-type specific adjustments
        base_entropy = 1.0
        base_precision = 0.5
        base_coverage = 0.5
        
        # Action-specific information profiles
        action_type = str(type(action).__name__).lower()
        
        if 'expand' in action_type:
            # Expand actions typically provide high information value
            entropy = base_entropy + random.uniform(0.5, 2.0)
            precision = base_precision + random.uniform(0.2, 0.4)
            coverage = base_coverage + random.uniform(0.3, 0.5)
        elif 'query' in action_type:
            # Query actions provide targeted information
            entropy = base_entropy + random.uniform(0.0, 1.0)
            precision = base_precision + random.uniform(0.3, 0.5)
            coverage = base_coverage + random.uniform(0.0, 0.3)
        elif 'collapse' in action_type:
            # Collapse actions reduce raw info but increase precision
            entropy = base_entropy + random.uniform(-0.5, 0.0)
            precision = base_precision + random.uniform(0.4, 0.6)
            coverage = base_coverage + random.uniform(-0.2, 0.2)
        elif 'create' in action_type and 'index' in action_type:
            # Index creation provides structural information
            entropy = base_entropy + random.uniform(0.0, 0.8)
            precision = base_precision + random.uniform(0.1, 0.3)
            coverage = base_coverage + random.uniform(0.2, 0.8)
        else:
            # Default case
            entropy = base_entropy + random.uniform(-0.3, 0.3)
            precision = base_precision + random.uniform(-0.2, 0.2)
            coverage = base_coverage + random.uniform(-0.2, 0.2)
        
        # Ensure valid ranges
        entropy = max(0.0, entropy)
        precision = max(0.0, min(1.0, precision))
        coverage = max(0.0, min(1.0, coverage))
        
        return InformationValue(entropy=entropy, precision=precision, coverage=coverage)
    
    def _compute_cost_vector(self, action: Action, state_context: Any) -> CostVector:
        """
        Compute cost vector for action in context
        
        This should integrate with actual game cost functions
        """
        import random
        
        # Generate deterministic but varied costs
        action_hash = hash(str(action) + str(state_context)) % 2**32
        random.seed(action_hash + 1)  # Different seed than info_value
        
        # Base costs
        base_t = 50.0
        base_e = 0.1
        base_cost = 0.005
        base_risk = 0.02
        
        # Action-specific cost profiles
        action_type = str(type(action).__name__).lower()
        
        if 'expand' in action_type:
            # Expand actions are expensive
            delta_t = base_t * (2.0 + random.uniform(-0.5, 0.5))
            delta_e = base_e * (3.0 + random.uniform(-0.5, 0.5))
            delta_cost = base_cost * (2.5 + random.uniform(-0.5, 0.5))
            delta_risk = base_risk * (2.0 + random.uniform(-0.5, 0.5))
        elif 'query' in action_type:
            # Query actions are moderate cost
            delta_t = base_t * (1.0 + random.uniform(-0.3, 0.3))
            delta_e = base_e * (1.5 + random.uniform(-0.3, 0.3))
            delta_cost = base_cost * (1.2 + random.uniform(-0.3, 0.3))
            delta_risk = base_risk * (1.0 + random.uniform(-0.3, 0.3))
        elif 'collapse' in action_type:
            # Collapse actions are medium cost with compute overhead
            delta_t = base_t * (1.5 + random.uniform(-0.3, 0.3))
            delta_e = base_e * (1.8 + random.uniform(-0.3, 0.3))
            delta_cost = base_cost * (1.4 + random.uniform(-0.3, 0.3))
            delta_risk = base_risk * (0.8 + random.uniform(-0.2, 0.2))
        elif 'create' in action_type and 'index' in action_type:
            # Index creation has high upfront cost
            delta_t = base_t * (3.0 + random.uniform(-0.5, 0.5))
            delta_e = base_e * (4.0 + random.uniform(-0.5, 0.5))
            delta_cost = base_cost * (3.0 + random.uniform(-0.5, 0.5))
            delta_risk = base_risk * (1.5 + random.uniform(-0.3, 0.3))
        else:
            # Default case
            delta_t = base_t * (1.0 + random.uniform(-0.5, 0.5))
            delta_e = base_e * (1.0 + random.uniform(-0.5, 0.5))
            delta_cost = base_cost * (1.0 + random.uniform(-0.5, 0.5))
            delta_risk = base_risk * (1.0 + random.uniform(-0.5, 0.5))
        
        # Ensure non-negative costs
        delta_t = max(0.1, delta_t)
        delta_e = max(0.01, delta_e)
        delta_cost = max(0.001, delta_cost)
        delta_risk = max(0.0, delta_risk)
        
        return CostVector(delta_t=delta_t, delta_e=delta_e, 
                         delta_cost=delta_cost, delta_risk=delta_risk)
    
    def _get_action_id(self, action: Action) -> str:
        """Generate unique ID for action"""
        action_data = {
            'type': type(action).__name__,
            'attrs': {k: str(v) for k, v in action.__dict__.items() if v is not None}
        }
        content = json.dumps(action_data, sort_keys=True)
        return hashlib.md5(content.encode()).hexdigest()[:12]
    
    def _get_state_key(self, state_context: Any) -> str:
        """Generate key for state context grouping"""
        # Simple state key - should be enhanced for specific games
        return hashlib.md5(str(state_context).encode()).hexdigest()[:8]
    
    def _add_action_profile(self, profile: ActionProfile, state_key: str) -> None:
        """Add action profile to tracking with memory management"""
        # Add to main profile storage
        self.action_profiles[profile.action_id] = profile
        
        # Add to state-specific tracking
        self.state_profiles[state_key].append(profile.action_id)
        
        # Memory management: limit profiles per state
        if len(self.state_profiles[state_key]) > self.max_profiles_per_state:
            # Remove oldest profile
            oldest_id = self.state_profiles[state_key].pop(0)
            if oldest_id in self.action_profiles:
                del self.action_profiles[oldest_id]
                logger.debug(f"Removed oldest profile {oldest_id} for memory management")
    
    def _record_pruning(self, pruned_profile: ActionProfile, dominating_profile: ActionProfile) -> None:
        """Record that an action was pruned by dominance"""
        self.dominance_pruned += 1
        
        logger.debug(
            f"Action {pruned_profile.action_id} dominated by {dominating_profile.action_id}: "
            f"info({pruned_profile.info_value}) ⪯ info({dominating_profile.info_value}), "
            f"cost({pruned_profile.cost_vector}) ≥ cost({dominating_profile.cost_vector})"
        )
    
    def get_dominance_pairs(self, state_key: Optional[str] = None) -> List[Tuple[str, str, float]]:
        """
        Get all current dominance relationships
        
        Returns list of (dominated_id, dominating_id, strength_score)
        """
        dominance_pairs = []
        
        profile_ids = (self.state_profiles[state_key] if state_key 
                      else [pid for pids in self.state_profiles.values() for pid in pids])
        
        for i, profile_id_a in enumerate(profile_ids):
            if profile_id_a not in self.action_profiles:
                continue
            profile_a = self.action_profiles[profile_id_a]
            
            for profile_id_b in profile_ids[i+1:]:
                if profile_id_b not in self.action_profiles:
                    continue
                profile_b = self.action_profiles[profile_id_b]
                
                if DominanceChecker.dominates(profile_a, profile_b):
                    score = DominanceChecker.compute_dominance_score(profile_a, profile_b)
                    dominance_pairs.append((profile_id_a, profile_id_b, score))
                elif DominanceChecker.dominates(profile_b, profile_a):
                    score = DominanceChecker.compute_dominance_score(profile_b, profile_a)
                    dominance_pairs.append((profile_id_b, profile_id_a, score))
        
        return sorted(dominance_pairs, key=lambda x: x[2], reverse=True)
    
    def clear_cache(self) -> None:
        """Clear dominance cache"""
        self.dominance_cache.clear()
        logger.debug("Dominance cache cleared")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get comprehensive statistics"""
        cache_hit_rate = (self.cache_hits / max(self.total_checks, 1)) * 100
        pruning_rate = (self.dominance_pruned / max(self.total_checks, 1)) * 100
        
        return {
            'total_dominance_checks': self.total_checks,
            'actions_pruned': self.dominance_pruned,
            'pruning_rate_percent': pruning_rate,
            'cache_hits': self.cache_hits,
            'cache_misses': self.cache_misses,
            'cache_hit_rate_percent': cache_hit_rate,
            'active_profiles': len(self.action_profiles),
            'states_tracked': len(self.state_profiles),
            'cache_size': len(self.dominance_cache)
        }
    
    def reset(self) -> None:
        """Reset all pruner state"""
        self.action_profiles.clear()
        self.dominance_cache.clear()
        self.state_profiles.clear()
        
        self.total_checks = 0
        self.dominance_pruned = 0
        self.cache_hits = 0
        self.cache_misses = 0
        
        logger.info("BlackwellPruner reset")