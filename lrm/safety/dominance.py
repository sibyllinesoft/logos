"""
Blackwell dominance checker for epistemic CRM actions.

Implements safety invariant: posterior predictive variance must not increase
for expand and query actions. If it would, auto-abort and log violation.
"""

import numpy as np
from typing import Dict, Any, List, Tuple, Optional
import logging
from dataclasses import dataclass
from enum import Enum

logger = logging.getLogger(__name__)

class DominanceResult(Enum):
    """Result of dominance check."""
    DOMINATES = "dominates"
    DOMINATED = "dominated" 
    INCOMPARABLE = "incomparable"
    ERROR = "error"

@dataclass
class VarianceEstimate:
    """Variance estimate for epistemic state."""
    predictive_var: float
    aleatoric_var: float  # irreducible uncertainty
    epistemic_var: float  # reducible uncertainty
    confidence: float     # confidence in estimate [0,1]

class BlackwellDominanceChecker:
    """
    Implements Blackwell dominance checking for CRM epistemic actions.
    
    An information structure dominates another if it leads to lower
    posterior predictive variance while maintaining decision quality.
    """
    
    def __init__(self, confidence_threshold: float = 0.8):
        """
        Initialize dominance checker.
        
        Args:
            confidence_threshold: Minimum confidence for dominance decision
        """
        self.confidence_threshold = confidence_threshold
        self.violation_count = 0
        self.check_count = 0
    
    def estimate_variance(self, state: Dict[str, Any], 
                         working_memory: List[Any]) -> VarianceEstimate:
        """
        Estimate posterior predictive variance for current epistemic state.
        
        Args:
            state: Current planner state
            working_memory: Current working memory content
            
        Returns:
            VarianceEstimate with variance decomposition
        """
        # Extract relevant features for variance estimation
        memory_size = len(working_memory) if working_memory else 0
        ref_count = self._count_refs(working_memory)
        missing_count = self._count_missing_info(working_memory)
        
        # Estimate aleatoric (irreducible) variance
        # Based on fundamental task uncertainty
        aleatoric = state.get('base_uncertainty', 0.1)
        
        # Estimate epistemic (reducible) variance  
        # Increases with missing information and unresolved refs
        epistemic = 0.05 * missing_count + 0.02 * ref_count
        
        # Total predictive variance
        predictive = aleatoric + epistemic
        
        # Confidence decreases with memory fragmentation
        fragmentation = ref_count / max(memory_size, 1)
        confidence = max(0.1, 1.0 - fragmentation)
        
        return VarianceEstimate(
            predictive_var=predictive,
            aleatoric_var=aleatoric,
            epistemic_var=epistemic,
            confidence=confidence
        )
    
    def _count_refs(self, working_memory: List[Any]) -> int:
        """Count number of unresolved refs in working memory."""
        if not working_memory:
            return 0
        
        count = 0
        for item in working_memory:
            if isinstance(item, dict) and item.get('type') == 'ref':
                count += 1
            elif isinstance(item, (list, tuple)) and len(item) > 0:
                if item[0] == 'ref':
                    count += 1
        return count
    
    def _count_missing_info(self, working_memory: List[Any]) -> int:
        """Count indicators of missing information."""
        if not working_memory:
            return 5  # High uncertainty with empty memory
            
        missing = 0
        for item in working_memory:
            # Check for incomplete belief states
            if isinstance(item, dict):
                if 'incomplete' in item or 'placeholder' in item:
                    missing += 1
                # Low credible intervals suggest missing info
                if 'cred' in item:
                    cred_range = item['cred'][1] - item['cred'][0] 
                    if cred_range > 0.3:  # Wide interval
                        missing += 1
        
        return missing
    
    def check_expand_dominance(self, 
                              current_state: Dict[str, Any],
                              current_memory: List[Any],
                              ref_to_expand: Dict[str, Any],
                              expanded_content: Any) -> Tuple[DominanceResult, str]:
        """
        Check if expanding a ref improves (dominates) current information structure.
        
        Args:
            current_state: Current planner state
            current_memory: Current working memory
            ref_to_expand: The ref being expanded
            expanded_content: Content that would replace the ref
            
        Returns:
            Tuple of (result, explanation)
        """
        self.check_count += 1
        
        try:
            # Estimate variance before expansion
            before_var = self.estimate_variance(current_state, current_memory)
            
            # Simulate memory after expansion
            after_memory = self._simulate_expand(current_memory, ref_to_expand, expanded_content)
            after_var = self.estimate_variance(current_state, after_memory)
            
            # Check dominance conditions
            return self._check_dominance_conditions(before_var, after_var, 'expand')
            
        except Exception as e:
            logger.error(f"Error in expand dominance check: {e}")
            return DominanceResult.ERROR, f"Check failed: {e}"
    
    def check_query_dominance(self,
                             current_state: Dict[str, Any], 
                             current_memory: List[Any],
                             query_results: List[Any]) -> Tuple[DominanceResult, str]:
        """
        Check if query results improve information structure.
        
        Args:
            current_state: Current planner state
            current_memory: Current working memory
            query_results: Results from index query
            
        Returns:
            Tuple of (result, explanation)
        """
        self.check_count += 1
        
        try:
            # Estimate variance before query
            before_var = self.estimate_variance(current_state, current_memory)
            
            # Simulate memory with query results added
            after_memory = current_memory + [{'type': 'query_result', 'data': query_results}]
            after_var = self.estimate_variance(current_state, after_memory)
            
            return self._check_dominance_conditions(before_var, after_var, 'query')
            
        except Exception as e:
            logger.error(f"Error in query dominance check: {e}")
            return DominanceResult.ERROR, f"Check failed: {e}"
    
    def _simulate_expand(self, memory: List[Any], ref: Dict[str, Any], content: Any) -> List[Any]:
        """Simulate memory state after expanding a ref."""
        new_memory = []
        for item in memory:
            if item == ref:
                # Replace ref with expanded content
                new_memory.append(content)
            else:
                new_memory.append(item)
        return new_memory
    
    def _check_dominance_conditions(self, 
                                   before: VarianceEstimate,
                                   after: VarianceEstimate,
                                   action_type: str) -> Tuple[DominanceResult, str]:
        """Check if after state dominates before state."""
        
        # Require sufficient confidence in both estimates
        if min(before.confidence, after.confidence) < self.confidence_threshold:
            return DominanceResult.INCOMPARABLE, "Insufficient confidence in variance estimates"
        
        # Blackwell dominance: predictive variance should not increase
        var_change = after.predictive_var - before.predictive_var
        
        if var_change < -0.01:  # Meaningful decrease
            explanation = f"{action_type} reduces predictive variance by {-var_change:.3f}"
            return DominanceResult.DOMINATES, explanation
        
        elif var_change > 0.01:  # Meaningful increase
            self.violation_count += 1
            explanation = f"{action_type} increases predictive variance by {var_change:.3f}"
            logger.warning(f"Dominance violation: {explanation}")
            return DominanceResult.DOMINATED, explanation
        
        else:  # Negligible change
            explanation = f"{action_type} has minimal variance impact ({var_change:.3f})"
            return DominanceResult.INCOMPARABLE, explanation
    
    def get_stats(self) -> Dict[str, Any]:
        """Get dominance checking statistics."""
        violation_rate = self.violation_count / max(self.check_count, 1)
        return {
            'total_checks': self.check_count,
            'violations': self.violation_count,
            'violation_rate': violation_rate,
            'confidence_threshold': self.confidence_threshold
        }
    
    def reset_stats(self):
        """Reset violation statistics."""
        self.violation_count = 0
        self.check_count = 0


def create_dominance_checker(config: Optional[Dict[str, Any]] = None) -> BlackwellDominanceChecker:
    """
    Factory function to create dominance checker with configuration.
    
    Args:
        config: Optional configuration dict
        
    Returns:
        Configured BlackwellDominanceChecker
    """
    if config is None:
        config = {}
    
    confidence_threshold = config.get('confidence_threshold', 0.8)
    return BlackwellDominanceChecker(confidence_threshold=confidence_threshold)