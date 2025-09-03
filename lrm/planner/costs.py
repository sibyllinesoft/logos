"""
V9 CRM Cost Model with Memory Operation Extension
SEED=1337 for all randomness
"""

import math
from typing import Dict, Any, Optional
from dataclasses import dataclass
from lrm.ir.types import *

@dataclass 
class CostParameters:
    """Cost model parameters for V9 CRM with 8k calibration (TODO.md A4)"""
    
    # Original V8 costs
    c_t: float = 1.0     # Time cost weight
    c_e: float = 0.5     # Energy cost weight  
    c_dollar: float = 2.0     # Dollar cost weight
    
    # V9 memory operation cost weight
    c_m: float = 0.3     # Memory operation cost weight
    
    # VOI parameters
    beta: float = 0.1    # Information value weight
    eta: float = 0.05    # Risk penalty weight
    
    # ΔM calculation parameters (TODO.md A4)
    token_scale: float = 8000.0  # ΔM measured in "context units"
    context_limit_tokens: float = 8000.0  # 8k context limit
    gc_pressure_threshold: float = 7200.0  # 0.9 * 8000 = 7200

class CRMCostModel:
    """Extended cost model for V9 CRM actions"""
    
    def __init__(self, params: Optional[CostParameters] = None):
        """Initialize with cost parameters"""
        self.params = params or CostParameters()
    
    def compute_memory_cost(self, action: CRMAction, state_before: Any, state_after: Any) -> float:
        """Compute memory operation cost ΔM for CRM action"""
        if isinstance(action, CollapseAction):
            return self._collapse_cost(action, state_before, state_after)
        elif isinstance(action, ExpandAction):
            return self._expand_cost(action, state_before, state_after)
        elif isinstance(action, CreateIndexAction):
            return self._index_cost(action, state_before, state_after)
        elif isinstance(action, QueryAction):
            return self._query_cost(action, state_before, state_after)
        elif isinstance(action, GCMarkAction):
            return self._gc_mark_cost(action, state_before, state_after)
        elif isinstance(action, GCSweepAction):
            return self._gc_sweep_cost(action, state_before, state_after)
        else:
            return 0.0
    
    def _collapse_cost(self, action: CollapseAction, state_before: Any, state_after: Any) -> float:
        """Cost of collapsing subtree to reference
        
        TODO.md A4: (collapse) → ΔM = −(bytes_moved / token_scale)
        Negative ΔM represents memory reduction
        """
        # Calculate bytes moved during collapse operation
        bytes_moved = self._estimate_bytes_moved_collapse(action.target, state_before, state_after)
        
        # ΔM calculation per TODO.md A4: ΔM = −(bytes_moved / token_scale)
        # Negative value indicates memory reduction (benefit)
        delta_m = -(bytes_moved / self.params.token_scale)
        
        # Return the ΔM value directly for memory cost calculation
        return delta_m
    
    def _expand_cost(self, action: ExpandAction, state_before: Any, state_after: Any) -> float:
        """Cost of expanding reference to subtree
        
        TODO.md A4: (expand) → ΔM = +(bytes_loaded / token_scale)
        Positive ΔM represents memory increase
        """
        # Calculate bytes loaded during expand operation
        bytes_loaded = self._estimate_bytes_loaded_expand(action.ref, state_before, state_after)
        
        # ΔM calculation per TODO.md A4: ΔM = +(bytes_loaded / token_scale)
        # Positive value indicates memory increase (cost)
        delta_m = +(bytes_loaded / self.params.token_scale)
        
        # Return the ΔM value directly for memory cost calculation
        return delta_m
    
    def _index_cost(self, action: CreateIndexAction, state_before: Any, state_after: Any) -> float:
        """Cost of creating index over archived nodes"""
        # Base cost for index creation
        base_cost = 2.0
        
        # Cost proportional to number of entries being indexed
        if hasattr(state_before, 'store') and state_before.store:
            try:
                entry_count = state_before.store.stats()["count"]
                index_cost = 0.01 * entry_count
            except:
                index_cost = 0.5  # Default estimate
        else:
            index_cost = 0.5
        
        return base_cost + index_cost
    
    def _query_cost(self, action: QueryAction, state_before: Any, state_after: Any) -> float:
        """Cost of querying index and loading results"""
        # Base cost for query execution
        base_cost = 0.8
        
        # Cost proportional to result limit
        limit_cost = 0.02 * action.limit
        
        # Cost for loading results into working memory
        loading_cost = 0.1 * action.limit  # Assume each result has loading cost
        
        return base_cost + limit_cost + loading_cost
    
    def _gc_mark_cost(self, action: GCMarkAction, state_before: Any, state_after: Any) -> float:
        """Cost of marking nodes for garbage collection"""
        # Very low cost - just marking
        return 0.1
    
    def _gc_sweep_cost(self, action: GCSweepAction, state_before: Any, state_after: Any) -> float:
        """Cost of garbage collection sweep with 8k calibration"""
        # Base cost for GC execution
        base_cost = 0.5
        
        # Check if GC pressure trigger is reached (TODO.md A4: pressure ≥ 0.9 * context_limit_tokens)
        if hasattr(state_before, 'get_token_pressure'):
            pressure = state_before.get_token_pressure()
            current_tokens = getattr(state_before, 'current_tokens', 0)
            
            # GC pressure trigger at 7200 tokens (0.9 * 8000)
            if current_tokens >= self.params.gc_pressure_threshold:
                # High pressure - GC is beneficial (negative cost)
                pressure_benefit = -0.5 * (current_tokens / self.params.context_limit_tokens)
                return base_cost + pressure_benefit
            else:
                # Low pressure - GC has normal cost
                pressure_cost = 0.3 * pressure
                return base_cost + pressure_cost
        else:
            pressure_cost = 0.15  # Default estimate
            return base_cost + pressure_cost
    
    def compute_extended_utility(self, action: Any, delta_r: float, delta_t: float, 
                                delta_e: float, delta_dollar: float, delta_m: float,
                                delta_h: float, var_r: float) -> float:
        """
        Compute extended V9 utility with memory cost:
        U(a) = E[ΔR|a] / (c_t·Δt + c_e·ΔE + c_$·Δ$ + c_m·ΔM) + β·E[ΔH|a] - η·Var(ΔR|a)
        """
        # Compute total cost in denominator
        total_cost = (self.params.c_t * delta_t + 
                     self.params.c_e * delta_e + 
                     self.params.c_dollar * delta_dollar + 
                     self.params.c_m * delta_m)
        
        # Prevent division by zero
        total_cost = max(total_cost, 1e-6)
        
        # Expected return over cost ratio
        return_cost_ratio = delta_r / total_cost
        
        # Information value term
        info_value = self.params.beta * delta_h
        
        # Risk penalty term
        risk_penalty = self.params.eta * var_r
        
        return return_cost_ratio + info_value - risk_penalty
    
    def _estimate_subtree_size(self, target: Path, state: Any) -> float:
        """Estimate size of subtree at target path"""
        if hasattr(state, 'working_memory'):
            path_str = str(target)
            if path_str in state.working_memory:
                # Rough estimate based on string representation
                return len(str(state.working_memory[path_str]))
        return 100.0  # Default estimate
    
    def _estimate_memory_savings(self, target: Path, state_before: Any, state_after: Any) -> float:
        """Estimate memory savings from collapse operation"""
        if (hasattr(state_before, 'current_tokens') and 
            hasattr(state_after, 'current_tokens')):
            token_reduction = state_before.current_tokens - state_after.current_tokens
            return max(0, token_reduction / 1000.0)  # Normalize to KB
        return 0.5  # Default estimate
    
    def _estimate_bytes_moved_collapse(self, target: Path, state_before: Any, state_after: Any) -> float:
        """Estimate bytes moved during collapse operation for ΔM calculation"""
        # Calculate token reduction from collapse
        if (hasattr(state_before, 'current_tokens') and 
            hasattr(state_after, 'current_tokens')):
            tokens_freed = state_before.current_tokens - state_after.current_tokens
            # Convert tokens to bytes (approximate: 1 token ≈ 4 bytes average)
            return max(0, tokens_freed * 4.0)
        
        # Fallback: estimate based on subtree size
        subtree_size = self._estimate_subtree_size(target, state_before)
        return subtree_size * 4.0  # Convert to bytes
    
    def _estimate_bytes_loaded_expand(self, ref: str, state_before: Any, state_after: Any) -> float:
        """Estimate bytes loaded during expand operation for ΔM calculation"""
        # Calculate token increase from expand
        if (hasattr(state_after, 'current_tokens') and 
            hasattr(state_before, 'current_tokens')):
            tokens_added = state_after.current_tokens - state_before.current_tokens
            # Convert tokens to bytes (approximate: 1 token ≈ 4 bytes average)
            return max(0, tokens_added * 4.0)
        
        # Fallback: estimate based on typical expand size
        return 1000.0  # Default 1KB expand operation

def create_crm_cost_model(params: Optional[CostParameters] = None) -> CRMCostModel:
    """Factory function to create CRM cost model"""
    return CRMCostModel(params)

def check_pressure_trigger(state: Any, params: CostParameters = None) -> bool:
    """Check if memory pressure triggers GC according to TODO.md A4
    
    Returns True if pressure >= 0.9 * context_limit_tokens (7200 tokens)
    """
    if params is None:
        params = DEFAULT_CRM_COSTS
    
    if hasattr(state, 'current_tokens'):
        current_tokens = state.current_tokens
        return current_tokens >= params.gc_pressure_threshold
    elif hasattr(state, 'get_token_pressure'):
        pressure = state.get_token_pressure()
        return pressure >= 0.9  # 90% pressure threshold
    
    return False

def compute_delta_m_calibrated(operation_type: str, bytes_amount: float, params: CostParameters = None) -> float:
    """Compute calibrated ΔM according to TODO.md A4 specifications
    
    Args:
        operation_type: 'collapse' or 'expand'
        bytes_amount: Number of bytes moved/loaded
        params: Cost parameters (uses default if None)
    
    Returns:
        ΔM value in context units:
        - collapse: ΔM = -(bytes_moved / token_scale) [negative = memory reduction]
        - expand: ΔM = +(bytes_loaded / token_scale) [positive = memory increase]
    """
    if params is None:
        params = DEFAULT_CRM_COSTS
    
    if operation_type == 'collapse':
        # Collapse operations show negative ΔM (memory reduction)
        return -(bytes_amount / params.token_scale)
    elif operation_type == 'expand':
        # Expand operations show positive ΔM (memory increase)
        return +(bytes_amount / params.token_scale)
    else:
        return 0.0

# Default cost parameters for V9 CRM with 8k calibration (TODO.md A4)
DEFAULT_CRM_COSTS = CostParameters(
    c_t=1.0,   # Time cost weight
    c_e=0.5,   # Energy cost weight  
    c_dollar=2.0,   # Dollar cost weight
    c_m=0.3,   # Memory operation cost weight
    beta=0.1,  # Information value weight
    eta=0.05,  # Risk penalty weight
    token_scale=8000.0,  # ΔM measured in "context units"
    context_limit_tokens=8000.0,  # 8k context limit
    gc_pressure_threshold=7200.0   # GC trigger: 0.9 * 8000 = 7200
)