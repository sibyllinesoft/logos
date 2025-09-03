"""
V9 CRM Planner State with Working Memory and Store
SEED=1337 for all randomness
"""

from typing import Dict, Any, Optional, Set
from dataclasses import dataclass, field
from lrm.ir.types import IRNode, Ref
from lrm.memory import LStore, LIndex

@dataclass
class PlannerState:
    """Planner state with V9 CRM extensions"""
    
    # Working memory (W) - current reasoning context
    working_memory: Dict[str, IRNode] = field(default_factory=dict)
    
    # Long-term store handle (L)
    store: Optional[LStore] = None
    
    # Index handle for queries
    index: Optional[LIndex] = None
    
    # Decision-critical paths (cannot be GC'd)
    decision_critical_paths: Set[str] = field(default_factory=set)
    
    # Token usage tracking
    current_tokens: int = 0
    max_tokens: int = 8000  # Default context limit from spec
    
    # Timestep tracking
    timestep: int = 0
    
    # Checkpoint for rollback
    last_checkpoint: Optional['PlannerState'] = None
    
    def get_token_pressure(self) -> float:
        """Get current token pressure as ratio"""
        if self.max_tokens == 0:
            return 1.0
        return min(1.0, self.current_tokens / self.max_tokens)
    
    def is_at_token_limit(self) -> bool:
        """Check if at token limit requiring GC"""
        return self.get_token_pressure() >= 0.9  # 90% threshold from spec
    
    def add_to_working_memory(self, path: str, node: IRNode) -> None:
        """Add node to working memory and update token count"""
        self.working_memory[path] = node
        self.current_tokens += self._estimate_node_tokens(node)
    
    def remove_from_working_memory(self, path: str) -> Optional[IRNode]:
        """Remove node from working memory and update token count"""
        if path in self.working_memory:
            node = self.working_memory.pop(path)
            self.current_tokens -= self._estimate_node_tokens(node)
            self.current_tokens = max(0, self.current_tokens)  # Don't go negative
            return node
        return None
    
    def mark_decision_critical(self, path: str) -> None:
        """Mark path as decision-critical (cannot be GC'd)"""
        self.decision_critical_paths.add(path)
    
    def unmark_decision_critical(self, path: str) -> None:
        """Remove path from decision-critical set"""
        self.decision_critical_paths.discard(path)
    
    def can_gc(self, path: str) -> bool:
        """Check if path can be garbage collected"""
        return path not in self.decision_critical_paths
    
    def create_checkpoint(self) -> None:
        """Create checkpoint for rollback"""
        # Deep copy current state for checkpoint
        self.last_checkpoint = PlannerState(
            working_memory=self.working_memory.copy(),
            store=self.store,  # Store handle is shared
            index=self.index,  # Index handle is shared
            decision_critical_paths=self.decision_critical_paths.copy(),
            current_tokens=self.current_tokens,
            max_tokens=self.max_tokens,
            timestep=self.timestep,
            last_checkpoint=None  # Don't nest checkpoints
        )
    
    def rollback_to_checkpoint(self) -> bool:
        """Rollback to last checkpoint"""
        if self.last_checkpoint is None:
            return False
        
        # Restore state from checkpoint
        self.working_memory = self.last_checkpoint.working_memory.copy()
        self.decision_critical_paths = self.last_checkpoint.decision_critical_paths.copy()
        self.current_tokens = self.last_checkpoint.current_tokens
        self.timestep = self.last_checkpoint.timestep
        
        return True
    
    def get_refs_in_working_memory(self) -> Dict[str, Ref]:
        """Get all reference nodes currently in working memory"""
        refs = {}
        for path, node in self.working_memory.items():
            if isinstance(node, Ref):
                refs[path] = node
        return refs
    
    def _estimate_node_tokens(self, node: IRNode) -> int:
        """Estimate token count for IR node"""
        # Simplified token estimation
        # In practice, would use actual tokenizer
        
        if isinstance(node, Ref):
            # Refs are compact - just the reference info
            return 10
        
        # For other nodes, rough estimate based on string representation
        node_str = str(node)
        return max(1, len(node_str) // 4)  # ~4 chars per token rough estimate

def create_planner_state(store: Optional[LStore] = None, 
                        index: Optional[LIndex] = None,
                        max_tokens: int = 8000) -> PlannerState:
    """Factory function to create planner state"""
    return PlannerState(
        store=store,
        index=index,
        max_tokens=max_tokens
    )