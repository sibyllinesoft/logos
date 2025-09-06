"""
DSL Generator Module

Re-exports the generator components for integration with the DSL package.
This provides a unified interface to the program generation system.
"""

from ..generator.beam_search import BeamSearchGenerator, ProgramHypothesis, SearchState
from ..generator.anti_unification import AntiUnificationCache
from ..generator.program_builder import IncrementalProgramBuilder


# Legacy compatibility - re-export with original names
ProgramGenerator = BeamSearchGenerator


class VOIGuidedGenerator(BeamSearchGenerator):
    """
    VOI-guided generator that extends BeamSearchGenerator with 
    Value of Information refinement capabilities.
    """
    
    def __init__(self, voi_threshold: float = 0.1, **kwargs):
        super().__init__(**kwargs)
        self.voi_threshold = voi_threshold
        self.refinement_history = []
    
    def generate_with_voi(self, train_pairs, refinement_budget=20):
        """Generate programs with VOI-guided refinement."""
        # Initial generation using parent class
        initial_beam = self.generate(train_pairs)
        
        if not initial_beam:
            return []
        
        # For now, return initial beam - full VOI implementation would go here
        return initial_beam
    
    def _calculate_voi_scores(self, hypotheses, train_pairs):
        """Calculate VOI scores for hypotheses."""
        # Simplified VOI calculation
        return [1.0 / (h.score + 1e-6) for h in hypotheses]
    
    def _refine_hypothesis(self, hypothesis, train_pairs):
        """Refine a hypothesis by generating variants."""
        # For now, return empty list - full refinement would go here
        return []


def generate_initial_programs(train_examples, beam_size=10):
    """Legacy compatibility function."""
    generator = BeamSearchGenerator(beam_size=beam_size)
    return generator.generate(train_examples)


def rank_programs_by_mdl(hypotheses):
    """Legacy compatibility function.""" 
    return sorted(hypotheses, key=lambda h: h.score)


__all__ = [
    'BeamSearchGenerator',
    'ProgramHypothesis', 
    'SearchState',
    'AntiUnificationCache',
    'IncrementalProgramBuilder',
    # Legacy compatibility
    'ProgramGenerator',
    'VOIGuidedGenerator',
    'generate_initial_programs',
    'rank_programs_by_mdl'
]