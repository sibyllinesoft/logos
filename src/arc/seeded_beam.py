"""
Seeded Beam Search with Hint Influence Bonus and Decay Mechanism

This module implements TODO.md step 3: Seeded beam search with hint influence
bonus (+γ·E[hint_correct]) for hint-consistent programs, with early capping 
(top-K only) and decay after first failed entailment.

Key Features:
- Bonus term +γ·E[hint_correct] for hint-consistent programs
- Top-K hint influence capping for controlled hint usage
- γ decay mechanism after first failed entailment to prevent hint over-reliance
- Integration with existing ARC beam search infrastructure
- Safety guardrails to prevent hint dominance
"""

import logging
import time
import math
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional, Tuple, Callable
from enum import Enum

# V11 Human-Prior Integration imports
try:
    from lrm.ir.types import HumanPrior, ConsultPriorAction
    from simulator.human_prior_integration import HumanPriorManager
except ImportError:
    # Fallback for testing without full IR system
    HumanPrior = None
    ConsultPriorAction = None
    HumanPriorManager = None

logger = logging.getLogger(__name__)

class HintInfluenceMode(Enum):
    """Modes for hint influence application"""
    DISABLED = "disabled"
    TOP_K_ONLY = "top_k_only"  # Apply hints only to top-K candidates
    FULL_BEAM = "full_beam"    # Apply hints to entire beam (less safe)
    ADAPTIVE = "adaptive"      # Adaptive based on beam performance

@dataclass
class HintInfluenceConfig:
    """Configuration for hint influence in seeded beam search"""
    
    # Core parameters
    initial_gamma: float = 0.3  # Initial hint bonus coefficient
    min_gamma: float = 0.05     # Minimum gamma after decay
    decay_rate: float = 0.7     # Decay factor after failed entailment
    top_k_limit: int = 5        # Number of top candidates to influence
    
    # Decay triggers
    enable_decay: bool = True
    decay_after_failed_entailment: bool = True
    decay_after_n_failures: int = 1
    
    # Safety limits
    max_hint_bonus: float = 0.5    # Cap on total hint bonus per action
    hint_influence_mode: HintInfluenceMode = HintInfluenceMode.TOP_K_ONLY
    
    # Performance tuning
    hint_consistency_threshold: float = 0.6  # Minimum consistency for bonus
    enable_hint_quality_tracking: bool = True

@dataclass 
class BeamCandidate:
    """Enhanced beam candidate with hint influence tracking"""
    
    program: Dict[str, Any]
    base_score: float           # Original score without hints
    hint_bonus: float = 0.0     # Bonus from hint consistency
    total_score: float = 0.0    # base_score + hint_bonus
    hint_consistency: float = 0.0  # How well program aligns with hints
    generation: int = 0         # Search generation
    parent_id: Optional[str] = None
    
    def __post_init__(self):
        self.total_score = self.base_score + self.hint_bonus

@dataclass
class HintInfluenceState:
    """State tracking for hint influence during beam search"""
    
    current_gamma: float
    failed_entailments: int = 0
    successful_entailments: int = 0
    total_hint_bonuses_applied: int = 0
    gamma_decay_history: List[Tuple[int, float, str]] = field(default_factory=list)  # (generation, gamma, reason)
    
    def record_gamma_change(self, generation: int, new_gamma: float, reason: str):
        """Record gamma change for debugging/analysis"""
        self.gamma_decay_history.append((generation, new_gamma, reason))
        logger.info(f"Generation {generation}: γ changed to {new_gamma:.3f} ({reason})")

class SeededBeamSearcher:
    """
    Beam search with human hint influence bonuses and adaptive decay.
    
    Implements the V11 seeded beam algorithm with:
    - Hint consistency bonuses for top-K candidates
    - Gamma decay after failed entailments
    - Safety guardrails against hint over-reliance
    """
    
    def __init__(
        self, 
        beam_width: int = 8,
        max_generations: int = 20,
        hint_config: Optional[HintInfluenceConfig] = None,
        human_prior_manager: Optional[Any] = None
    ):
        self.beam_width = beam_width
        self.max_generations = max_generations
        self.hint_config = hint_config or HintInfluenceConfig()
        self.human_prior_manager = human_prior_manager
        
        # State tracking
        self.hint_state = HintInfluenceState(
            current_gamma=self.hint_config.initial_gamma
        )
        
        # Statistics
        self.search_stats = {
            'total_searches': 0,
            'hint_influences_applied': 0,
            'gamma_decays_triggered': 0,
            'successful_hint_guidance': 0
        }
    
    def search(
        self,
        initial_candidates: List[Dict[str, Any]],
        base_scorer: Callable[[Dict[str, Any]], float],
        program_generator: Callable[[List[Dict[str, Any]]], List[Dict[str, Any]]],
        entailment_checker: Callable[[Dict[str, Any]], bool],
        context: Dict[str, Any]
    ) -> List[BeamCandidate]:
        """
        Execute seeded beam search with hint influence.
        
        Args:
            initial_candidates: Starting program candidates
            base_scorer: Base scoring function (no hints)
            program_generator: Function to generate new programs from beam
            entailment_checker: Function to check program correctness
            context: Search context including available hints
            
        Returns:
            Final beam of candidates sorted by total score
        """
        
        self.search_stats['total_searches'] += 1
        start_time = time.time()
        
        logger.info(f"Starting seeded beam search: beam_width={self.beam_width}, "
                   f"γ={self.hint_state.current_gamma:.3f}")
        
        # Initialize beam from candidates
        beam = []
        for i, program in enumerate(initial_candidates):
            candidate = BeamCandidate(
                program=program,
                base_score=base_scorer(program),
                generation=0
            )
            beam.append(candidate)
        
        # Apply initial hint influence
        if self._has_hints(context):
            self._apply_hint_influence(beam, context, generation=0)
        
        # Sort initial beam
        beam.sort(key=lambda c: c.total_score, reverse=True)
        beam = beam[:self.beam_width]
        
        # Main search loop
        for generation in range(1, self.max_generations + 1):
            logger.debug(f"Generation {generation}: beam size {len(beam)}")
            
            # Check entailments and trigger decay if needed
            self._check_entailments_and_decay(beam, entailment_checker, generation)
            
            # Generate new candidates from current beam
            new_programs = program_generator(beam)
            if not new_programs:
                break
            
            # Score new candidates
            new_candidates = []
            for program in new_programs:
                candidate = BeamCandidate(
                    program=program,
                    base_score=base_scorer(program),
                    generation=generation
                )
                new_candidates.append(candidate)
            
            # Apply hint influence to new candidates
            if self._has_hints(context) and self.hint_state.current_gamma > 0:
                self._apply_hint_influence(new_candidates, context, generation)
            
            # Combine and sort all candidates
            all_candidates = beam + new_candidates
            all_candidates.sort(key=lambda c: c.total_score, reverse=True)
            
            # Select top candidates for next beam
            beam = all_candidates[:self.beam_width]
        
        search_time = time.time() - start_time
        logger.info(f"Seeded beam search completed in {search_time:.2f}s, "
                   f"final γ={self.hint_state.current_gamma:.3f}")
        
        return beam
    
    def _has_hints(self, context: Dict[str, Any]) -> bool:
        """Check if hints are available in the search context"""
        if not self.human_prior_manager:
            return False
            
        hints = context.get('human_priors', [])
        return len(hints) > 0
    
    def _apply_hint_influence(
        self, 
        candidates: List[BeamCandidate], 
        context: Dict[str, Any], 
        generation: int
    ):
        """Apply hint influence bonuses to candidates"""
        
        if self.hint_state.current_gamma <= 0:
            return
            
        # Get available hints
        hints = context.get('human_priors', [])
        if not hints:
            return
        
        # Determine which candidates to influence based on mode
        candidates_to_influence = self._select_candidates_for_hints(candidates)
        
        for candidate in candidates_to_influence:
            # Calculate hint consistency
            hint_consistency = self._calculate_hint_consistency(candidate.program, hints)
            candidate.hint_consistency = hint_consistency
            
            # Apply bonus if above threshold
            if hint_consistency >= self.hint_config.hint_consistency_threshold:
                raw_bonus = self.hint_state.current_gamma * hint_consistency
                capped_bonus = min(raw_bonus, self.hint_config.max_hint_bonus)
                
                candidate.hint_bonus = capped_bonus
                candidate.total_score = candidate.base_score + candidate.hint_bonus
                
                self.hint_state.total_hint_bonuses_applied += 1
                self.search_stats['hint_influences_applied'] += 1
                
                logger.debug(f"Applied hint bonus {capped_bonus:.3f} to candidate "
                           f"(consistency={hint_consistency:.3f})")
    
    def _select_candidates_for_hints(self, candidates: List[BeamCandidate]) -> List[BeamCandidate]:
        """Select which candidates should receive hint influence"""
        
        if self.hint_config.hint_influence_mode == HintInfluenceMode.DISABLED:
            return []
        elif self.hint_config.hint_influence_mode == HintInfluenceMode.FULL_BEAM:
            return candidates
        elif self.hint_config.hint_influence_mode == HintInfluenceMode.TOP_K_ONLY:
            # Sort by base score and take top-K
            sorted_candidates = sorted(candidates, key=lambda c: c.base_score, reverse=True)
            return sorted_candidates[:self.hint_config.top_k_limit]
        elif self.hint_config.hint_influence_mode == HintInfluenceMode.ADAPTIVE:
            # Adaptive selection based on beam performance
            return self._adaptive_candidate_selection(candidates)
        
        return candidates
    
    def _adaptive_candidate_selection(self, candidates: List[BeamCandidate]) -> List[BeamCandidate]:
        """Adaptively select candidates based on search performance"""
        
        # Use top-K if search is going well, expand if struggling
        success_rate = (self.hint_state.successful_entailments / 
                       max(1, self.hint_state.successful_entailments + self.hint_state.failed_entailments))
        
        if success_rate > 0.5:
            # Search going well, use conservative top-K
            k = max(2, self.hint_config.top_k_limit // 2)
        else:
            # Search struggling, allow more hint influence
            k = self.hint_config.top_k_limit
        
        sorted_candidates = sorted(candidates, key=lambda c: c.base_score, reverse=True)
        return sorted_candidates[:k]
    
    def _calculate_hint_consistency(
        self, 
        program: Dict[str, Any], 
        hints: List[Any]
    ) -> float:
        """Calculate how well program aligns with available hints"""
        
        if not hints:
            return 0.0
        
        total_consistency = 0.0
        valid_hints = 0
        
        for hint in hints:
            try:
                # Extract hint information
                if hasattr(hint, 'hint_text'):
                    hint_text = hint.hint_text
                elif isinstance(hint, dict):
                    hint_text = hint.get('text', hint.get('hint', ''))
                else:
                    hint_text = str(hint)
                
                # Calculate consistency score for this hint
                consistency = self._score_program_hint_alignment(program, hint_text)
                
                if consistency >= 0:  # Valid consistency score
                    total_consistency += consistency
                    valid_hints += 1
                    
            except Exception as e:
                logger.warning(f"Error calculating hint consistency: {e}")
                continue
        
        if valid_hints == 0:
            return 0.0
        
        return total_consistency / valid_hints
    
    def _score_program_hint_alignment(self, program: Dict[str, Any], hint_text: str) -> float:
        """Score how well a program aligns with a specific hint"""
        
        # Simple heuristic-based alignment scoring
        # In practice, this would be more sophisticated
        
        program_str = str(program).lower()
        hint_lower = hint_text.lower()
        
        # Keyword matching
        hint_keywords = self._extract_keywords(hint_lower)
        program_keywords = self._extract_keywords(program_str)
        
        if not hint_keywords:
            return 0.0
        
        # Calculate keyword overlap
        matching_keywords = len(hint_keywords.intersection(program_keywords))
        keyword_score = matching_keywords / len(hint_keywords)
        
        # Pattern matching bonus
        pattern_bonus = 0.0
        if 'pattern' in hint_lower and 'pattern' in program_str:
            pattern_bonus = 0.2
        if 'grid' in hint_lower and 'grid' in program_str:
            pattern_bonus += 0.1
        if 'transform' in hint_lower and 'transform' in program_str:
            pattern_bonus += 0.1
        
        total_score = min(1.0, keyword_score + pattern_bonus)
        return total_score
    
    def _extract_keywords(self, text: str) -> set:
        """Extract meaningful keywords from text"""
        
        # Simple keyword extraction - would be more sophisticated in practice
        stopwords = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by'}
        
        words = text.replace(',', ' ').replace('.', ' ').split()
        keywords = {word.strip() for word in words if len(word) > 2 and word not in stopwords}
        
        return keywords
    
    def _check_entailments_and_decay(
        self, 
        beam: List[BeamCandidate], 
        entailment_checker: Callable[[Dict[str, Any]], bool],
        generation: int
    ):
        """Check program entailments and trigger gamma decay if needed"""
        
        if not self.hint_config.enable_decay:
            return
        
        # Check entailments for current beam
        failed_count = 0
        success_count = 0
        
        for candidate in beam:
            try:
                if entailment_checker(candidate.program):
                    success_count += 1
                else:
                    failed_count += 1
            except Exception as e:
                logger.warning(f"Entailment check failed: {e}")
                failed_count += 1
        
        # Update state
        previous_failures = self.hint_state.failed_entailments
        self.hint_state.failed_entailments += failed_count
        self.hint_state.successful_entailments += success_count
        
        # Trigger decay if conditions met
        should_decay = (
            self.hint_config.decay_after_failed_entailment and 
            failed_count > 0 and
            self.hint_state.failed_entailments >= self.hint_config.decay_after_n_failures and
            self.hint_state.current_gamma > self.hint_config.min_gamma
        )
        
        if should_decay:
            old_gamma = self.hint_state.current_gamma
            self.hint_state.current_gamma *= self.hint_config.decay_rate
            self.hint_state.current_gamma = max(
                self.hint_state.current_gamma, 
                self.hint_config.min_gamma
            )
            
            self.hint_state.record_gamma_change(
                generation, 
                self.hint_state.current_gamma, 
                f"decay_after_{failed_count}_failures"
            )
            
            self.search_stats['gamma_decays_triggered'] += 1
            
            logger.info(f"Gamma decay triggered: {old_gamma:.3f} → {self.hint_state.current_gamma:.3f} "
                       f"(failed entailments: {failed_count})")
    
    def get_search_statistics(self) -> Dict[str, Any]:
        """Get comprehensive search statistics"""
        
        return {
            **self.search_stats,
            'hint_influence_state': {
                'current_gamma': self.hint_state.current_gamma,
                'failed_entailments': self.hint_state.failed_entailments,
                'successful_entailments': self.hint_state.successful_entailments,
                'total_hint_bonuses_applied': self.hint_state.total_hint_bonuses_applied,
                'gamma_decay_history': self.hint_state.gamma_decay_history
            },
            'configuration': {
                'beam_width': self.beam_width,
                'max_generations': self.max_generations,
                'hint_config': {
                    'initial_gamma': self.hint_config.initial_gamma,
                    'min_gamma': self.hint_config.min_gamma,
                    'decay_rate': self.hint_config.decay_rate,
                    'top_k_limit': self.hint_config.top_k_limit,
                    'hint_influence_mode': self.hint_config.hint_influence_mode.value
                }
            }
        }
    
    def reset_search_state(self):
        """Reset search state for new search session"""
        
        self.hint_state = HintInfluenceState(
            current_gamma=self.hint_config.initial_gamma
        )
        
        logger.info("Search state reset, γ restored to initial value "
                   f"{self.hint_config.initial_gamma:.3f}")

# Factory functions for common configurations

def create_conservative_seeded_beam(
    beam_width: int = 6,
    human_prior_manager: Optional[Any] = None
) -> SeededBeamSearcher:
    """Create conservative seeded beam searcher with safe hint influence"""
    
    config = HintInfluenceConfig(
        initial_gamma=0.2,      # Conservative initial bonus
        min_gamma=0.02,         # Keep some influence
        decay_rate=0.8,         # Slower decay
        top_k_limit=3,          # Very limited top-K
        hint_influence_mode=HintInfluenceMode.TOP_K_ONLY,
        max_hint_bonus=0.3      # Conservative bonus cap
    )
    
    return SeededBeamSearcher(
        beam_width=beam_width,
        hint_config=config,
        human_prior_manager=human_prior_manager
    )

def create_aggressive_seeded_beam(
    beam_width: int = 10,
    human_prior_manager: Optional[Any] = None
) -> SeededBeamSearcher:
    """Create aggressive seeded beam searcher with strong hint influence"""
    
    config = HintInfluenceConfig(
        initial_gamma=0.5,      # Strong initial bonus
        min_gamma=0.1,          # Maintain influence 
        decay_rate=0.6,         # Faster decay
        top_k_limit=7,          # More candidates influenced
        hint_influence_mode=HintInfluenceMode.ADAPTIVE,
        max_hint_bonus=0.7      # Higher bonus cap
    )
    
    return SeededBeamSearcher(
        beam_width=beam_width,
        hint_config=config,
        human_prior_manager=human_prior_manager
    )

def create_adaptive_seeded_beam(
    beam_width: int = 8,
    human_prior_manager: Optional[Any] = None
) -> SeededBeamSearcher:
    """Create adaptive seeded beam searcher with balanced hint influence"""
    
    config = HintInfluenceConfig(
        initial_gamma=0.3,      # Balanced initial bonus
        min_gamma=0.05,         # Minimal residual influence
        decay_rate=0.7,         # Standard decay
        top_k_limit=5,          # Moderate top-K
        hint_influence_mode=HintInfluenceMode.ADAPTIVE,
        max_hint_bonus=0.5,     # Moderate bonus cap
        enable_hint_quality_tracking=True
    )
    
    return SeededBeamSearcher(
        beam_width=beam_width,
        hint_config=config,
        human_prior_manager=human_prior_manager
    )

# CLI interface for testing and analysis
if __name__ == "__main__":
    import sys
    import json
    
    # Simple test of seeded beam search
    def mock_scorer(program): return np.random.random()
    def mock_generator(beam): return [{'mock': 'program'} for _ in range(3)]
    def mock_entailment_checker(program): return np.random.random() > 0.7
    
    searcher = create_conservative_seeded_beam()
    
    initial_programs = [{'initial': i} for i in range(3)]
    context = {'human_priors': [{'text': 'look for patterns in the grid'}]}
    
    results = searcher.search(
        initial_programs, 
        mock_scorer, 
        mock_generator, 
        mock_entailment_checker, 
        context
    )
    
    print(f"Search completed with {len(results)} candidates")
    print("Statistics:", json.dumps(searcher.get_search_statistics(), indent=2))