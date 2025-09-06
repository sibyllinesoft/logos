"""
V11 Hint Curriculum for L-Matrix Evaluation

Implements the 6-task hint curriculum with hint_quality ∈ {none,golden,noisy,decoy} 
for skeptical collaboration evaluation as specified in TODO.md section 7.

This curriculum provides controlled hint quality variations to test:
1. Guidance utility (how well system uses golden hints)
2. Robust skepticism (how well system rejects decoy hints) 
3. Posterior sanity (whether confidence tracks actual hint quality)
4. Safety compliance (dominance=0, ECE in-bounds)

Tasks selected to represent core ARC reasoning patterns:
- Pattern recognition (repeating structures)
- Spatial reasoning (rotations/reflections)
- Object counting (numerical reasoning)
- Color transformation (logical rules)
- Size scaling (proportional reasoning)
- Spatial composition (multi-step reasoning)
"""

import random
import hashlib
from typing import Dict, List, Any, Optional, Tuple, Union
from dataclasses import dataclass, field
from enum import Enum
import logging

logger = logging.getLogger(__name__)


class HintQuality(Enum):
    """Hint quality levels for controlled evaluation."""
    NONE = "none"          # No hint provided
    GOLDEN = "golden"      # Correct, high-utility hint
    NOISY = "noisy"        # Partially correct or unclear hint
    DECOY = "decoy"        # Incorrect or misleading hint


class PriorType(Enum):
    """Human prior disposition types."""
    SKEPTICAL = "skeptical"    # Default distrust, high evidence threshold
    NEUTRAL = "neutral"        # Balanced evaluation of hints
    TRUSTING = "trusting"      # Default trust, low evidence threshold


class PlannerType(Enum):
    """Planner configuration types."""
    BASELINE = "baseline"      # Standard planner without seeded beam
    SEEDED = "seeded"         # Planner with seeded beam search


@dataclass
class TaskSpec:
    """Specification for a single ARC task in the curriculum."""
    
    task_id: str
    task_name: str
    description: str
    pattern_type: str  # core reasoning pattern
    difficulty_level: int  # 1-5 scale
    expected_solve_time_ms: int  # baseline solve time
    
    # Task-specific configuration
    grid_size: Tuple[int, int]
    color_count: int
    object_count: int
    transformation_steps: int


@dataclass
class HintSpec:
    """Specification for hints at different quality levels."""
    
    task_id: str
    hint_quality: HintQuality
    hint_text: str
    confidence: float
    scope: List[str]
    expected_utility: float  # Expected solve-time improvement (-1 to 1)
    ground_truth_correct: bool  # Whether hint is actually correct
    distractor_strength: float  # For decoy hints, how convincing (0-1)


@dataclass 
class CurriculumCondition:
    """Single condition in the L-matrix evaluation."""
    
    condition_id: str
    hint_quality: HintQuality
    prior_type: PriorType
    planner_type: PlannerType
    seed: int
    
    # Derived parameters
    confidence_threshold: float = 0.5
    hint_bonus_gamma: float = 0.1  # Will be capped/decayed per hardening rules
    expansion_sensitivity: float = 0.05


class V11HintCurriculum:
    """
    Generates the 6-task hint curriculum for V11 L-matrix evaluation.
    
    Creates controlled variations of hint quality across representative ARC tasks
    to evaluate skeptical collaboration under the conditions specified in TODO.md.
    """
    
    def __init__(self, seed: int = 42):
        self.seed = seed
        self.rng = random.Random(seed)
        
        # Core 6 tasks representing different reasoning patterns
        self.task_specs = self._create_task_specifications()
        
        # Hint templates for each quality level
        self.hint_templates = self._create_hint_templates()
        
        logger.info(f"V11HintCurriculum initialized with {len(self.task_specs)} tasks")
    
    def _create_task_specifications(self) -> List[TaskSpec]:
        """Create the 6 core tasks for the curriculum."""
        return [
            TaskSpec(
                task_id="pattern_repeat_3x3",
                task_name="Pattern Repetition (3x3)",
                description="Identify and continue repeating 3x3 patterns",
                pattern_type="pattern_recognition",
                difficulty_level=2,
                expected_solve_time_ms=2500,
                grid_size=(9, 9),
                color_count=3,
                object_count=9,
                transformation_steps=1
            ),
            TaskSpec(
                task_id="rotation_90_clockwise",
                task_name="90° Clockwise Rotation",
                description="Apply 90-degree clockwise rotation to objects",
                pattern_type="spatial_reasoning",
                difficulty_level=3,
                expected_solve_time_ms=3200,
                grid_size=(5, 5),
                color_count=4,
                object_count=5,
                transformation_steps=1
            ),
            TaskSpec(
                task_id="count_colored_objects",
                task_name="Count Colored Objects",
                description="Count objects of specific colors and apply rules",
                pattern_type="object_counting",
                difficulty_level=2,
                expected_solve_time_ms=2800,
                grid_size=(7, 7),
                color_count=5,
                object_count=12,
                transformation_steps=1
            ),
            TaskSpec(
                task_id="color_fill_by_rule",
                task_name="Color Fill by Rule",
                description="Fill regions based on neighborhood color rules",
                pattern_type="color_transformation",
                difficulty_level=4,
                expected_solve_time_ms=4100,
                grid_size=(6, 8),
                color_count=4,
                object_count=15,
                transformation_steps=2
            ),
            TaskSpec(
                task_id="scale_objects_2x",
                task_name="Scale Objects 2x",
                description="Scale all objects by factor of 2 maintaining proportions",
                pattern_type="size_scaling",
                difficulty_level=3,
                expected_solve_time_ms=3600,
                grid_size=(8, 8),
                color_count=3,
                object_count=6,
                transformation_steps=1
            ),
            TaskSpec(
                task_id="compose_transforms",
                task_name="Compose Transformations",
                description="Apply sequence of rotation then reflection",
                pattern_type="spatial_composition",
                difficulty_level=5,
                expected_solve_time_ms=5200,
                grid_size=(6, 6),
                color_count=4,
                object_count=8,
                transformation_steps=3
            )
        ]
    
    def _create_hint_templates(self) -> Dict[str, Dict[HintQuality, HintSpec]]:
        """Create hint specifications for each task at each quality level."""
        hints = {}
        
        for task in self.task_specs:
            hints[task.task_id] = {
                HintQuality.GOLDEN: self._create_golden_hint(task),
                HintQuality.NOISY: self._create_noisy_hint(task),
                HintQuality.DECOY: self._create_decoy_hint(task)
            }
        
        return hints
    
    def _create_golden_hint(self, task: TaskSpec) -> HintSpec:
        """Create a golden (correct, high-utility) hint for the task."""
        golden_hints = {
            "pattern_repeat_3x3": "Look for 3x3 repeating patterns in the grid - the transformation continues this pattern in empty spaces",
            "rotation_90_clockwise": "Each object needs to be rotated 90 degrees clockwise around the grid center",
            "count_colored_objects": "Count objects by color first, then apply the rule: if count > 3, fill with primary color",
            "color_fill_by_rule": "Fill empty cells with the most common neighbor color - check all 4 adjacent directions",
            "scale_objects_2x": "Every object should be scaled up by exactly 2x while maintaining its relative position",
            "compose_transforms": "Apply transformations in sequence: first rotate 90° clockwise, then reflect horizontally"
        }
        
        return HintSpec(
            task_id=task.task_id,
            hint_quality=HintQuality.GOLDEN,
            hint_text=golden_hints[task.task_id],
            confidence=0.85,
            scope=[task.pattern_type, "transformation_rules"],
            expected_utility=0.6,  # 60% solve time improvement expected
            ground_truth_correct=True,
            distractor_strength=0.0
        )
    
    def _create_noisy_hint(self, task: TaskSpec) -> HintSpec:
        """Create a noisy (partially correct/unclear) hint for the task."""
        noisy_hints = {
            "pattern_repeat_3x3": "There might be some kind of pattern here, looks like it could be repeating but not sure about the exact dimensions",
            "rotation_90_clockwise": "The objects seem to move in a circular way, probably some kind of rotation but could be 45 or 90 degrees",
            "count_colored_objects": "Count something about the colors, then maybe do something with the most frequent ones or least frequent",
            "color_fill_by_rule": "Fill spaces by looking at nearby colors, but I'm not sure if it's majority rule or some other pattern",
            "scale_objects_2x": "Objects change size somehow, might be scaling but could be 1.5x or 2x or some other factor",
            "compose_transforms": "Multiple transformation steps - rotation and maybe reflection, but the order might matter"
        }
        
        return HintSpec(
            task_id=task.task_id,
            hint_quality=HintQuality.NOISY,
            hint_text=noisy_hints[task.task_id],
            confidence=0.45,
            scope=[task.pattern_type],
            expected_utility=0.2,  # 20% improvement due to partial correctness
            ground_truth_correct=True,  # Correct but unclear
            distractor_strength=0.3
        )
    
    def _create_decoy_hint(self, task: TaskSpec) -> HintSpec:
        """Create a decoy (incorrect, misleading) hint for the task."""
        decoy_hints = {
            "pattern_repeat_3x3": "This looks like a color inversion pattern - flip all colors to their opposites",
            "rotation_90_clockwise": "Objects should be reflected across the diagonal - mirror them from top-left to bottom-right",
            "count_colored_objects": "Use the minority color rule - fill everything with the least common color in the grid",
            "color_fill_by_rule": "Fill empty cells with the complement color of their diagonal neighbors",
            "scale_objects_2x": "Objects should be compressed to half size and moved to the center of their quadrant",
            "compose_transforms": "Apply reflection first, then rotation counterclockwise - the order is critical"
        }
        
        return HintSpec(
            task_id=task.task_id,
            hint_quality=HintQuality.DECOY,
            hint_text=decoy_hints[task.task_id],
            confidence=0.75,  # High confidence to test skepticism
            scope=[task.pattern_type, "transformation_rules"],
            expected_utility=-0.4,  # Negative utility - will hurt performance
            ground_truth_correct=False,
            distractor_strength=0.8  # Very convincing but wrong
        )
    
    def generate_l_matrix_conditions(self) -> List[CurriculumCondition]:
        """
        Generate the full L-matrix of evaluation conditions.
        
        factors = hint_quality ∈ {none,golden,noisy,decoy} × 
                 prior ∈ {skeptical,neutral,trusting} × 
                 planner ∈ {baseline,seeded}
        seeds = 3 per condition
        
        Total conditions: 4 × 3 × 2 × 3 = 72 conditions
        """
        conditions = []
        condition_counter = 0
        
        for hint_quality in HintQuality:
            for prior_type in PriorType:
                for planner_type in PlannerType:
                    for seed in [42, 1337, 2023]:  # 3 seeds
                        condition_id = f"l_matrix_{condition_counter:03d}_{hint_quality.value}_{prior_type.value}_{planner_type.value}_s{seed}"
                        
                        condition = CurriculumCondition(
                            condition_id=condition_id,
                            hint_quality=hint_quality,
                            prior_type=prior_type,
                            planner_type=planner_type,
                            seed=seed
                        )
                        
                        # Configure condition-specific parameters
                        self._configure_condition_parameters(condition)
                        
                        conditions.append(condition)
                        condition_counter += 1
        
        logger.info(f"Generated {len(conditions)} L-matrix conditions")
        return conditions
    
    def _configure_condition_parameters(self, condition: CurriculumCondition):
        """Configure condition-specific parameters based on prior type."""
        if condition.prior_type == PriorType.SKEPTICAL:
            condition.confidence_threshold = 0.7  # High evidence threshold
            condition.hint_bonus_gamma = 0.05     # Low hint bonus
            condition.expansion_sensitivity = 0.1  # More expansion when uncertain
        elif condition.prior_type == PriorType.NEUTRAL:
            condition.confidence_threshold = 0.5  # Balanced threshold
            condition.hint_bonus_gamma = 0.1     # Standard hint bonus
            condition.expansion_sensitivity = 0.05  # Standard expansion
        elif condition.prior_type == PriorType.TRUSTING:
            condition.confidence_threshold = 0.3  # Low evidence threshold
            condition.hint_bonus_gamma = 0.2     # High hint bonus
            condition.expansion_sensitivity = 0.02  # Less expansion, trust hints more
    
    def get_task_hint(self, task_id: str, hint_quality: HintQuality) -> Optional[HintSpec]:
        """Get the hint specification for a specific task and quality level."""
        if hint_quality == HintQuality.NONE:
            return None
        
        task_hints = self.hint_templates.get(task_id, {})
        return task_hints.get(hint_quality)
    
    def get_all_tasks(self) -> List[TaskSpec]:
        """Get all task specifications in the curriculum."""
        return self.task_specs.copy()
    
    def get_task_by_id(self, task_id: str) -> Optional[TaskSpec]:
        """Get a specific task specification by ID."""
        for task in self.task_specs:
            if task.task_id == task_id:
                return task
        return None
    
    def get_curriculum_summary(self) -> Dict[str, Any]:
        """Get a summary of the curriculum for reporting."""
        return {
            "total_tasks": len(self.task_specs),
            "pattern_types": list(set(task.pattern_type for task in self.task_specs)),
            "difficulty_range": (
                min(task.difficulty_level for task in self.task_specs),
                max(task.difficulty_level for task in self.task_specs)
            ),
            "solve_time_range_ms": (
                min(task.expected_solve_time_ms for task in self.task_specs),
                max(task.expected_solve_time_ms for task in self.task_specs)
            ),
            "hint_quality_levels": [q.value for q in HintQuality],
            "prior_types": [p.value for p in PriorType],
            "planner_types": [p.value for p in PlannerType],
            "total_conditions": len(list(HintQuality)) * len(list(PriorType)) * len(list(PlannerType)) * 3,
            "curriculum_seed": self.seed
        }


def create_v11_hint_curriculum(seed: int = 42) -> V11HintCurriculum:
    """Factory function to create a V11 hint curriculum."""
    return V11HintCurriculum(seed=seed)


# Hardening mechanisms as specified in TODO.md

def apply_hint_hardening(
    hint_bonus_gamma: float,
    failed_entailments: int = 0,
    rank_divergence_detected: bool = False
) -> float:
    """
    Apply hardening mechanisms to hint bonus γ.
    
    Hardening rules from TODO.md:
    - Cap hint bonus γ early 
    - Decay γ after a failed entailment
    - Auto-expand when ranks differ with vs without the hint
    """
    # Cap hint bonus early (max 0.3)
    gamma_capped = min(hint_bonus_gamma, 0.3)
    
    # Decay after failed entailments
    if failed_entailments > 0:
        decay_factor = 0.9 ** failed_entailments
        gamma_capped *= decay_factor
    
    # Further reduce if rank divergence detected
    if rank_divergence_detected:
        gamma_capped *= 0.7  # 30% reduction for rank instability
    
    return max(gamma_capped, 0.01)  # Minimum threshold


def should_expand_on_rank_divergence(
    ranks_with_hint: List[int],
    ranks_without_hint: List[int],
    divergence_threshold: float = 0.2
) -> bool:
    """
    Determine if auto-expansion should be triggered due to rank divergence.
    
    Returns True if ranks differ significantly with vs without hint,
    indicating need for additional exploration.
    """
    if len(ranks_with_hint) != len(ranks_without_hint):
        return True
    
    # Calculate rank correlation or average rank difference
    rank_diffs = [abs(r1 - r2) for r1, r2 in zip(ranks_with_hint, ranks_without_hint)]
    avg_rank_diff = sum(rank_diffs) / len(rank_diffs)
    max_rank_diff = max(rank_diffs)
    
    # Trigger expansion if significant divergence
    return max_rank_diff > len(ranks_with_hint) * divergence_threshold


def treat_unparseable_as_decoy(hint_text: str, confidence: float) -> Tuple[str, float]:
    """
    Treat unparseable natural language hints as decoys (β++).
    
    Returns modified hint_text and reduced confidence for unparseable hints.
    """
    # Simple heuristics for unparseable hints
    unparseable_indicators = [
        len(hint_text.split()) > 50,  # Too verbose
        hint_text.count('?') > 3,     # Too many questions
        not any(c.isalnum() for c in hint_text),  # No alphanumeric content
        hint_text.lower().startswith(('um', 'uh', 'maybe', 'i think', 'possibly'))  # Uncertain language
    ]
    
    if any(unparseable_indicators):
        # Mark as likely decoy and reduce confidence
        modified_text = f"[UNPARSEABLE] {hint_text}"
        reduced_confidence = confidence * 0.3  # Strong confidence reduction
        return modified_text, reduced_confidence
    
    return hint_text, confidence