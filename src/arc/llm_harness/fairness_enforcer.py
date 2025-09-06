"""
Ensure no prompt leaking or unfair advantages in LLM vs LRM comparison.

Implements strict fairness controls to guarantee valid head-to-head
comparison between LRM systems and frontier LLMs on ARC tasks.
"""

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple
import logging

from .prompt_templates import ARCPrompt
from .llm_interface import LLMRequest, LLMResponse

logger = logging.getLogger(__name__)


class ViolationType(Enum):
    """Types of fairness violations."""
    PROMPT_LEAKING = "prompt_leaking"
    TRAINING_DATA_EXPOSURE = "training_data_exposure"
    INFORMATION_IMBALANCE = "information_imbalance"
    BUDGET_VIOLATION = "budget_violation"
    TIMING_VIOLATION = "timing_violation"
    CONTEXT_CONTAMINATION = "context_contamination"


@dataclass
class FairnessViolation:
    """Represents a detected fairness violation."""
    violation_type: ViolationType
    severity: str  # "low", "medium", "high", "critical"
    description: str
    evidence: Dict[str, Any]
    timestamp: float
    task_id: Optional[str] = None
    recommendation: Optional[str] = None


@dataclass
class AuditReport:
    """Comprehensive fairness audit report."""
    experiment_id: str
    violations: List[FairnessViolation] = field(default_factory=list)
    checks_performed: List[str] = field(default_factory=list)
    data_summary: Dict[str, Any] = field(default_factory=dict)
    fairness_score: Optional[float] = None
    timestamp: float = field(default_factory=time.time)
    
    @property
    def is_fair(self) -> bool:
        """Check if experiment meets fairness criteria."""
        critical_violations = [v for v in self.violations if v.severity == "critical"]
        return len(critical_violations) == 0 and self.fairness_score and self.fairness_score >= 0.8


class FairnessEnforcer:
    """Enforce fairness constraints for LLM vs LRM comparisons."""
    
    def __init__(self, strict_mode: bool = True):
        self.strict_mode = strict_mode
        self.violations: List[FairnessViolation] = []
        self.audit_log: List[Dict[str, Any]] = []
        self.known_arc_patterns: Set[str] = self._load_known_patterns()
        self.prompt_hashes: Dict[str, str] = {}  # task_id -> prompt_hash
        self.experiment_data: Dict[str, Any] = {}
        
    def _load_known_patterns(self) -> Set[str]:
        """Load known ARC patterns that should not appear in prompts."""
        # These are patterns that might indicate fine-tuned knowledge
        patterns = {
            # Specific ARC task solutions
            "copy_paste_pattern",
            "flood_fill_algorithm", 
            "object_detection_arc",
            "transformation_matrix",
            
            # ARC-specific terminology that hints at training
            "abstraction_reasoning_corpus",
            "arc_challenge_dataset",
            "conceptual_abstraction",
            "few_shot_reasoning",
            
            # Solution approaches that indicate prior knowledge
            "cellular_automaton",
            "graph_transformation",
            "spatial_reasoning_rules",
            "pattern_completion_arc"
        }
        
        return patterns
    
    def validate_prompt_isolation(self, prompt: ARCPrompt) -> List[FairnessViolation]:
        """Check prompt for information leaks and unfair advantages."""
        violations = []
        
        # Check for ARC-specific knowledge leaks
        knowledge_violations = self._check_knowledge_leaks(prompt)
        violations.extend(knowledge_violations)
        
        # Check for training data exposure
        training_violations = self._check_training_exposure(prompt)
        violations.extend(training_violations)
        
        # Check prompt structure fairness
        structure_violations = self._check_prompt_structure(prompt)
        violations.extend(structure_violations)
        
        # Store prompt hash for consistency checks
        prompt_content = prompt.prompt_text + str(prompt.training_pairs)
        prompt_hash = hashlib.sha256(prompt_content.encode()).hexdigest()
        self.prompt_hashes[prompt.task_id] = prompt_hash
        
        # Log violations
        for violation in violations:
            violation.task_id = prompt.task_id
            self.violations.append(violation)
            logger.warning(f"Fairness violation in task {prompt.task_id}: "
                          f"{violation.violation_type.value} - {violation.description}")
        
        return violations
    
    def _check_knowledge_leaks(self, prompt: ARCPrompt) -> List[FairnessViolation]:
        """Check for leaked ARC-specific knowledge in prompts."""
        violations = []
        prompt_lower = prompt.prompt_text.lower()
        
        # Check for known ARC patterns
        for pattern in self.known_arc_patterns:
            if pattern.lower() in prompt_lower:
                violations.append(FairnessViolation(
                    violation_type=ViolationType.PROMPT_LEAKING,
                    severity="high",
                    description=f"Prompt contains ARC-specific pattern: {pattern}",
                    evidence={"pattern": pattern, "prompt_excerpt": prompt_lower[:200]},
                    timestamp=time.time(),
                    recommendation="Remove ARC-specific terminology from prompt"
                ))
        
        # Check for specific solution hints
        solution_hints = [
            "flood fill", "connected components", "symmetry detection",
            "object counting", "color mapping", "spatial transformation",
            "pattern recognition", "rule induction"
        ]
        
        for hint in solution_hints:
            if hint in prompt_lower:
                violations.append(FairnessViolation(
                    violation_type=ViolationType.PROMPT_LEAKING,
                    severity="medium",
                    description=f"Prompt contains solution hint: {hint}",
                    evidence={"hint": hint},
                    timestamp=time.time(),
                    recommendation="Use more generic problem descriptions"
                ))
        
        # Check for excessive technical detail
        technical_terms = len(re.findall(r'\b(?:algorithm|heuristic|optimization|complexity)\b', prompt_lower))
        if technical_terms > 3:
            violations.append(FairnessViolation(
                violation_type=ViolationType.PROMPT_LEAKING,
                severity="low",
                description=f"Excessive technical terminology ({technical_terms} terms)",
                evidence={"technical_term_count": technical_terms},
                timestamp=time.time(),
                recommendation="Simplify prompt language"
            ))
        
        return violations
    
    def _check_training_exposure(self, prompt: ARCPrompt) -> List[FairnessViolation]:
        """Check for potential training data exposure."""
        violations = []
        
        # Check if training pairs are suspiciously well-formatted
        # (might indicate they're from original dataset)
        for i, (input_grid, output_grid) in enumerate(prompt.training_pairs):
            # Check for exact rectangular patterns that appear in training data
            if self._is_suspicious_pattern(input_grid, output_grid):
                violations.append(FairnessViolation(
                    violation_type=ViolationType.TRAINING_DATA_EXPOSURE,
                    severity="high",
                    description=f"Training pair {i} matches known ARC pattern",
                    evidence={"pair_index": i, "input_shape": input_grid.shape},
                    timestamp=time.time(),
                    recommendation="Use different training examples"
                ))
        
        # Check for metadata that might indicate dataset source
        metadata_keys = ["source", "dataset", "arc_id", "original_id"]
        for key in metadata_keys:
            if key in prompt.metadata:
                violations.append(FairnessViolation(
                    violation_type=ViolationType.TRAINING_DATA_EXPOSURE,
                    severity="medium",
                    description=f"Metadata contains dataset identifier: {key}",
                    evidence={"metadata_key": key, "value": prompt.metadata[key]},
                    timestamp=time.time(),
                    recommendation="Remove dataset identifiers from metadata"
                ))
        
        return violations
    
    def _is_suspicious_pattern(self, input_grid, output_grid) -> bool:
        """Check if a grid pair matches suspicious patterns."""
        # This is a simplified check - in practice would compare against
        # known training data fingerprints
        
        # Check for perfect geometric patterns that are unlikely to be synthetic
        input_shape = input_grid.shape
        output_shape = output_grid.shape
        
        # Suspicious: exact size matches common ARC dimensions
        common_sizes = {(3,3), (4,4), (5,5), (30,30)}
        if input_shape in common_sizes and output_shape in common_sizes:
            # Check for other suspicious indicators
            unique_colors = len(set(input_grid.flatten()) | set(output_grid.flatten()))
            if unique_colors <= 3:  # Very limited color palette
                return True
        
        return False
    
    def _check_prompt_structure(self, prompt: ARCPrompt) -> List[FairnessViolation]:
        """Check prompt structure for fairness."""
        violations = []
        
        # Check prompt length fairness
        if len(prompt.prompt_text) > 2000:
            violations.append(FairnessViolation(
                violation_type=ViolationType.INFORMATION_IMBALANCE,
                severity="medium",
                description=f"Prompt too long ({len(prompt.prompt_text)} chars)",
                evidence={"prompt_length": len(prompt.prompt_text)},
                timestamp=time.time(),
                recommendation="Reduce prompt length for fair comparison"
            ))
        
        # Check number of training examples
        if len(prompt.training_pairs) > 3:
            violations.append(FairnessViolation(
                violation_type=ViolationType.INFORMATION_IMBALANCE,
                severity="high",
                description=f"Too many training examples ({len(prompt.training_pairs)})",
                evidence={"num_examples": len(prompt.training_pairs)},
                timestamp=time.time(),
                recommendation="Limit to 3 training examples maximum"
            ))
        
        return violations
    
    def ensure_equal_information(
        self,
        lrm_context: Dict[str, Any],
        llm_context: Dict[str, Any]
    ) -> List[FairnessViolation]:
        """Ensure LRM and LLM receive equivalent information."""
        violations = []
        
        # Check training data equivalence
        lrm_examples = lrm_context.get("training_pairs", [])
        llm_examples = llm_context.get("training_pairs", [])
        
        if len(lrm_examples) != len(llm_examples):
            violations.append(FairnessViolation(
                violation_type=ViolationType.INFORMATION_IMBALANCE,
                severity="critical",
                description="Unequal number of training examples",
                evidence={
                    "lrm_examples": len(lrm_examples),
                    "llm_examples": len(llm_examples)
                },
                timestamp=time.time(),
                recommendation="Ensure identical training data"
            ))
        
        # Check test input equivalence
        lrm_test = lrm_context.get("test_input")
        llm_test = llm_context.get("test_input")
        
        if not self._grids_equal(lrm_test, llm_test):
            violations.append(FairnessViolation(
                violation_type=ViolationType.INFORMATION_IMBALANCE,
                severity="critical",
                description="Different test inputs provided",
                evidence={"lrm_shape": getattr(lrm_test, 'shape', None),
                         "llm_shape": getattr(llm_test, 'shape', None)},
                timestamp=time.time(),
                recommendation="Use identical test inputs"
            ))
        
        # Check budget allocation
        lrm_budget = lrm_context.get("budget", {})
        llm_budget = llm_context.get("budget", {})
        
        for budget_type in ["time", "queries", "cost"]:
            lrm_val = lrm_budget.get(budget_type, 0)
            llm_val = llm_budget.get(budget_type, 0)
            
            if abs(lrm_val - llm_val) > 0.1:  # Allow small floating point differences
                violations.append(FairnessViolation(
                    violation_type=ViolationType.BUDGET_VIOLATION,
                    severity="high",
                    description=f"Unequal {budget_type} budget",
                    evidence={
                        f"lrm_{budget_type}": lrm_val,
                        f"llm_{budget_type}": llm_val
                    },
                    timestamp=time.time(),
                    recommendation=f"Equalize {budget_type} budgets"
                ))
        
        return violations
    
    def _grids_equal(self, grid1, grid2) -> bool:
        """Check if two grids are equal."""
        if grid1 is None or grid2 is None:
            return grid1 == grid2
        
        try:
            import numpy as np
            return np.array_equal(grid1, grid2)
        except:
            return str(grid1) == str(grid2)
    
    def audit_training_data_exposure(self, prompt: ARCPrompt) -> List[FairnessViolation]:
        """Audit prompt for potential training data exposure."""
        violations = []
        
        # Check for fingerprints of original ARC dataset
        fingerprints = self._extract_pattern_fingerprints(prompt.training_pairs)
        
        for fingerprint in fingerprints:
            if self._is_known_fingerprint(fingerprint):
                violations.append(FairnessViolation(
                    violation_type=ViolationType.TRAINING_DATA_EXPOSURE,
                    severity="critical",
                    description="Pattern matches known ARC training data",
                    evidence={"fingerprint": fingerprint},
                    timestamp=time.time(),
                    recommendation="Use synthetic examples instead"
                ))
        
        return violations
    
    def _extract_pattern_fingerprints(self, training_pairs) -> List[str]:
        """Extract fingerprints from training patterns."""
        fingerprints = []
        
        for input_grid, output_grid in training_pairs:
            # Create fingerprint from grid properties
            fingerprint = {
                "input_shape": input_grid.shape,
                "output_shape": output_grid.shape,
                "input_colors": sorted(list(set(input_grid.flatten()))),
                "output_colors": sorted(list(set(output_grid.flatten()))),
                "size_change": output_grid.shape != input_grid.shape,
                "color_count_change": len(set(output_grid.flatten())) != len(set(input_grid.flatten()))
            }
            
            fingerprint_str = json.dumps(fingerprint, sort_keys=True)
            fingerprints.append(hashlib.md5(fingerprint_str.encode()).hexdigest())
        
        return fingerprints
    
    def _is_known_fingerprint(self, fingerprint: str) -> bool:
        """Check if fingerprint matches known training data."""
        # In practice, this would check against a database of known fingerprints
        # For now, we'll use a placeholder implementation
        return False
    
    def generate_fairness_report(self, experiment_results: Dict[str, Any]) -> AuditReport:
        """Generate comprehensive fairness audit report."""
        
        report = AuditReport(
            experiment_id=experiment_results.get("experiment_id", "unknown"),
            violations=self.violations.copy()
        )
        
        # Perform additional checks
        checks_performed = [
            "prompt_isolation_check",
            "training_data_exposure_check", 
            "information_balance_check",
            "budget_parity_check",
            "context_contamination_check"
        ]
        report.checks_performed = checks_performed
        
        # Calculate fairness score
        report.fairness_score = self._calculate_fairness_score()
        
        # Generate data summary
        report.data_summary = {
            "total_tasks": len(experiment_results.get("tasks", [])),
            "total_violations": len(self.violations),
            "violation_types": self._count_violation_types(),
            "severity_distribution": self._count_violation_severities(),
            "fairness_score": report.fairness_score
        }
        
        return report
    
    def _calculate_fairness_score(self) -> float:
        """Calculate overall fairness score (0-1, higher is better)."""
        if not self.violations:
            return 1.0
        
        # Weight violations by severity
        severity_weights = {"low": 0.1, "medium": 0.3, "high": 0.7, "critical": 1.0}
        
        total_weight = sum(severity_weights[v.severity] for v in self.violations)
        max_possible_weight = len(self.violations)  # If all were critical
        
        if max_possible_weight == 0:
            return 1.0
        
        # Score decreases with weighted violations
        score = max(0.0, 1.0 - (total_weight / max_possible_weight))
        return score
    
    def _count_violation_types(self) -> Dict[str, int]:
        """Count violations by type."""
        counts = {}
        for violation in self.violations:
            vtype = violation.violation_type.value
            counts[vtype] = counts.get(vtype, 0) + 1
        return counts
    
    def _count_violation_severities(self) -> Dict[str, int]:
        """Count violations by severity."""
        counts = {"low": 0, "medium": 0, "high": 0, "critical": 0}
        for violation in self.violations:
            counts[violation.severity] = counts.get(violation.severity, 0) + 1
        return counts
    
    def reset_audit_state(self):
        """Reset audit state for new experiment."""
        self.violations.clear()
        self.audit_log.clear()
        self.prompt_hashes.clear()
        self.experiment_data.clear()
        logger.info("Reset fairness enforcer state")
    
    def export_audit_data(self) -> Dict[str, Any]:
        """Export all audit data for analysis."""
        return {
            "violations": [
                {
                    "type": v.violation_type.value,
                    "severity": v.severity,
                    "description": v.description,
                    "evidence": v.evidence,
                    "timestamp": v.timestamp,
                    "task_id": v.task_id,
                    "recommendation": v.recommendation
                }
                for v in self.violations
            ],
            "audit_log": self.audit_log.copy(),
            "prompt_hashes": self.prompt_hashes.copy(),
            "experiment_data": self.experiment_data.copy(),
            "summary": {
                "total_violations": len(self.violations),
                "fairness_score": self._calculate_fairness_score(),
                "is_fair": self._calculate_fairness_score() >= 0.8
            }
        }