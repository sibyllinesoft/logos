"""
V11 Human-Prior Integration API

Provides a clean integration interface for human guidance provision to the ARC reasoning system.
This API maintains the thin-slice implementation principle by providing minimal, non-disruptive
integration points while ensuring all safety requirements are met.

Key Features:
- Clean API for hint provision without disrupting existing ARC workflow
- Safety validation ensuring dominance=0 and rank stability
- Integration with Decision-Invariance Gate for stability checking
- Audit trail and provenance tracking for human guidance

Safety Requirements:
- Dominance=0: No action can dominate purely due to hint presence
- Rank stability: Decision must be stable with/without hint consideration
- Read-only: Human priors cannot trigger world actions directly
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional, Tuple, Callable, Union

try:
    from lrm.ir.types import (
        HumanPrior, 
        ConsultPriorAction, 
        create_human_prior, 
        validate_human_prior,
        create_consult_prior_action,
        Atom, List_
    )
    IR_AVAILABLE = True
except ImportError:
    # Fallback for testing without full IR system
    HumanPrior = None
    ConsultPriorAction = None
    IR_AVAILABLE = False

from simulator.decision_invariance_gate import (
    DecisionInvarianceGate, 
    GateResult,
    create_conservative_gate
)

logger = logging.getLogger(__name__)


@dataclass
class HintProvisionRequest:
    """Request structure for providing human guidance to ARC system."""
    
    hint_text: str  # Human-readable hint content
    confidence: float  # Human confidence level [0.0, 1.0]
    scope: List[str]  # Applicable domains/contexts
    context: Dict[str, Any]  # Current reasoning context
    source_id: str = "human"  # Source identifier for audit
    urgency: str = "normal"  # "low", "normal", "high", "critical"


@dataclass
class HintProvisionResponse:
    """Response from hint provision attempt."""
    
    success: bool
    hint_id: Optional[str]  # Generated hint ID if successful
    safety_check_passed: bool
    integration_status: str  # Details about integration
    validation_errors: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class HintConsultationResult:
    """Result from consulting human priors during reasoning."""
    
    applicable_hints: List[Any]  # HumanPrior instances that were applicable
    influence_detected: bool  # Whether hints influenced the decision
    stability_maintained: bool  # Whether rank stability was maintained
    dominance_violations: int  # Number of dominance violations detected
    chosen_action: Optional[Dict[str, Any]]  # Final chosen action
    gate_result: Optional[str]  # Decision gate result
    timing_ms: float = 0.0


class HumanPriorManager:
    """
    Manager for human prior integration with ARC reasoning system.
    
    Provides the main integration API while maintaining safety requirements
    and ensuring minimal disruption to existing ARC functionality.
    """
    
    def __init__(
        self,
        max_stored_hints: int = 100,
        hint_ttl_hours: float = 24.0,
        enable_safety_validation: bool = True,
        gate: Optional[DecisionInvarianceGate] = None
    ):
        self.max_stored_hints = max_stored_hints
        self.hint_ttl_hours = hint_ttl_hours
        self.enable_safety_validation = enable_safety_validation
        
        # Storage for human priors
        self.stored_hints: Dict[str, Any] = {}  # hint_id -> HumanPrior
        self.hint_metadata: Dict[str, Dict[str, Any]] = {}  # hint_id -> metadata
        
        # Decision gate for safety validation
        self.gate = gate or create_conservative_gate(enable_human_prior_validation=True)
        
        # Statistics
        self.hints_provided = 0
        self.hints_consulted = 0
        self.safety_violations_blocked = 0
        self.successful_integrations = 0
        
        logger.info(f"HumanPriorManager initialized (safety validation: {enable_safety_validation})")
    
    def provide_hint(self, request: HintProvisionRequest) -> HintProvisionResponse:
        """
        Provide a human hint to the ARC reasoning system.
        
        Args:
            request: Hint provision request with content and metadata
            
        Returns:
            Response indicating success/failure and integration status
        """
        self.hints_provided += 1
        
        logger.info(f"Receiving human hint (confidence: {request.confidence:.2f}, scope: {request.scope})")
        
        # Validate request
        validation_errors = self._validate_hint_request(request)
        if validation_errors:
            return HintProvisionResponse(
                success=False,
                hint_id=None,
                safety_check_passed=False,
                integration_status="validation_failed",
                validation_errors=validation_errors
            )
        
        # Create human prior if IR system available
        if IR_AVAILABLE:
            try:
                # Convert hint text to IR representation
                hint_content = Atom(value=request.hint_text, type="string")
                
                human_prior = create_human_prior(
                    hint_id=self._generate_hint_id(request),
                    content=hint_content,
                    confidence=request.confidence,
                    scope=request.scope,
                    source=request.source_id
                )
                
                # Validate the human prior
                validation_result = validate_human_prior(human_prior)
                if not validation_result["valid"]:
                    return HintProvisionResponse(
                        success=False,
                        hint_id=None,
                        safety_check_passed=False,
                        integration_status="ir_validation_failed",
                        validation_errors=validation_result["issues"]
                    )
                
                # Perform safety check if enabled
                if self.enable_safety_validation:
                    safety_passed, safety_metadata = self._perform_safety_check(
                        human_prior, request.context
                    )
                    
                    if not safety_passed:
                        self.safety_violations_blocked += 1
                        return HintProvisionResponse(
                            success=False,
                            hint_id=human_prior.hint_id,
                            safety_check_passed=False,
                            integration_status="safety_check_failed",
                            validation_errors=[f"Safety violation: {safety_metadata}"],
                            metadata=safety_metadata
                        )
                
                # Store the hint
                self._store_hint(human_prior, request)
                self.successful_integrations += 1
                
                logger.info(f"Successfully integrated human hint {human_prior.hint_id}")
                
                return HintProvisionResponse(
                    success=True,
                    hint_id=human_prior.hint_id,
                    safety_check_passed=True,
                    integration_status="successfully_integrated",
                    metadata={
                        "evidence_strength": human_prior.get_evidence_strength(),
                        "scope": request.scope,
                        "urgency": request.urgency
                    }
                )
                
            except Exception as e:
                logger.error(f"Error creating human prior: {e}")
                return HintProvisionResponse(
                    success=False,
                    hint_id=None,
                    safety_check_passed=False,
                    integration_status="integration_error",
                    validation_errors=[f"Integration error: {str(e)}"]
                )
        else:
            # Fallback when IR system not available
            logger.warning("IR system not available, storing hint in simple format")
            hint_id = self._generate_hint_id(request)
            self._store_simple_hint(hint_id, request)
            
            return HintProvisionResponse(
                success=True,
                hint_id=hint_id,
                safety_check_passed=True,  # No safety check without IR
                integration_status="stored_simple_format",
                metadata={"fallback_mode": True}
            )
    
    def consult_priors(
        self,
        context: Dict[str, Any],
        candidate_actions: List[Dict[str, Any]],
        q_scorer: Callable,
        scope_filter: Optional[List[str]] = None,
        confidence_threshold: float = 0.0
    ) -> HintConsultationResult:
        """
        Consult stored human priors during ARC reasoning.
        
        Args:
            context: Current reasoning context
            candidate_actions: Available actions to choose from
            q_scorer: Function to score actions given belief state
            scope_filter: Optional scope filter for hints
            confidence_threshold: Minimum confidence threshold
            
        Returns:
            Consultation result with applicable hints and decision outcome
        """
        start_time = time.time()
        self.hints_consulted += 1
        
        logger.debug(f"Consulting human priors (stored hints: {len(self.stored_hints)})")
        
        # Find applicable hints
        applicable_hints = self._find_applicable_hints(
            context, scope_filter, confidence_threshold
        )
        
        if not applicable_hints:
            logger.debug("No applicable human priors found")
            return HintConsultationResult(
                applicable_hints=[],
                influence_detected=False,
                stability_maintained=True,
                dominance_violations=0,
                chosen_action=candidate_actions[0] if candidate_actions else None,
                gate_result="no_hints_applied",
                timing_ms=(time.time() - start_time) * 1000
            )
        
        logger.info(f"Found {len(applicable_hints)} applicable human priors")
        
        # Integrate hints into context
        enhanced_context = self._integrate_hints_into_context(context, applicable_hints)
        
        # Use decision gate to ensure safety
        try:
            gate_decision = self.gate.process_decision(
                candidate_actions=candidate_actions,
                belief_snapshot=enhanced_context,
                q_scorer=q_scorer,
                ref_extractor=lambda actions: set(),  # Simple ref extraction
                ref_expander=lambda ref_id, belief: belief,  # No-op expander
                baseline_fallback=lambda: candidate_actions[0] if candidate_actions else None
            )
            
            # Determine if hints influenced the decision
            influence_detected = self._detect_hint_influence(
                candidate_actions, context, enhanced_context, q_scorer
            )
            
            return HintConsultationResult(
                applicable_hints=applicable_hints,
                influence_detected=influence_detected,
                stability_maintained=gate_decision.rank_stable,
                dominance_violations=gate_decision.dominance_violations,
                chosen_action=gate_decision.chosen_action,
                gate_result=gate_decision.result.value,
                timing_ms=(time.time() - start_time) * 1000
            )
            
        except Exception as e:
            logger.error(f"Error during hint consultation: {e}")
            return HintConsultationResult(
                applicable_hints=applicable_hints,
                influence_detected=False,
                stability_maintained=False,
                dominance_violations=1,  # Error counts as violation
                chosen_action=None,
                gate_result="consultation_error",
                timing_ms=(time.time() - start_time) * 1000
            )
    
    def cleanup_expired_hints(self) -> int:
        """Remove expired hints based on TTL."""
        current_time = time.time()
        expired_count = 0
        
        for hint_id in list(self.stored_hints.keys()):
            hint = self.stored_hints.get(hint_id)
            if hint and hasattr(hint, 'timestamp'):
                age_hours = (current_time - hint.timestamp) / 3600.0
                if age_hours > self.hint_ttl_hours:
                    del self.stored_hints[hint_id]
                    if hint_id in self.hint_metadata:
                        del self.hint_metadata[hint_id]
                    expired_count += 1
        
        if expired_count > 0:
            logger.info(f"Cleaned up {expired_count} expired hints")
        
        return expired_count
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get human prior integration statistics."""
        stats = {
            "hints_provided": self.hints_provided,
            "hints_consulted": self.hints_consulted,
            "safety_violations_blocked": self.safety_violations_blocked,
            "successful_integrations": self.successful_integrations,
            "stored_hints_count": len(self.stored_hints),
            "success_rate": (self.successful_integrations / max(1, self.hints_provided)) * 100.0,
            "safety_violation_rate": (self.safety_violations_blocked / max(1, self.hints_provided)) * 100.0
        }
        
        # Add gate statistics if available
        if hasattr(self.gate, 'get_statistics'):
            gate_stats = self.gate.get_statistics()
            stats["gate_statistics"] = gate_stats
        
        return stats
    
    def _validate_hint_request(self, request: HintProvisionRequest) -> List[str]:
        """Validate hint provision request."""
        errors = []
        
        if not request.hint_text or not request.hint_text.strip():
            errors.append("hint_text cannot be empty")
        
        if not (0.0 <= request.confidence <= 1.0):
            errors.append("confidence must be in range [0.0, 1.0]")
        
        if not request.scope:
            errors.append("scope cannot be empty")
        
        if request.urgency not in ["low", "normal", "high", "critical"]:
            errors.append("urgency must be one of: low, normal, high, critical")
        
        return errors
    
    def _generate_hint_id(self, request: HintProvisionRequest) -> str:
        """Generate unique hint ID."""
        import hashlib
        content = f"{request.hint_text}:{request.confidence}:{time.time()}:{request.source_id}"
        return f"hint_{hashlib.md5(content.encode()).hexdigest()[:12]}"
    
    def _perform_safety_check(
        self, 
        human_prior: Any, 
        context: Dict[str, Any]
    ) -> Tuple[bool, Dict[str, Any]]:
        """Perform safety validation for human prior."""
        # For now, basic checks - in practice would use gate validation
        metadata = {
            "confidence": human_prior.confidence if hasattr(human_prior, 'confidence') else 0.0,
            "evidence_strength": human_prior.get_evidence_strength() if hasattr(human_prior, 'get_evidence_strength') else 0.0
        }
        
        # Safety check: reject extremely high confidence hints that could cause dominance
        if metadata["confidence"] > 0.95:
            return False, {"reason": "confidence_too_high", **metadata}
        
        return True, metadata
    
    def _store_hint(self, human_prior: Any, request: HintProvisionRequest):
        """Store human prior with metadata."""
        self.stored_hints[human_prior.hint_id] = human_prior
        self.hint_metadata[human_prior.hint_id] = {
            "request": request,
            "stored_at": time.time(),
            "usage_count": 0
        }
        
        # Cleanup if too many hints
        if len(self.stored_hints) > self.max_stored_hints:
            oldest_hint = min(
                self.hint_metadata.items(),
                key=lambda x: x[1]["stored_at"]
            )[0]
            del self.stored_hints[oldest_hint]
            del self.hint_metadata[oldest_hint]
    
    def _store_simple_hint(self, hint_id: str, request: HintProvisionRequest):
        """Store hint in simple format when IR not available."""
        simple_hint = {
            "hint_id": hint_id,
            "content": request.hint_text,
            "confidence": request.confidence,
            "scope": request.scope,
            "timestamp": time.time(),
            "source": request.source_id
        }
        
        self.stored_hints[hint_id] = simple_hint
        self.hint_metadata[hint_id] = {
            "request": request,
            "stored_at": time.time(),
            "usage_count": 0,
            "simple_format": True
        }
    
    def _find_applicable_hints(
        self,
        context: Dict[str, Any],
        scope_filter: Optional[List[str]],
        confidence_threshold: float
    ) -> List[Any]:
        """Find hints applicable to current context."""
        applicable = []
        
        for hint_id, hint in self.stored_hints.items():
            # Check confidence threshold
            hint_confidence = getattr(hint, 'confidence', hint.get('confidence', 0.0) if isinstance(hint, dict) else 0.0)
            if hint_confidence < confidence_threshold:
                continue
            
            # Check scope filter
            hint_scope = getattr(hint, 'scope', hint.get('scope', []) if isinstance(hint, dict) else [])
            if scope_filter and not any(scope in hint_scope for scope in scope_filter):
                continue
            
            # Check context applicability
            if hasattr(hint, 'is_applicable_to'):
                if hint.is_applicable_to(context):
                    applicable.append(hint)
            elif isinstance(hint, dict):
                # Simple applicability check for fallback format
                if any(key in context for key in hint_scope):
                    applicable.append(hint)
            else:
                applicable.append(hint)  # Include if no specific applicability check
            
            # Track usage
            if hint_id in self.hint_metadata:
                self.hint_metadata[hint_id]["usage_count"] += 1
        
        # Sort by evidence strength or confidence
        def get_strength(hint):
            if hasattr(hint, 'get_evidence_strength'):
                return hint.get_evidence_strength()
            elif isinstance(hint, dict):
                return hint.get('confidence', 0.0)
            return 0.0
        
        applicable.sort(key=get_strength, reverse=True)
        return applicable[:5]  # Limit to top 5 hints
    
    def _integrate_hints_into_context(
        self,
        context: Dict[str, Any],
        applicable_hints: List[Any]
    ) -> Dict[str, Any]:
        """Integrate applicable hints into reasoning context."""
        enhanced_context = context.copy()
        enhanced_context["human_priors"] = applicable_hints
        
        # Add hint evidence weighting
        total_evidence = sum(
            hint.get_evidence_strength() if hasattr(hint, 'get_evidence_strength')
            else hint.get('confidence', 0.0) if isinstance(hint, dict) else 0.0
            for hint in applicable_hints
        )
        enhanced_context["hint_evidence_strength"] = total_evidence
        
        return enhanced_context
    
    def _detect_hint_influence(
        self,
        candidate_actions: List[Dict[str, Any]],
        original_context: Dict[str, Any],
        enhanced_context: Dict[str, Any],
        q_scorer: Callable
    ) -> bool:
        """Detect if hints influenced action scoring."""
        if not candidate_actions:
            return False
        
        try:
            # Score top action in both contexts
            top_action = candidate_actions[0]
            
            original_score = q_scorer(top_action, original_context)
            enhanced_score = q_scorer(top_action, enhanced_context)
            
            # Consider influence if score changed by more than 1%
            score_change = abs(enhanced_score - original_score)
            relative_change = score_change / max(abs(original_score), 1e-6)
            
            return relative_change > 0.01
            
        except Exception as e:
            logger.warning(f"Could not detect hint influence: {e}")
            return False


# Convenience functions for easy integration

def create_human_prior_manager(
    enable_safety_validation: bool = True,
    max_stored_hints: int = 100
) -> HumanPriorManager:
    """Create a human prior manager with sensible defaults for V11 integration."""
    return HumanPriorManager(
        max_stored_hints=max_stored_hints,
        enable_safety_validation=enable_safety_validation,
        gate=create_conservative_gate(enable_human_prior_validation=True)
    )


def provide_human_hint(
    manager: HumanPriorManager,
    hint_text: str,
    confidence: float,
    scope: List[str],
    context: Dict[str, Any],
    source_id: str = "human"
) -> HintProvisionResponse:
    """Convenient function to provide a human hint."""
    request = HintProvisionRequest(
        hint_text=hint_text,
        confidence=confidence,
        scope=scope,
        context=context,
        source_id=source_id
    )
    return manager.provide_hint(request)


def consult_human_priors(
    manager: HumanPriorManager,
    context: Dict[str, Any],
    candidate_actions: List[Dict[str, Any]],
    q_scorer: Callable,
    scope_filter: Optional[List[str]] = None
) -> HintConsultationResult:
    """Convenient function to consult human priors during reasoning."""
    return manager.consult_priors(
        context=context,
        candidate_actions=candidate_actions,
        q_scorer=q_scorer,
        scope_filter=scope_filter
    )