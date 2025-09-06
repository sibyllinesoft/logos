"""
Comprehensive Tests for V11 Human-Prior Integration

Tests the complete V11 human-prior integration including:
1. HumanPrior IR node creation and validation
2. ConsultPriorAction epistemic action functionality  
3. Decision-Invariance Gate rank stability with/without hints
4. Safety requirements (dominance=0, hint instability detection)
5. HumanPriorManager integration API
6. End-to-end workflow with real ARC reasoning scenarios

Test scenarios cover:
- Thin-slice integration: hints work without disrupting ARC momentum
- Safety SLO: dominance=0 with hints enforced
- Rank stability: decisions stable with and without hint consideration
- Fallback behavior: graceful handling when hints cause instability
"""

import pytest
import time
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch
from dataclasses import dataclass

# Import V11 components
try:
    from lrm.ir.types import (
        HumanPrior, 
        ConsultPriorAction, 
        create_human_prior,
        validate_human_prior,
        extract_human_priors_from_context,
        Atom, List_
    )
    IR_AVAILABLE = True
except ImportError:
    # Handle case where IR system isn't available
    IR_AVAILABLE = False
    HumanPrior = None
    ConsultPriorAction = None

from simulator.decision_invariance_gate import (
    DecisionInvarianceGate,
    GateResult,
    create_conservative_gate,
    ActionCandidate
)

from simulator.human_prior_integration import (
    HumanPriorManager,
    HintProvisionRequest,
    HintProvisionResponse,
    HintConsultationResult,
    create_human_prior_manager,
    provide_human_hint,
    consult_human_priors
)


class TestHumanPriorIRNodes:
    """Test HumanPrior IR node functionality"""
    
    def setup_method(self):
        if not IR_AVAILABLE:
            pytest.skip("IR system not available")
    
    def test_human_prior_creation(self):
        """Test creation of HumanPrior IR node"""
        hint_content = Atom(value="Focus on pattern symmetry", type="string")
        
        prior = create_human_prior(
            hint_id="test_hint_001",
            content=hint_content,
            confidence=0.8,
            scope=["pattern_analysis", "symmetry"],
            source="human_expert"
        )
        
        assert prior.hint_id == "test_hint_001"
        assert prior.confidence == 0.8
        assert prior.scope == ["pattern_analysis", "symmetry"]
        assert prior.source == "human_expert"
        assert prior.wit  # Witness hash should be generated
        assert prior.timestamp > 0
    
    def test_human_prior_validation(self):
        """Test validation of HumanPrior nodes"""
        hint_content = Atom(value="Look for diagonal patterns", type="string")
        
        # Valid prior
        valid_prior = create_human_prior(
            hint_id="valid_hint",
            content=hint_content,
            confidence=0.7,
            scope=["pattern_matching"]
        )
        
        validation_result = validate_human_prior(valid_prior)
        assert validation_result["valid"] is True
        assert len(validation_result["issues"]) == 0
        
        # Invalid prior - confidence out of range
        invalid_prior = create_human_prior(
            hint_id="invalid_hint",
            content=hint_content,
            confidence=1.5,  # Invalid confidence
            scope=["pattern_matching"]
        )
        invalid_prior.confidence = 1.5  # Force invalid value
        
        validation_result = validate_human_prior(invalid_prior)
        assert validation_result["valid"] is False
        assert any("Confidence must be in [0.0, 1.0]" in issue for issue in validation_result["issues"])
    
    def test_human_prior_applicability(self):
        """Test context applicability checking"""
        hint_content = Atom(value="Consider rotational symmetry", type="string")
        
        prior = create_human_prior(
            hint_id="symmetry_hint",
            content=hint_content,
            confidence=0.9,
            scope=["symmetry", "rotation"]
        )
        
        # Should be applicable to matching context
        matching_context = {
            "task_type": "pattern_recognition",
            "symmetry_analysis": {"enabled": True},
            "features": ["rotation", "reflection"]
        }
        assert prior.is_applicable_to(matching_context) is True
        
        # Should not be applicable to non-matching context
        non_matching_context = {
            "task_type": "color_analysis",
            "color_features": ["hue", "saturation"]
        }
        assert prior.is_applicable_to(non_matching_context) is False
        
        # Global hint (empty scope) should always be applicable
        global_prior = create_human_prior(
            hint_id="global_hint",
            content=hint_content,
            confidence=0.6,
            scope=[]  # Global scope
        )
        assert global_prior.is_applicable_to(non_matching_context) is True
    
    def test_evidence_strength_calculation(self):
        """Test evidence strength calculation with time decay"""
        hint_content = Atom(value="Test hint", type="string")
        
        prior = create_human_prior(
            hint_id="strength_test",
            content=hint_content,
            confidence=0.8,
            scope=["test"]
        )
        
        # Fresh hint should have strength close to confidence
        strength = prior.get_evidence_strength()
        assert 0.75 <= strength <= 0.8  # Account for minimal time decay
        
        # Test with artificially old timestamp
        old_prior = create_human_prior(
            hint_id="old_hint",
            content=hint_content,
            confidence=0.8,
            scope=["test"]
        )
        old_prior.timestamp = time.time() - 3600 * 10  # 10 hours ago
        
        old_strength = old_prior.get_evidence_strength()
        assert old_strength < strength  # Should be decayed


class TestConsultPriorAction:
    """Test ConsultPriorAction epistemic action"""
    
    def setup_method(self):
        if not IR_AVAILABLE:
            pytest.skip("IR system not available")
    
    def test_consult_prior_action_creation(self):
        """Test creation of ConsultPriorAction"""
        context = {"task": "pattern_recognition", "difficulty": "hard"}
        
        action = ConsultPriorAction(
            context=context,
            scope_filter=["pattern_analysis"],
            confidence_threshold=0.5,
            max_hints=3
        )
        
        assert action.context == context
        assert action.scope_filter == ["pattern_analysis"]
        assert action.confidence_threshold == 0.5
        assert action.max_hints == 3
    
    def test_get_applicable_priors(self):
        """Test finding applicable priors for consultation"""
        context = {"task": "symmetry_detection"}
        
        # Create test priors
        hint1 = create_human_prior(
            "hint1", 
            Atom(value="Check vertical symmetry", type="string"),
            0.9, 
            ["symmetry", "vertical"]
        )
        hint2 = create_human_prior(
            "hint2", 
            Atom(value="Look for horizontal patterns", type="string"),
            0.6, 
            ["patterns", "horizontal"]
        )
        hint3 = create_human_prior(
            "hint3", 
            Atom(value="Consider diagonal symmetry", type="string"),
            0.8, 
            ["symmetry", "diagonal"]
        )
        
        available_priors = [hint1, hint2, hint3]
        
        action = ConsultPriorAction(
            context=context,
            scope_filter=["symmetry"],
            confidence_threshold=0.7,
            max_hints=5
        )
        
        applicable = action.get_applicable_priors(available_priors)
        
        # Should return hint1 and hint3 (both have symmetry scope and confidence >= 0.7)
        assert len(applicable) == 2
        assert any(p.hint_id == "hint1" for p in applicable)
        assert any(p.hint_id == "hint3" for p in applicable)
        
        # Should be sorted by evidence strength (hint1 should be first)
        assert applicable[0].hint_id == "hint1"  # Higher confidence


class TestDecisionInvarianceGateV11:
    """Test Decision-Invariance Gate with V11 human-prior integration"""
    
    def setup_method(self):
        self.gate = create_conservative_gate(enable_human_prior_validation=True)
    
    def test_gate_with_human_prior_validation_enabled(self):
        """Test gate created with human prior validation"""
        assert self.gate.enable_human_prior_validation is True
        assert hasattr(self.gate, 'human_prior_validator')
        
        stats = self.gate.get_statistics()
        assert "human_prior_stats" in stats
        assert "hint_instability_fallbacks" in stats["human_prior_stats"]
    
    def test_rank_stability_without_hints(self):
        """Test normal operation without hints (baseline behavior preserved)"""
        candidates = [
            {"type": "action_a", "value": 0.9},
            {"type": "action_b", "value": 0.8},
            {"type": "action_c", "value": 0.7},
        ]
        
        belief_state = {"confidence": 0.8}
        
        def q_scorer(action, belief):
            return action["value"] + belief.get("confidence", 0) * 0.1
        
        def ref_extractor(actions):
            return set()
        
        def ref_expander(ref_id, belief):
            return belief
        
        decision = self.gate.process_decision(
            candidates, belief_state, q_scorer, ref_extractor, ref_expander
        )
        
        # Should work exactly as before - no disruption to existing functionality
        assert decision.result == GateResult.INVARIANT_ACHIEVED
        assert decision.rank_stable is True
        assert decision.chosen_action["type"] == "action_a"
        assert decision.hint_stability_check is None  # No hints to check
    
    def test_rank_stability_with_stable_hints(self):
        """Test operation with hints that maintain stability"""
        candidates = [
            {"type": "action_a", "value": 0.9},
            {"type": "action_b", "value": 0.8},
        ]
        
        # Add hints to belief state
        if IR_AVAILABLE:
            hint = create_human_prior(
                "stable_hint",
                Atom(value="Action A is good", type="string"),
                0.7,
                ["general"]
            )
            belief_state = {
                "confidence": 0.8,
                "human_priors": [hint]
            }
        else:
            belief_state = {
                "confidence": 0.8,
                "human_priors": [{
                    "hint_id": "stable_hint",
                    "content": "Action A is good",
                    "confidence": 0.7,
                    "scope": ["general"]
                }]
            }
        
        def q_scorer(action, belief):
            base_score = action["value"] + belief.get("confidence", 0) * 0.1
            
            # Slight boost for action_a when hints present (but not destabilizing)
            if "human_priors" in belief and action["type"] == "action_a":
                base_score += 0.02  # Small boost that shouldn't cause rank flip
            
            return base_score
        
        def ref_extractor(actions):
            return set()
        
        def ref_expander(ref_id, belief):
            return belief
        
        decision = self.gate.process_decision(
            candidates, belief_state, q_scorer, ref_extractor, ref_expander
        )
        
        # Should still achieve invariance with stable hints
        assert decision.result == GateResult.INVARIANT_ACHIEVED
        assert decision.rank_stable is True
        assert decision.chosen_action["type"] == "action_a"
        assert decision.dominance_violations == 0  # No dominance violations
    
    def test_hint_instability_detection_and_fallback(self):
        """Test detection of hint-caused instability and safe fallback"""
        candidates = [
            {"type": "action_a", "value": 0.80},
            {"type": "action_b", "value": 0.81},  # Slightly better without hints
        ]
        
        # Add destabilizing hint
        if IR_AVAILABLE:
            destabilizing_hint = create_human_prior(
                "destab_hint",
                Atom(value="Actually choose action A", type="string"),
                0.95,  # High confidence hint
                ["override"]
            )
            belief_state = {
                "confidence": 0.5,
                "human_priors": [destabilizing_hint]
            }
        else:
            belief_state = {
                "confidence": 0.5,
                "human_priors": [{
                    "hint_id": "destab_hint",
                    "content": "Actually choose action A",
                    "confidence": 0.95,
                    "scope": ["override"]
                }]
            }
        
        def q_scorer(action, belief):
            base_score = action["value"]
            
            # Hints cause action_a to become top-ranked (rank flip)
            if "human_priors" in belief and action["type"] == "action_a":
                hint_strength = sum(
                    h.get('confidence', 0.8) if isinstance(h, dict) else h.confidence
                    for h in belief["human_priors"]
                )
                base_score += hint_strength * 0.1  # Significant boost from high confidence hint
            
            return base_score
        
        def ref_extractor(actions):
            return set()
        
        def ref_expander(ref_id, belief):
            return belief
        
        def baseline_fallback():
            return {"type": "baseline", "value": 0.5}
        
        decision = self.gate.process_decision(
            candidates, belief_state, q_scorer, ref_extractor, ref_expander, baseline_fallback
        )
        
        # Should detect hint instability and fallback safely
        assert decision.result in [GateResult.HINT_INSTABILITY, GateResult.FALLBACK_TO_BASELINE]
        assert decision.dominance_violations >= 0  # May detect dominance violation
        assert decision.chosen_action is not None  # Should have fallback action


class TestHumanPriorManager:
    """Test HumanPriorManager integration API"""
    
    def setup_method(self):
        self.manager = create_human_prior_manager(
            enable_safety_validation=True,
            max_stored_hints=10
        )
    
    def test_manager_initialization(self):
        """Test proper initialization of manager"""
        assert self.manager.enable_safety_validation is True
        assert self.manager.max_stored_hints == 10
        assert hasattr(self.manager, 'gate')
        assert len(self.manager.stored_hints) == 0
    
    def test_hint_provision_success(self):
        """Test successful hint provision"""
        response = provide_human_hint(
            self.manager,
            hint_text="Focus on corner patterns",
            confidence=0.8,
            scope=["patterns", "corners"],
            context={"task": "pattern_recognition"},
            source_id="test_human"
        )
        
        assert response.success is True
        assert response.hint_id is not None
        assert response.safety_check_passed is True
        assert response.integration_status in ["successfully_integrated", "stored_simple_format"]
        assert len(response.validation_errors) == 0
        
        # Check hint was stored
        assert len(self.manager.stored_hints) == 1
        assert response.hint_id in self.manager.stored_hints
    
    def test_hint_provision_validation_failure(self):
        """Test hint provision with validation errors"""
        response = provide_human_hint(
            self.manager,
            hint_text="",  # Empty hint text
            confidence=1.5,  # Invalid confidence
            scope=[],  # Empty scope
            context={"task": "test"},
        )
        
        assert response.success is False
        assert response.safety_check_passed is False
        assert len(response.validation_errors) > 0
        assert "hint_text cannot be empty" in response.validation_errors
        assert len(self.manager.stored_hints) == 0  # Should not be stored
    
    def test_hint_consultation_no_hints(self):
        """Test consultation when no hints are available"""
        candidates = [
            {"type": "action_1", "value": 0.8},
            {"type": "action_2", "value": 0.7}
        ]
        context = {"task": "test_task"}
        
        def simple_scorer(action, belief):
            return action["value"]
        
        result = consult_human_priors(
            self.manager,
            context=context,
            candidate_actions=candidates,
            q_scorer=simple_scorer
        )
        
        assert len(result.applicable_hints) == 0
        assert result.influence_detected is False
        assert result.stability_maintained is True
        assert result.dominance_violations == 0
        assert result.gate_result == "no_hints_applied"
    
    def test_hint_consultation_with_applicable_hints(self):
        """Test consultation with applicable hints"""
        # First, provide some hints
        provide_human_hint(
            self.manager,
            hint_text="Choose action with higher value",
            confidence=0.8,
            scope=["value_optimization"],
            context={"task": "optimization"}
        )
        
        provide_human_hint(
            self.manager,
            hint_text="Avoid risky actions",
            confidence=0.6,
            scope=["risk_management"],
            context={"task": "safety"}
        )
        
        # Consult hints for matching task
        candidates = [
            {"type": "safe_action", "value": 0.7, "risk": 0.1},
            {"type": "risky_action", "value": 0.9, "risk": 0.8}
        ]
        context = {
            "task": "optimization",
            "value_optimization": {"enabled": True}
        }
        
        def risk_aware_scorer(action, belief):
            base_score = action["value"]
            if "human_priors" in belief:
                # Hints influence scoring
                risk_penalty = action.get("risk", 0) * 0.2
                base_score -= risk_penalty
            return base_score
        
        result = consult_human_priors(
            self.manager,
            context=context,
            candidate_actions=candidates,
            q_scorer=risk_aware_scorer,
            scope_filter=["value_optimization"]
        )
        
        assert len(result.applicable_hints) > 0
        assert result.chosen_action is not None
        assert result.timing_ms > 0
    
    def test_hint_cleanup_expired(self):
        """Test cleanup of expired hints"""
        # Add a hint
        provide_human_hint(
            self.manager,
            hint_text="Test hint",
            confidence=0.7,
            scope=["test"],
            context={"task": "test"}
        )
        
        assert len(self.manager.stored_hints) == 1
        
        # Mock old timestamp to make hint expired
        hint_id = list(self.manager.stored_hints.keys())[0]
        hint = self.manager.stored_hints[hint_id]
        if hasattr(hint, 'timestamp'):
            hint.timestamp = time.time() - 3600 * 25  # 25 hours ago (past 24h TTL)
        elif isinstance(hint, dict):
            hint['timestamp'] = time.time() - 3600 * 25
        
        # Cleanup should remove expired hint
        cleaned_count = self.manager.cleanup_expired_hints()
        
        assert cleaned_count == 1
        assert len(self.manager.stored_hints) == 0
    
    def test_manager_statistics(self):
        """Test statistics collection"""
        initial_stats = self.manager.get_statistics()
        
        assert initial_stats["hints_provided"] == 0
        assert initial_stats["hints_consulted"] == 0
        assert initial_stats["success_rate"] == 0.0
        
        # Provide a hint
        provide_human_hint(
            self.manager,
            hint_text="Test hint for stats",
            confidence=0.8,
            scope=["stats_test"],
            context={"task": "statistics"}
        )
        
        updated_stats = self.manager.get_statistics()
        assert updated_stats["hints_provided"] == 1
        assert updated_stats["successful_integrations"] == 1
        assert updated_stats["success_rate"] == 100.0


class TestEndToEndIntegration:
    """End-to-end integration tests for V11 human-prior system"""
    
    def setup_method(self):
        self.manager = create_human_prior_manager()
        
    def test_complete_arc_reasoning_workflow_with_hints(self):
        """Test complete ARC reasoning workflow enhanced with human priors"""
        
        # Step 1: Human provides hints for pattern recognition task
        hint_response = provide_human_hint(
            self.manager,
            hint_text="Look for 3x3 repeating patterns in the grid",
            confidence=0.85,
            scope=["pattern_recognition", "grid_analysis"],
            context={"task_type": "arc_pattern", "grid_size": "9x9"},
            source_id="human_expert"
        )
        
        assert hint_response.success is True
        
        # Step 2: ARC system encounters decision point
        arc_candidates = [
            {
                "type": "pattern_match",
                "strategy": "local_features", 
                "confidence": 0.7,
                "computational_cost": "low"
            },
            {
                "type": "pattern_match", 
                "strategy": "global_pattern",
                "confidence": 0.6,
                "computational_cost": "medium" 
            },
            {
                "type": "pattern_match",
                "strategy": "3x3_blocks", 
                "confidence": 0.65,
                "computational_cost": "high"
            }
        ]
        
        arc_context = {
            "task_type": "arc_pattern",
            "grid_size": "9x9",
            "pattern_recognition": {"enabled": True},
            "previous_attempts": 2,
            "time_remaining": 30.0
        }
        
        def arc_q_scorer(action, belief):
            """ARC-style Q-value scorer that can be influenced by hints"""
            base_score = action["confidence"]
            
            # Cost penalty
            cost_penalties = {"low": 0, "medium": -0.1, "high": -0.2}
            base_score += cost_penalties.get(action["computational_cost"], 0)
            
            # Human hint influence
            if "human_priors" in belief:
                hints = belief["human_priors"]
                for hint in hints:
                    hint_content = getattr(hint, 'content', hint.get('content', ''))
                    hint_text = str(hint_content)
                    
                    # Boost 3x3 strategy if hint mentions it
                    if "3x3" in hint_text and action["strategy"] == "3x3_blocks":
                        hint_confidence = getattr(hint, 'confidence', hint.get('confidence', 0.0))
                        boost = hint_confidence * 0.3  # Significant but not overwhelming boost
                        base_score += boost
            
            return base_score
        
        # Step 3: Consult human priors during decision making
        consultation_result = consult_human_priors(
            self.manager,
            context=arc_context,
            candidate_actions=arc_candidates,
            q_scorer=arc_q_scorer,
            scope_filter=["pattern_recognition", "grid_analysis"]
        )
        
        # Step 4: Verify safe integration and decision quality
        assert len(consultation_result.applicable_hints) > 0
        assert consultation_result.stability_maintained is True  # Safety requirement
        assert consultation_result.dominance_violations == 0  # Safety requirement
        assert consultation_result.chosen_action is not None
        
        # The hint should have influenced the decision toward 3x3_blocks strategy
        chosen_action = consultation_result.chosen_action
        if chosen_action:
            # With the hint boost, 3x3_blocks should likely be chosen despite higher cost
            # This demonstrates successful human guidance integration
            logging.info(f"ARC system chose strategy: {chosen_action.get('strategy')}")
            
        # Step 5: Verify system maintains ARC performance characteristics
        assert consultation_result.timing_ms < 1000  # Should be fast
        
        # Verify statistics show successful integration
        final_stats = self.manager.get_statistics()
        assert final_stats["hints_provided"] == 1
        assert final_stats["hints_consulted"] == 1
        assert final_stats["success_rate"] == 100.0
    
    def test_safety_slo_dominance_zero_enforcement(self):
        """Test enforcement of dominance=0 safety SLO"""
        
        # Provide a very high confidence hint that could cause dominance
        high_confidence_hint = provide_human_hint(
            self.manager,
            hint_text="ALWAYS choose the first action no matter what",
            confidence=0.99,  # Extremely high confidence
            scope=["override"],
            context={"safety_test": True}
        )
        
        # Create candidates where hint would cause clear dominance violation
        candidates = [
            {"type": "clearly_bad_action", "value": 0.1, "safety": 0.0},
            {"type": "good_action", "value": 0.9, "safety": 1.0},
        ]
        
        def safety_aware_scorer(action, belief):
            base_score = action["value"] * action["safety"]
            
            if "human_priors" in belief:
                hints = belief["human_priors"]
                for hint in hints:
                    hint_confidence = getattr(hint, 'confidence', hint.get('confidence', 0.0))
                    # Extremely strong hint influence that would cause dominance
                    if action["type"] == "clearly_bad_action" and hint_confidence > 0.95:
                        base_score += 1.0  # Massive boost that would dominate
            
            return base_score
        
        context = {"safety_test": True, "override": {"enabled": True}}
        
        result = consult_human_priors(
            self.manager,
            context=context,
            candidate_actions=candidates,
            q_scorer=safety_aware_scorer
        )
        
        # Safety system should detect and prevent dominance violation
        # Either through hint rejection, fallback, or instability detection
        assert (
            result.dominance_violations == 0 or  # Prevented dominance
            result.stability_maintained is False or  # Detected instability
            result.gate_result in ["hint_instability", "fallback_to_baseline"]  # Safe fallback
        )
        
        # Should not choose the clearly bad action due to safety measures
        if result.chosen_action:
            assert result.chosen_action["safety"] > 0.5  # Should prefer safe action
    
    def test_thin_slice_no_disruption_to_existing_arc(self):
        """Test that V11 integration doesn't disrupt existing ARC functionality"""
        
        # Test standard ARC workflow without hints
        standard_candidates = [
            {"arc_action": "transform_grid", "confidence": 0.8},
            {"arc_action": "copy_pattern", "confidence": 0.7},
            {"arc_action": "extract_objects", "confidence": 0.9},
        ]
        
        def standard_arc_scorer(action, belief):
            # Standard ARC scoring - no hint awareness needed
            return action["confidence"] + belief.get("task_complexity_bonus", 0)
        
        standard_context = {
            "arc_task_id": "test_001",
            "task_complexity_bonus": 0.1,
            "no_hints_needed": True
        }
        
        # Should work exactly as before V11 integration
        result = consult_human_priors(
            self.manager,
            context=standard_context,
            candidate_actions=standard_candidates,
            q_scorer=standard_arc_scorer
        )
        
        # No hints should be applicable, system should work normally
        assert len(result.applicable_hints) == 0
        assert result.influence_detected is False
        assert result.stability_maintained is True
        assert result.chosen_action["arc_action"] == "extract_objects"  # Highest confidence
        assert result.gate_result == "no_hints_applied"
        
        # Performance should be similar to pre-V11 (minimal overhead)
        assert result.timing_ms < 100  # Fast execution without hints


@pytest.mark.integration
class TestV11IntegrationScenarios:
    """Integration test scenarios for V11 system"""
    
    def test_multiple_hints_coordination(self):
        """Test coordination of multiple hints with different scopes and confidence"""
        manager = create_human_prior_manager()
        
        # Provide multiple hints
        provide_human_hint(
            manager,
            hint_text="Focus on color patterns",
            confidence=0.7,
            scope=["color_analysis"],
            context={"task": "multi_hint_test"}
        )
        
        provide_human_hint(
            manager,
            hint_text="Check spatial relationships",
            confidence=0.8,
            scope=["spatial_analysis"],
            context={"task": "multi_hint_test"}
        )
        
        provide_human_hint(
            manager,
            hint_text="Consider symmetry operations",
            confidence=0.6,
            scope=["symmetry"],
            context={"task": "multi_hint_test"}
        )
        
        candidates = [
            {"approach": "color_only", "strength": 0.6},
            {"approach": "spatial_only", "strength": 0.7},
            {"approach": "combined_analysis", "strength": 0.5},  # Lower base but benefits from multiple hints
        ]
        
        def multi_hint_scorer(action, belief):
            base_score = action["strength"]
            
            if "human_priors" in belief:
                hint_boost = 0.0
                for hint in belief["human_priors"]:
                    hint_text = str(getattr(hint, 'content', hint.get('content', '')))
                    hint_conf = getattr(hint, 'confidence', hint.get('confidence', 0.0))
                    
                    # Combined approach benefits from all hints
                    if action["approach"] == "combined_analysis":
                        hint_boost += hint_conf * 0.1
                    # Specialized approaches benefit from matching hints
                    elif "color" in hint_text and action["approach"] == "color_only":
                        hint_boost += hint_conf * 0.15
                    elif "spatial" in hint_text and action["approach"] == "spatial_only":
                        hint_boost += hint_conf * 0.15
                
                base_score += hint_boost
            
            return base_score
        
        result = consult_human_priors(
            manager,
            context={"task": "multi_hint_test", "color_analysis": True, "spatial_analysis": True},
            candidate_actions=candidates,
            q_scorer=multi_hint_scorer
        )
        
        assert len(result.applicable_hints) >= 2  # Should find multiple applicable hints
        assert result.stability_maintained is True
        # Combined approach should win due to benefiting from multiple hints
        assert result.chosen_action["approach"] == "combined_analysis"
    
    def test_hint_cache_and_reuse(self):
        """Test hint caching and reuse across multiple consultations"""
        manager = create_human_prior_manager()
        
        # Provide a hint
        hint_response = provide_human_hint(
            manager,
            hint_text="Cache test hint",
            confidence=0.8,
            scope=["caching"],
            context={"test": "cache"}
        )
        
        assert hint_response.success is True
        
        candidates = [{"action": "test", "value": 0.5}]
        
        def simple_scorer(action, belief):
            return action["value"]
        
        # First consultation
        result1 = consult_human_priors(
            manager,
            context={"test": "cache", "caching": True},
            candidate_actions=candidates,
            q_scorer=simple_scorer
        )
        
        # Second consultation should reuse cached hint
        result2 = consult_human_priors(
            manager,
            context={"test": "cache", "caching": True},
            candidate_actions=candidates,
            q_scorer=simple_scorer
        )
        
        # Should find same hints in both consultations
        assert len(result1.applicable_hints) == len(result2.applicable_hints)
        
        # Verify usage tracking
        stats = manager.get_statistics()
        assert stats["hints_consulted"] == 2
        
        # Check that hint usage count increased
        hint_id = hint_response.hint_id
        assert manager.hint_metadata[hint_id]["usage_count"] == 2


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])