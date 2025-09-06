"""
Integration Test for ARC Planner Components

Tests the integration between the new ARC planner components and existing
systems. Verifies that the A* search, CRM operations, invariance gate,
and search integration work together correctly.

This test follows the skeleton loop from TODO.md:
1. Initialize hypotheses from priors
2. Score by MDL + likelihood  
3. Check decision instability and expand highest VOI refs
4. Apply Decision-Invariance Gate before commit
5. Integrate with existing VOI-MCTS system
"""

import sys
import os
import logging
import time
from typing import List, Dict, Any, Tuple, Optional

# Add project root to path
sys.path.insert(0, '/media/nathan/Seagate Hub/Projects/logos')

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def create_mock_training_data() -> List[Tuple[Any, Any]]:
    """Create mock training data for testing."""
    # Mock ARC-style grid transformation pairs
    training_pairs = [
        # Simple pattern: copy input to output
        ([[1, 0], [0, 1]], [[1, 0], [0, 1]]),
        # Pattern: mirror horizontally  
        ([[1, 0, 1], [0, 1, 0]], [[1, 0, 1], [0, 1, 0]]),
        # Pattern: fill zeros with ones
        ([[1, 0], [0, 0]], [[1, 1], [1, 1]])
    ]
    return training_pairs

def create_mock_hypotheses() -> List['ProgramHypothesis']:
    """Create mock program hypotheses for testing."""
    from src.arc.planner.hypothesis_states import ProgramHypothesis
    from src.arc.generator.program_builder import BuildStep
    
    # Mock build steps
    class MockOperation:
        def __init__(self, name: str):
            self.name = name
        def __str__(self):
            return self.name
    
    class MockType:
        def __init__(self, name: str):
            self.name = name
        def __str__(self):
            return self.name
    
    # Create mock hypotheses representing different program strategies
    hypotheses = []
    
    # Hypothesis 1: Identity transformation
    steps1 = [
        BuildStep(
            operation=MockOperation("identity"),
            input_type=MockType("grid"),
            output_type=MockType("grid"),
            position=0,
            alternatives=["copy", "mirror"],
            metadata={}
        )
    ]
    hyp1 = ProgramHypothesis(
        program_steps=steps1,
        mdl_score=1.0,
        likelihood_score=0.8,
        confidence=0.9
    )
    hypotheses.append(hyp1)
    
    # Hypothesis 2: Mirror transformation
    steps2 = [
        BuildStep(
            operation=MockOperation("mirror_horizontal"),
            input_type=MockType("grid"),
            output_type=MockType("grid"), 
            position=0,
            alternatives=["mirror_vertical", "rotate"],
            metadata={}
        )
    ]
    hyp2 = ProgramHypothesis(
        program_steps=steps2,
        mdl_score=1.2,
        likelihood_score=0.7,
        confidence=0.7
    )
    hypotheses.append(hyp2)
    
    # Hypothesis 3: Fill transformation (incomplete)
    steps3 = [
        BuildStep(
            operation=MockOperation("fill_zeros"),
            input_type=MockType("grid"),
            output_type=MockType("grid"),
            position=0,
            alternatives=["fill_ones", "fill_pattern"],
            metadata={"incomplete": True}
        )
    ]
    hyp3 = ProgramHypothesis(
        program_steps=steps3,
        mdl_score=1.5,
        likelihood_score=0.6,
        confidence=0.5
    )
    hypotheses.append(hyp3)
    
    return hypotheses

def test_hypothesis_states():
    """Test hypothesis state representation and functionality."""
    logger.info("Testing hypothesis states...")
    
    from src.arc.planner.hypothesis_states import create_initial_state, StateTransition
    
    # Create test data
    hypotheses = create_mock_hypotheses()
    training_data = create_mock_training_data()
    
    # Test initial state creation
    initial_state = create_initial_state(hypotheses, training_data)
    
    assert initial_state.beam_size == 3
    assert initial_state.top_hypothesis is not None
    assert initial_state.search_metadata.iteration == 0
    assert initial_state.state_id is not None
    
    # Test state transitions
    top_hyp = initial_state.top_hypothesis
    assert top_hyp.combined_score == 1.8  # mdl_score + likelihood_score
    
    # Test decision instability computation
    instability = initial_state.compute_decision_instability()
    assert 0.0 <= instability <= 1.0
    
    # Test expansion candidates
    candidates = initial_state.get_expansion_candidates()
    assert len(candidates) >= 2  # At least hypotheses with alternatives/incomplete
    
    # Test successor state creation
    successor = initial_state.create_successor_state(
        transition=StateTransition.EXPAND,
        new_hypotheses=hypotheses,
        cost_delta=1.0,
        heuristic_estimate=2.0
    )
    
    assert successor.search_metadata.iteration == 1
    assert successor.search_metadata.total_cost == 1.0
    assert successor.search_metadata.parent_state_hash == initial_state.state_id
    
    logger.info("✓ Hypothesis states test passed")

def test_crm_operations():
    """Test CRM operations functionality."""
    logger.info("Testing CRM operations...")
    
    from src.arc.planner.crm_operations import CRMOperations, CRMConfig
    from src.arc.planner.hypothesis_states import create_initial_state
    
    # Create CRM operations handler
    config = CRMConfig(max_memory_budget_mb=64)
    crm = CRMOperations(config)
    
    # Create test state
    hypotheses = create_mock_hypotheses()
    training_data = create_mock_training_data()
    state = create_initial_state(hypotheses, training_data)
    
    # Test memory pressure computation
    memory_pressure = crm.compute_memory_pressure(state)
    assert 0.0 <= memory_pressure <= 1.0
    
    # Test collapse operations
    collapsed = crm.collapse_intermediate_traces(hypotheses, target_reduction=0.3)
    assert len(collapsed) <= len(hypotheses)
    assert len(collapsed) >= config.min_hypotheses_after_collapse
    
    # Test expansion decision
    should_expand = crm.should_expand(state, decision_instability=0.5, budget_remaining=5)
    assert isinstance(should_expand, bool)
    
    # Test hypothesis expansion
    hypothesis = hypotheses[0]
    expanded = crm.expand_hypothesis(hypothesis, "step_0_alternatives", {})
    if expanded:  # May be None if expansion fails
        assert expanded.metadata.get('expanded_step_0_alternatives', False)
    
    # Test memory statistics
    stats = crm.get_memory_stats()
    assert 'collapse_count' in stats
    assert 'expand_count' in stats
    assert 'current_memory_pressure' in stats
    
    logger.info("✓ CRM operations test passed")

def test_invariance_gate():
    """Test Decision-Invariance Gate functionality."""
    logger.info("Testing invariance gate...")
    
    from src.arc.planner.invariance_gate import InvariantGate, GateConfig, GateResult
    from src.arc.planner.crm_operations import CRMOperations, CRMConfig
    
    # Create invariance gate
    config = GateConfig(stability_threshold=0.7, top_k_for_stability=3)
    gate = InvariantGate(config)
    
    # Create test hypotheses
    hypotheses = create_mock_hypotheses()
    
    # Test invariance checking
    decision = gate.check_invariance(
        hypotheses=hypotheses,
        budget_remaining=5,
        crm_operations=None,
        expansion_function=None
    )
    
    assert decision.result in [r for r in GateResult]
    assert decision.stability_metrics is not None
    assert 0.0 <= decision.confidence <= 1.0
    assert decision.timing_ms > 0
    
    # Test stability metrics
    stability = decision.stability_metrics
    assert 0.0 <= stability.rank_stability_score <= 1.0
    assert 0.0 <= stability.top_k_unchanged_ratio <= 1.0
    assert stability.max_rank_displacement >= 0
    
    # Test with different scenarios
    # High stability (should pass)
    stable_hypotheses = [hypotheses[0]]  # Single best hypothesis
    stable_decision = gate.check_invariance(stable_hypotheses, 10)
    # May pass or require expansion depending on implementation
    
    # Low budget (should handle gracefully)
    low_budget_decision = gate.check_invariance(hypotheses, 0)
    assert low_budget_decision.budget_remaining == 0
    
    # Get gate statistics
    stats = gate.get_gate_stats()
    assert 'total_gate_checks' in stats
    assert 'pass_rate' in stats
    
    logger.info("✓ Invariance gate test passed")

def test_astar_planner():
    """Test A* planner functionality."""
    logger.info("Testing A* planner...")
    
    from src.arc.planner.astar_planner import AStarPlanner, SearchConfig, SearchStatus
    from src.arc.planner.hypothesis_states import create_initial_state
    from src.arc.planner.crm_operations import CRMOperations, CRMConfig
    from src.arc.planner.invariance_gate import InvariantGate, GateConfig
    
    # Create planner components
    search_config = SearchConfig(
        max_iterations=50,
        max_time_seconds=10.0,
        max_beam_size=5
    )
    
    crm_ops = CRMOperations(CRMConfig())
    invariance_gate = InvariantGate(GateConfig())
    
    planner = AStarPlanner(
        config=search_config,
        crm_operations=crm_ops,
        invariance_gate=invariance_gate
    )
    
    # Create initial state
    hypotheses = create_mock_hypotheses()
    training_data = create_mock_training_data()
    initial_state = create_initial_state(hypotheses, training_data)
    
    # Define simple goal condition
    def goal_condition(state):
        # Goal: have a hypothesis with high confidence and score
        if state.top_hypothesis:
            return (state.top_hypothesis.confidence > 0.8 and 
                   state.top_hypothesis.combined_score > 1.5)
        return False
    
    # Test heuristic function
    heuristic_value = planner.estimate_cost_to_goal(initial_state)
    assert heuristic_value >= 0.0
    
    # Test successor generation
    successors = planner.get_successor_states(initial_state, planner.estimate_cost_to_goal)
    assert len(successors) >= 1  # Should generate at least one successor
    
    # Test full search (with limited iterations)
    search_result = planner.search_optimal_path(
        initial_state=initial_state,
        goal_condition=goal_condition,
        heuristic_function=planner.estimate_cost_to_goal
    )
    
    assert search_result.status in [s for s in SearchStatus]
    assert search_result.stats is not None
    assert search_result.stats['iterations'] <= search_config.max_iterations
    
    if search_result.success:
        assert search_result.final_state is not None
        assert search_result.best_hypothesis is not None
        assert len(search_result.path) >= 1
    
    logger.info(f"✓ A* planner test passed (status: {search_result.status}, "
               f"iterations: {search_result.stats['iterations']})")

def test_search_integration():
    """Test search system integration."""
    logger.info("Testing search integration...")
    
    from src.arc.planner.search_integration import (
        SearchIntegration, IntegrationConfig, ActionTranslator, 
        StateMapper, VOICoordinator, IntegrationMode
    )
    from src.arc.planner.astar_planner import AStarPlanner, SearchConfig
    from src.arc.voi.voi_chooser import VOIChooser
    
    # Create mock components
    planner_config = SearchConfig(max_iterations=20)
    planner = AStarPlanner(planner_config)
    
    # Note: VOIMCTSSearcher would need to be properly imported and configured
    # For testing, we'll just test the integration components
    
    voi_chooser = VOIChooser()
    
    # Test action translator
    translator = ActionTranslator()
    
    class MockOperation:
        def __init__(self, name):
            self.name = name
        def __str__(self):
            return self.name
    
    mock_op = MockOperation("test_op")
    mcts_action = translator.arc_to_mcts_action(mock_op, {"param": "value"})
    
    assert mcts_action['type'] == 'arc_operation'
    assert 'operation' in mcts_action
    assert 'cost' in mcts_action
    
    # Test state mapper  
    mapper = StateMapper()
    hypotheses = create_mock_hypotheses()
    training_data = create_mock_training_data()
    
    from src.arc.planner.hypothesis_states import create_initial_state
    hypothesis_state = create_initial_state(hypotheses, training_data)
    
    unified_state = mapper.hypothesis_to_unified(hypothesis_state)
    assert unified_state.has_hypothesis_state
    assert unified_state.integration_metadata['source'] == 'hypothesis_planner'
    
    # Test VOI coordinator
    coordinator = VOICoordinator(voi_chooser)
    
    expansion_targets = ["step_0_alternatives", "step_1_completion"]
    voi_values = coordinator.compute_integrated_voi(
        hypothesis_state, expansion_targets, None
    )
    
    assert len(voi_values) == len(expansion_targets)
    for target, voi in voi_values.items():
        assert 0.0 <= voi <= 1.0
    
    logger.info("✓ Search integration test passed")

def test_skeleton_loop_integration():
    """Test the complete skeleton loop from TODO.md."""
    logger.info("Testing skeleton loop integration...")
    
    from src.arc.planner.hypothesis_states import create_initial_state, StateTransition
    from src.arc.planner.astar_planner import AStarPlanner, SearchConfig
    from src.arc.planner.crm_operations import CRMOperations, CRMConfig
    from src.arc.planner.invariance_gate import InvariantGate, GateConfig
    
    # Step 1: Initialize hypotheses from priors (typed programs)
    hypotheses = create_mock_hypotheses()
    training_data = create_mock_training_data()
    logger.info(f"Initialized {len(hypotheses)} hypotheses")
    
    # Step 2: Create initial state
    state = create_initial_state(hypotheses, training_data)
    logger.info(f"Created initial state with beam size {state.beam_size}")
    
    # Step 3: Score by MDL + likelihood (done in hypothesis creation)
    top_k = state.top_k_hypotheses(k=3)
    logger.info(f"Top hypothesis score: {top_k[0].combined_score if top_k else 'N/A'}")
    
    # Step 4: Check decision instability
    instability = state.compute_decision_instability(k=3)
    logger.info(f"Decision instability: {instability:.3f}")
    
    # Step 5: If unstable, expand highest VOI hypothesis
    if instability > 0.3:
        logger.info("High instability detected, would trigger expansion")
        candidates = state.get_expansion_candidates()
        logger.info(f"Found {len(candidates)} expansion candidates")
    
    # Step 6: Apply Decision-Invariance Gate
    gate = InvariantGate(GateConfig())
    decision = gate.check_invariance(hypotheses, budget_remaining=5)
    logger.info(f"Gate decision: {decision.result}, confidence: {decision.confidence:.3f}")
    
    # Step 7: If gate passes, commit to program execution
    if decision.passed:
        logger.info("Gate passed, would commit to MAP program")
        map_program = state.top_hypothesis
        if map_program:
            logger.info(f"MAP program: {map_program.program_steps[0].operation if map_program.program_steps else 'empty'}")
    else:
        logger.info("Gate requires expansion or fallback")
    
    # Step 8: Demonstrate CRM operations
    crm = CRMOperations(CRMConfig())
    memory_pressure = crm.compute_memory_pressure(state)
    logger.info(f"Memory pressure: {memory_pressure:.3f}")
    
    if memory_pressure > 0.5:
        collapsed = crm.collapse_intermediate_traces(hypotheses)
        logger.info(f"CRM collapsed {len(hypotheses)} → {len(collapsed)} hypotheses")
    
    logger.info("✓ Skeleton loop integration test completed")

def main():
    """Run all integration tests."""
    logger.info("Starting ARC planner integration tests...")
    
    try:
        # Test individual components
        test_hypothesis_states()
        test_crm_operations() 
        test_invariance_gate()
        test_astar_planner()
        test_search_integration()
        
        # Test complete integration
        test_skeleton_loop_integration()
        
        logger.info("🎉 All integration tests passed!")
        return True
        
    except Exception as e:
        logger.error(f"❌ Integration test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)