"""
Unit tests for V9 CRM Cost Model
SEED=1337 for all randomness
"""

import pytest
import math
from lrm.planner.costs import CRMCostModel, CostParameters, create_crm_cost_model, DEFAULT_CRM_COSTS
from lrm.planner.state import PlannerState
from lrm.ir.types import *
from lrm.memory import LStore

class TestCostParameters:
    """Test cost parameter configuration"""
    
    def test_default_parameters(self):
        """Test default cost parameters"""
        params = CostParameters()
        assert params.c_t == 1.0
        assert params.c_e == 0.5
        assert params.c_dollar == 2.0
        assert params.c_m == 0.3  # V9 memory cost weight
        assert params.beta == 0.1
        assert params.eta == 0.05
    
    def test_custom_parameters(self):
        """Test custom cost parameters"""
        params = CostParameters(
            c_t=2.0, c_e=1.0, c_dollar=3.0, c_m=0.5,
            beta=0.2, eta=0.1
        )
        assert params.c_t == 2.0
        assert params.c_e == 1.0
        assert params.c_dollar == 3.0
        assert params.c_m == 0.5
        assert params.beta == 0.2
        assert params.eta == 0.1

class TestCRMCostModel:
    """Test CRM cost model functionality"""
    
    def setup_method(self):
        """Setup test fixtures"""
        self.cost_model = CRMCostModel()
        self.state_before = PlannerState(max_tokens=8000, current_tokens=4000)
        self.state_after = PlannerState(max_tokens=8000, current_tokens=3000)
        
        # Add sample data to working memory
        sample_data = List_([
            Atom("test", "symbol"),
            List_([Atom("nested", "symbol"), Atom("data", "string")])
        ])
        self.state_before.add_to_working_memory("test/path", sample_data)
    
    def test_collapse_cost_computation(self):
        """Test collapse action cost computation"""
        action = CollapseAction(
            target=Path(["test", "path"]),
            summary_policy="extractive_pointers"
        )
        
        cost = self.cost_model.compute_memory_cost(action, self.state_before, self.state_after)
        
        # Should be positive base cost with size penalty and savings benefit
        assert isinstance(cost, float)
        assert cost > 0  # Should have positive base cost despite savings
    
    def test_expand_cost_computation(self):
        """Test expand action cost computation"""
        action = ExpandAction(ref="test-ref-123", policy="voi_threshold")
        
        # Create state with larger working memory after expansion
        state_after_expand = PlannerState(max_tokens=8000, current_tokens=5000)
        large_data = List_([
            Atom("expanded", "symbol"),
            List_([Atom("large", "symbol"), Atom("dataset", "string")] * 10)
        ])
        state_after_expand.add_to_working_memory("expanded/path", large_data)
        
        cost = self.cost_model.compute_memory_cost(action, self.state_before, state_after_expand)
        
        # Should be positive cost for retrieval and size increase
        assert isinstance(cost, float)
        assert cost > 0
    
    def test_index_cost_computation(self):
        """Test create-index action cost computation"""
        action = CreateIndexAction(
            name="test-index",
            type="event-log",
            key="ts"
        )
        
        cost = self.cost_model.compute_memory_cost(action, self.state_before, self.state_after)
        
        # Should be high cost for index creation
        assert isinstance(cost, float)
        assert cost >= 2.0  # Base cost of index creation
    
    def test_query_cost_computation(self):
        """Test query action cost computation"""
        predicate = List_([Atom("and", "symbol"), 
                          List_([Atom(">", "symbol"), Atom("ts", "symbol"), Atom("1000", "number")])])
        
        action = QueryAction(
            index="test-index",
            predicate=predicate,
            limit=10
        )
        
        cost = self.cost_model.compute_memory_cost(action, self.state_before, self.state_after)
        
        # Should include base cost + limit cost + loading cost
        expected_min_cost = 0.8 + 0.02 * 10 + 0.1 * 10  # base + limit + loading
        assert isinstance(cost, float)
        assert cost >= expected_min_cost
    
    def test_gc_mark_cost_computation(self):
        """Test gc-mark action cost computation"""
        action = GCMarkAction(target=Path(["test", "path"]), reason="memory_pressure")
        
        cost = self.cost_model.compute_memory_cost(action, self.state_before, self.state_after)
        
        # Should be very low cost for marking
        assert isinstance(cost, float)
        assert cost == 0.1
    
    def test_gc_sweep_cost_computation(self):
        """Test gc-sweep action cost computation"""
        action = GCSweepAction(policy="periodic")
        
        cost = self.cost_model.compute_memory_cost(action, self.state_before, self.state_after)
        
        # Should include base cost + pressure cost
        assert isinstance(cost, float)
        assert cost >= 0.5  # At least base cost
    
    def test_extended_utility_computation(self):
        """Test extended V9 utility formula"""
        action = CollapseAction(
            target=Path(["test"]),
            summary_policy="extractive_pointers"
        )
        
        # Test parameters
        delta_r = 10.0    # Expected return
        delta_t = 2.0     # Time cost
        delta_e = 1.0     # Energy cost
        delta_dollar = 0.5     # Dollar cost
        delta_m = 0.8     # Memory cost (V9 extension)
        delta_h = 5.0     # Information value
        var_r = 2.0      # Return variance
        
        utility = self.cost_model.compute_extended_utility(
            action, delta_r, delta_t, delta_e, delta_dollar, delta_m, delta_h, var_r
        )
        
        # Verify utility computation
        params = self.cost_model.params
        expected_cost = (params.c_t * delta_t + 
                        params.c_e * delta_e + 
                        params.c_dollar * delta_dollar + 
                        params.c_m * delta_m)
        expected_utility = (delta_r / expected_cost + 
                           params.beta * delta_h - 
                           params.eta * var_r)
        
        assert abs(utility - expected_utility) < 1e-6
    
    def test_memory_cost_sign_consistency(self):
        """Test that memory costs have consistent signs"""
        # Collapse should have positive cost (work required)
        collapse_action = CollapseAction(
            target=Path(["test"]),
            summary_policy="extractive_pointers"
        )
        collapse_cost = self.cost_model.compute_memory_cost(
            collapse_action, self.state_before, self.state_after
        )
        assert collapse_cost >= 0  # Non-negative cost
        
        # Expand should have positive cost (retrieval work)
        expand_action = ExpandAction(ref="test-ref", policy="pressure_and_voi")
        expand_cost = self.cost_model.compute_memory_cost(
            expand_action, self.state_before, self.state_after
        )
        assert expand_cost > 0
        
        # GC mark should be very low positive cost
        gc_mark_action = GCMarkAction(target=Path(["test"]), reason="low_usage")
        gc_mark_cost = self.cost_model.compute_memory_cost(
            gc_mark_action, self.state_before, self.state_after
        )
        assert gc_mark_cost > 0
        assert gc_mark_cost < 0.2  # Should be very low
    
    def test_memory_cost_magnitude_consistency(self):
        """Test that memory costs have reasonable relative magnitudes"""
        # Create index should be more expensive than query
        index_action = CreateIndexAction(name="test", type="event-log", key="ts")
        index_cost = self.cost_model.compute_memory_cost(
            index_action, self.state_before, self.state_after
        )
        
        query_action = QueryAction(
            index="test", 
            predicate=List_([Atom("true", "symbol")]),
            limit=5
        )
        query_cost = self.cost_model.compute_memory_cost(
            query_action, self.state_before, self.state_after
        )
        
        assert index_cost > query_cost  # Index creation more expensive than query
        
        # GC mark should be cheaper than GC sweep
        gc_mark_action = GCMarkAction(target=Path(["test"]), reason="cleanup")
        gc_mark_cost = self.cost_model.compute_memory_cost(
            gc_mark_action, self.state_before, self.state_after
        )
        
        gc_sweep_action = GCSweepAction(policy="periodic")
        gc_sweep_cost = self.cost_model.compute_memory_cost(
            gc_sweep_action, self.state_before, self.state_after
        )
        
        assert gc_mark_cost < gc_sweep_cost  # Marking cheaper than sweeping
    
    def test_zero_cost_prevention(self):
        """Test that utility computation prevents division by zero"""
        utility = self.cost_model.compute_extended_utility(
            None, 10.0, 0.0, 0.0, 0.0, 0.0, 5.0, 2.0
        )
        
        # Should not raise exception and should return finite value
        assert math.isfinite(utility)
        assert utility > 0  # With zero costs, return/cost ratio should be high

class TestFactoryFunctions:
    """Test factory functions"""
    
    def test_create_crm_cost_model_default(self):
        """Test creating CRM cost model with defaults"""
        cost_model = create_crm_cost_model()
        assert isinstance(cost_model, CRMCostModel)
        assert cost_model.params.c_m == 0.3
    
    def test_create_crm_cost_model_custom(self):
        """Test creating CRM cost model with custom parameters"""
        custom_params = CostParameters(c_m=0.5)
        cost_model = create_crm_cost_model(custom_params)
        assert isinstance(cost_model, CRMCostModel)
        assert cost_model.params.c_m == 0.5
    
    def test_default_crm_costs(self):
        """Test default CRM cost constants"""
        assert DEFAULT_CRM_COSTS.c_t == 1.0
        assert DEFAULT_CRM_COSTS.c_e == 0.5
        assert DEFAULT_CRM_COSTS.c_dollar == 2.0
        assert DEFAULT_CRM_COSTS.c_m == 0.3
        assert DEFAULT_CRM_COSTS.beta == 0.1
        assert DEFAULT_CRM_COSTS.eta == 0.05

class TestIntegrationScenarios:
    """Test realistic integration scenarios"""
    
    def setup_method(self):
        """Setup integration test fixtures"""
        self.cost_model = CRMCostModel()
        
        # Create realistic state with store
        self.state = PlannerState(max_tokens=8000)
        
        # Add multiple items to working memory
        for i in range(5):
            data = List_([
                Atom(f"item_{i}", "symbol"),
                Atom(str(i * 100), "number")
            ])
            self.state.add_to_working_memory(f"path_{i}", data)
    
    def test_memory_pressure_workflow_costs(self):
        """Test costs for typical memory pressure workflow"""
        # Simulate memory pressure situation
        high_pressure_state = PlannerState(max_tokens=1000, current_tokens=900)
        
        # GC mark cost under pressure
        gc_mark = GCMarkAction(target=Path(["path_0"]), reason="memory_pressure")
        mark_cost = self.cost_model.compute_memory_cost(
            gc_mark, high_pressure_state, high_pressure_state
        )
        
        # GC sweep cost under pressure  
        gc_sweep = GCSweepAction(policy="on_pressure")
        sweep_cost = self.cost_model.compute_memory_cost(
            gc_sweep, high_pressure_state, self.state  # After cleanup
        )
        
        # Collapse cost after cleanup
        collapse = CollapseAction(
            target=Path(["path_1"]),
            summary_policy="abstractive_intervals"
        )
        collapse_cost = self.cost_model.compute_memory_cost(
            collapse, self.state, self.state
        )
        
        # Verify reasonable cost ordering
        assert mark_cost < sweep_cost  # Marking cheaper than sweeping
        assert collapse_cost > mark_cost  # Collapse more work than marking
    
    def test_utility_ranking_consistency(self):
        """Test that utility rankings are consistent with cost model"""
        # High return, low cost action should have high utility
        high_utility = self.cost_model.compute_extended_utility(
            None, 20.0, 0.1, 0.1, 0.1, 0.1, 10.0, 1.0
        )
        
        # Low return, high cost action should have low utility
        low_utility = self.cost_model.compute_extended_utility(
            None, 2.0, 5.0, 3.0, 4.0, 2.0, 1.0, 10.0
        )
        
        assert high_utility > low_utility
        
        # Medium scenario
        medium_utility = self.cost_model.compute_extended_utility(
            None, 10.0, 2.0, 1.0, 1.0, 1.0, 5.0, 3.0
        )
        
        assert high_utility > medium_utility > low_utility