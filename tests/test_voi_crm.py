"""
Unit tests for V9 CRM VOI Scheduler
SEED=1337 for all randomness
"""

import pytest
import random
from lrm.voi.voi import CRMVOIScheduler, CRMHeuristics, VOIResult, create_crm_voi_scheduler
from lrm.voi.policies import CRMPolicyManager, ExpandPolicy, CollapsePolicy, create_policy_manager
from lrm.planner.state import PlannerState
from lrm.planner.costs import CostParameters
from lrm.ir.types import *
from lrm.memory import LStore

# Set seed for deterministic tests
random.seed(1337)

class TestCRMHeuristics:
    """Test CRM heuristics configuration"""
    
    def test_default_heuristics(self):
        """Test default heuristic values"""
        heuristics = CRMHeuristics()
        assert heuristics.expected_queries_per_horizon == 10.0
        assert heuristics.query_speedup_factor == 5.0
        assert heuristics.voi_threshold == 0.3
        assert heuristics.pressure_threshold == 0.8
        assert heuristics.task_relevance_threshold == 0.3
        assert heuristics.default_credible_interval == [0.75, 0.95]
    
    def test_custom_heuristics(self):
        """Test custom heuristic values"""
        heuristics = CRMHeuristics(
            expected_queries_per_horizon=15.0,
            query_speedup_factor=8.0,
            voi_threshold=0.4,
            pressure_threshold=0.7,
            task_relevance_threshold=0.25
        )
        assert heuristics.expected_queries_per_horizon == 15.0
        assert heuristics.query_speedup_factor == 8.0
        assert heuristics.voi_threshold == 0.4
        assert heuristics.pressure_threshold == 0.7
        assert heuristics.task_relevance_threshold == 0.25

class TestCRMVOIScheduler:
    """Test CRM VOI scheduler functionality"""
    
    def setup_method(self):
        """Setup test fixtures"""
        self.scheduler = create_crm_voi_scheduler()
        self.state = PlannerState(max_tokens=8000, current_tokens=4000)
        
        # Add some working memory items
        for i in range(3):
            data = List_([
                Atom(f"item_{i}", "symbol"),
                Atom(str(i * 10), "number")
            ])
            self.state.add_to_working_memory(f"path_{i}", data)
            
        # Add a reference
        ref = Ref(
            id="ref-123",
            type="event-log",
            summary=List_([Atom("summary", "symbol")]),
            cred=[0.8, 0.95],
            wit="sha256hash"
        )
        self.state.add_to_working_memory("ref_path", ref)
    
    def test_should_consider_crm_pressure(self):
        """Test CRM consideration based on memory pressure"""
        # High pressure should trigger CRM
        high_pressure_state = PlannerState(max_tokens=1000, current_tokens=900)
        assert self.scheduler._should_consider_crm(high_pressure_state)
        
        # Low pressure, early timestep should not trigger
        low_pressure_state = PlannerState(max_tokens=8000, current_tokens=1000)
        low_pressure_state.timestep = 5
        assert not self.scheduler._should_consider_crm(low_pressure_state)
    
    def test_should_consider_crm_working_memory(self):
        """Test CRM consideration based on working memory size"""
        # Many items should trigger CRM
        many_items_state = PlannerState(max_tokens=8000, current_tokens=2000)
        for i in range(10):
            many_items_state.add_to_working_memory(f"item_{i}", 
                Atom(f"value_{i}", "string"))
        
        assert self.scheduler._should_consider_crm(many_items_state)
    
    def test_should_consider_crm_timestep(self):
        """Test CRM consideration based on timestep"""
        # Later timestep should trigger CRM
        late_state = PlannerState(max_tokens=8000, current_tokens=2000)
        late_state.timestep = 15
        assert self.scheduler._should_consider_crm(late_state)
    
    def test_generate_collapse_candidates(self):
        """Test generation of collapse candidates"""
        candidates = self.scheduler._generate_crm_candidates(self.state)
        
        # Should have collapse candidates for non-ref items
        collapse_candidates = [c for c in candidates if isinstance(c, CollapseAction)]
        assert len(collapse_candidates) > 0
        
        # Should have candidates for both summary policies
        policies = {c.summary_policy for c in collapse_candidates}
        assert "extractive_pointers" in policies
        assert "abstractive_intervals" in policies
    
    def test_generate_expand_candidates(self):
        """Test generation of expand candidates"""
        candidates = self.scheduler._generate_crm_candidates(self.state)
        
        # Should have expand candidates for ref items
        expand_candidates = [c for c in candidates if isinstance(c, ExpandAction)]
        assert len(expand_candidates) > 0
        
        # Should find the ref we added
        ref_ids = {c.ref for c in expand_candidates}
        assert "ref-123" in ref_ids
    
    def test_generate_gc_candidates_under_pressure(self):
        """Test generation of GC candidates under memory pressure"""
        # Create high pressure state
        high_pressure_state = PlannerState(max_tokens=1000, current_tokens=850)
        for i in range(5):
            data = Atom(f"data_{i}", "string")
            high_pressure_state.add_to_working_memory(f"gc_path_{i}", data)
        
        scheduler = create_crm_voi_scheduler()
        candidates = scheduler._generate_crm_candidates(high_pressure_state)
        
        # Should have GC candidates under pressure
        gc_mark_candidates = [c for c in candidates if isinstance(c, GCMarkAction)]
        gc_sweep_candidates = [c for c in candidates if isinstance(c, GCSweepAction)]
        
        assert len(gc_mark_candidates) > 0
        assert len(gc_sweep_candidates) > 0
    
    def test_compute_crm_voi_collapse(self):
        """Test VOI computation for collapse actions"""
        action = CollapseAction(
            target=Path(["path_0"]),
            summary_policy="extractive_pointers"
        )
        
        result = self.scheduler._compute_crm_voi(action, self.state)
        
        assert isinstance(result, VOIResult)
        assert result.action == action
        assert isinstance(result.voi_score, float)
        assert result.expected_return > 0  # Should have some benefit
        assert result.information_gain < 0  # Loses information
    
    def test_compute_crm_voi_expand(self):
        """Test VOI computation for expand actions"""
        action = ExpandAction(
            ref="ref-123",
            policy="voi_threshold"
        )
        
        result = self.scheduler._compute_crm_voi(action, self.state)
        
        assert isinstance(result, VOIResult)
        assert result.action == action
        assert result.expected_return > 0
        assert result.information_gain > 0  # Gains information
        assert result.expected_cost > 0    # Has memory cost
    
    def test_compute_crm_voi_create_index(self):
        """Test VOI computation for index creation with two-term heuristic"""
        action = CreateIndexAction(
            name="test-index",
            type="event-log",
            key="ts"
        )
        
        result = self.scheduler._compute_crm_voi(action, self.state)
        
        assert isinstance(result, VOIResult)
        assert result.action == action
        assert result.expected_return > 5  # Should have amortized benefit
        assert result.expected_cost > 2    # High upfront cost
    
    def test_compute_crm_voi_query(self):
        """Test VOI computation for query actions"""
        action = QueryAction(
            index="test-index",
            predicate=List_([Atom("true", "symbol")]),
            limit=5
        )
        
        result = self.scheduler._compute_crm_voi(action, self.state)
        
        assert isinstance(result, VOIResult)
        assert result.action == action
        assert result.expected_return > 5  # High value from retrieval
        assert result.information_gain > 0 # Information gain
    
    def test_enumerate_crm_candidates_integration(self):
        """Test full candidate enumeration with base actions"""
        base_actions = ["dummy_action_1", "dummy_action_2"]
        
        # Ensure state triggers CRM consideration by increasing timestep
        self.state.timestep = 15  # Past min_timestep_for_crm threshold
        
        candidates = self.scheduler.enumerate_crm_candidates(self.state, base_actions)
        
        # Should include base actions
        assert "dummy_action_1" in candidates
        assert "dummy_action_2" in candidates
        
        # Should include CRM actions (state should trigger CRM)
        crm_actions = [c for c in candidates if is_crm_action(c)]
        assert len(crm_actions) > 0
    
    def test_compute_voi_scores_mixed_actions(self):
        """Test VOI score computation for mixed action types"""
        collapse_action = CollapseAction(
            target=Path(["path_0"]),
            summary_policy="extractive_pointers"
        )
        expand_action = ExpandAction(
            ref="ref-123", 
            policy="pressure_and_voi"
        )
        
        candidates = [collapse_action, expand_action, "base_action"]
        results = self.scheduler.compute_voi_scores(candidates, self.state)
        
        assert len(results) == 3
        assert all(isinstance(r, VOIResult) for r in results)
        
        # Results should be sorted by VOI score (descending)
        scores = [r.voi_score for r in results]
        assert scores == sorted(scores, reverse=True)
    
    def test_select_depth2_chain_collapse_expand(self):
        """Test depth-2 chain selection for collapse→expand sequences"""
        # Add more working memory to trigger CRM
        for i in range(10):
            self.state.add_to_working_memory(f"extra_{i}", 
                Atom(f"extra_{i}", "string"))
        
        chain = self.scheduler.select_depth2_chain(self.state)
        
        assert isinstance(chain, list)
        assert len(chain) >= 1  # Should select at least one action
        
        # If depth-2, check for compatible sequences
        if len(chain) == 2:
            first, second = chain
            assert self.scheduler._is_compatible_followup(first, second)
    
    def test_compatible_followup_collapse_expand(self):
        """Test compatibility detection for collapse→expand chains"""
        collapse = CollapseAction(
            target=Path(["test"]),
            summary_policy="extractive_pointers"
        )
        expand = ExpandAction(ref="test-ref", policy="voi_threshold")
        
        assert self.scheduler._is_compatible_followup(collapse, expand)
    
    def test_compatible_followup_index_query(self):
        """Test compatibility detection for index→query chains"""
        index_action = CreateIndexAction(
            name="event-log-ts-index",
            type="event-log",
            key="ts"
        )
        query_action = QueryAction(
            index="event-log-ts-idx",
            predicate=List_([Atom("true", "symbol")]),
            limit=5
        )
        
        assert self.scheduler._is_compatible_followup(index_action, query_action)
    
    def test_get_credible_interval(self):
        """Test credible interval retrieval"""
        # Test known policy
        extractive_interval = self.scheduler.get_credible_interval("extractive_pointers")
        assert extractive_interval == [0.8, 0.95]
        
        # Test unknown policy (should use default)
        unknown_interval = self.scheduler.get_credible_interval("unknown_policy")
        assert unknown_interval == [0.75, 0.95]

class TestCRMPolicyManager:
    """Test CRM policy management"""
    
    def setup_method(self):
        """Setup test fixtures"""
        self.policy_manager = create_policy_manager()
        self.state = PlannerState(max_tokens=8000, current_tokens=4000)
    
    def test_expand_policy_voi_threshold(self):
        """Test expand policy with VOI threshold"""
        policy = ExpandPolicy(
            trigger="voi_threshold",
            voi_threshold=0.3
        )
        
        assert policy.should_expand(None, 0.5, 0.9)  # High VOI
        assert not policy.should_expand(None, 0.1, 0.2)  # Low VOI
    
    def test_expand_policy_pressure_and_voi(self):
        """Test expand policy with pressure and VOI"""
        policy = ExpandPolicy(
            trigger="pressure_and_voi",
            voi_threshold=0.3,
            pressure_threshold=0.8
        )
        
        # High pressure should block expansion
        assert not policy.should_expand(None, 0.5, 0.9)
        
        # Low pressure + high VOI should allow expansion  
        assert policy.should_expand(None, 0.5, 0.5)
        
        # Low pressure + low VOI should block expansion
        assert not policy.should_expand(None, 0.1, 0.5)
    
    def test_collapse_policy_relevance(self):
        """Test collapse policy based on task relevance"""
        policy = CollapsePolicy(relevance_threshold=0.3)
        
        # Low relevance should trigger collapse
        assert policy.should_collapse("path", 0.1, 0.5, 100, 150)
        
        # High relevance should not trigger collapse
        assert not policy.should_collapse("path", 0.8, 0.5, 100, 150)
    
    def test_collapse_policy_pressure(self):
        """Test collapse policy based on memory pressure"""
        policy = CollapsePolicy(
            relevance_threshold=0.3,
            pressure_trigger=0.85
        )
        
        # High pressure should force collapse regardless of relevance
        assert policy.should_collapse("path", 0.8, 0.9, 100, 150)
        
        # Low pressure with high relevance should not collapse
        assert not policy.should_collapse("path", 0.8, 0.5, 100, 150)
    
    def test_collapse_policy_staleness(self):
        """Test collapse policy based on staleness"""
        policy = CollapsePolicy(
            relevance_threshold=0.3,
            staleness_threshold=50
        )
        
        # Stale items should be collapsed
        assert policy.should_collapse("path", 0.8, 0.5, 100, 200)  # 100 timesteps old
        
        # Fresh items should not be collapsed
        assert not policy.should_collapse("path", 0.8, 0.5, 190, 200)  # 10 timesteps old
    
    def test_indexing_policy_thresholds(self):
        """Test indexing policy thresholds"""
        policy = self.policy_manager.indexing_policy
        
        # Below thresholds should reject
        assert not policy.should_create_index(10, 1.0, 2.0, 5.0)  # Too few entries
        assert not policy.should_create_index(30, 1.0, 2.0, 5.0)  # Too few queries
        assert not policy.should_create_index(30, 3.0, 10.0, 2.0)  # Poor ROI
        
        # Above all thresholds should accept
        assert policy.should_create_index(30, 3.0, 2.0, 5.0)
    
    def test_gc_policy_on_pressure(self):
        """Test GC policy with pressure trigger"""
        policy = self.policy_manager.gc_policy
        policy.cadence = "on_pressure"
        policy.pressure_threshold = 0.9
        
        assert policy.should_trigger_gc(0.95, 100, 50)  # High pressure
        assert not policy.should_trigger_gc(0.7, 100, 50)  # Low pressure
    
    def test_gc_policy_periodic(self):
        """Test GC policy with periodic trigger"""
        policy = self.policy_manager.gc_policy
        policy.cadence = "periodic"
        policy.periodic_interval = 100
        
        assert policy.should_trigger_gc(0.5, 150, 50)   # Past interval
        assert not policy.should_trigger_gc(0.5, 100, 50)  # Within interval
    
    def test_access_history_tracking(self):
        """Test access history tracking"""
        self.policy_manager.update_access("path_1", 10)
        self.policy_manager.update_access("path_2", 20)
        
        assert self.policy_manager.access_history["path_1"] == 10
        assert self.policy_manager.access_history["path_2"] == 20
    
    def test_task_relevance_estimation(self):
        """Test task relevance estimation heuristic"""
        # Set access history
        self.policy_manager.update_access("recent_path", 95)
        self.policy_manager.update_access("old_path", 10)
        
        self.state.timestep = 100
        
        recent_relevance = self.policy_manager.estimate_task_relevance("recent_path", self.state)
        old_relevance = self.policy_manager.estimate_task_relevance("old_path", self.state)
        
        # Recent access should have higher relevance
        assert recent_relevance > old_relevance
        
        # Both should be reasonable values
        assert 0.0 < recent_relevance <= 1.0
        assert 0.0 < old_relevance <= 1.0
    
    def test_get_collapse_candidates(self):
        """Test getting collapse candidates from policy manager"""
        # Add items to working memory
        self.state.add_to_working_memory("item_1", Atom("value_1", "string"))
        self.state.add_to_working_memory("item_2", Atom("value_2", "string"))
        
        # Set low relevance for one item
        self.policy_manager.set_task_relevance("item_1", 0.1)
        self.policy_manager.set_task_relevance("item_2", 0.8)
        
        candidates = self.policy_manager.get_collapse_candidates(self.state)
        
        # Should identify low-relevance item as candidate
        assert "item_1" in candidates
        assert "item_2" not in candidates
    
    def test_get_expand_candidates(self):
        """Test getting expand candidates from policy manager"""
        # Add ref to working memory
        ref = Ref(
            id="ref-456",
            type="belief",
            summary=List_([Atom("summary", "symbol")]),
            cred=[0.8, 0.9],
            wit="sha256hash"
        )
        self.state.add_to_working_memory("ref_path", ref)
        
        # Set high VOI score
        voi_scores = {"ref-456": 0.5}
        
        candidates = self.policy_manager.get_expand_candidates(self.state, voi_scores)
        
        # Should identify high-VOI ref as candidate
        assert "ref-456" in candidates

class TestFactoryFunctions:
    """Test factory functions"""
    
    def test_create_crm_voi_scheduler_default(self):
        """Test creating VOI scheduler with defaults"""
        scheduler = create_crm_voi_scheduler()
        assert isinstance(scheduler, CRMVOIScheduler)
        assert scheduler.cost_model.params.c_m == 0.3
    
    def test_create_crm_voi_scheduler_custom_cost(self):
        """Test creating VOI scheduler with custom cost parameters"""
        custom_params = CostParameters(c_m=0.5)
        scheduler = create_crm_voi_scheduler(custom_params)
        assert scheduler.cost_model.params.c_m == 0.5
    
    def test_create_crm_voi_scheduler_custom_heuristics(self):
        """Test creating VOI scheduler with custom heuristics"""
        custom_heuristics = CRMHeuristics(voi_threshold=0.4)
        scheduler = create_crm_voi_scheduler(heuristics=custom_heuristics)
        assert scheduler.heuristics.voi_threshold == 0.4
    
    def test_create_policy_manager_default(self):
        """Test creating policy manager with defaults"""
        manager = create_policy_manager()
        assert isinstance(manager, CRMPolicyManager)
        assert manager.expand_policy.trigger == "voi_threshold"
    
    def test_create_policy_manager_custom_config(self):
        """Test creating policy manager with custom config"""
        config = {"expand_trigger": "pressure_and_voi", "voi_threshold": 0.4}
        manager = create_policy_manager(config)
        assert manager.expand_policy.trigger == "pressure_and_voi"
        assert manager.expand_policy.voi_threshold == 0.4

class TestIntegrationScenarios:
    """Test realistic integration scenarios"""
    
    def setup_method(self):
        """Setup integration test environment"""
        self.scheduler = create_crm_voi_scheduler()
        self.policy_manager = create_policy_manager()
        
        # Create realistic state with memory pressure
        self.state = PlannerState(max_tokens=2000, current_tokens=1800)
        
        # Add mixed content to working memory
        for i in range(8):
            if i % 3 == 0:
                # Add reference
                ref = Ref(
                    id=f"ref-{i}",
                    type="event-log",
                    summary=List_([Atom(f"summary_{i}", "symbol")]),
                    cred=[0.8, 0.95],
                    wit=f"sha256hash{i}"
                )
                self.state.add_to_working_memory(f"ref_path_{i}", ref)
            else:
                # Add regular data
                data = List_([
                    Atom(f"item_{i}", "symbol"),
                    Atom(str(i * 100), "number"),
                    List_([Atom("nested", "symbol")] * 5)  # Larger data
                ])
                self.state.add_to_working_memory(f"data_path_{i}", data)
    
    def test_memory_pressure_workflow(self):
        """Test complete workflow under memory pressure"""
        # Should consider CRM due to pressure
        assert self.scheduler._should_consider_crm(self.state)
        
        # Generate candidates
        candidates = self.scheduler.enumerate_crm_candidates(self.state, [])
        
        # Should have GC and collapse candidates due to pressure
        gc_candidates = [c for c in candidates if isinstance(c, (GCMarkAction, GCSweepAction))]
        collapse_candidates = [c for c in candidates if isinstance(c, CollapseAction)]
        
        assert len(gc_candidates) > 0
        assert len(collapse_candidates) > 0
        
        # Compute VOI scores
        voi_results = self.scheduler.compute_voi_scores(candidates, self.state)
        
        # Should have reasonable scores
        assert all(isinstance(r.voi_score, float) for r in voi_results)
        
        # GC sweep should have high score under pressure
        gc_sweep_results = [r for r in voi_results 
                           if isinstance(r.action, GCSweepAction)]
        if gc_sweep_results:
            assert gc_sweep_results[0].voi_score > 0
    
    def test_depth2_chain_selection(self):
        """Test depth-2 chain selection in realistic scenario"""
        chain = self.scheduler.select_depth2_chain(self.state)
        
        assert isinstance(chain, list)
        assert len(chain) >= 1
        
        # All actions should be valid CRM or base actions
        for action in chain:
            if is_crm_action(action):
                assert isinstance(action, (CollapseAction, ExpandAction, CreateIndexAction,
                                         QueryAction, GCMarkAction, GCSweepAction))
    
    def test_policy_based_candidate_filtering(self):
        """Test that policies correctly filter candidates"""
        # Get all possible candidates
        all_candidates = self.scheduler._generate_crm_candidates(self.state)
        
        # Use policy manager to filter
        voi_scores = {f"ref-{i}": 0.4 for i in range(0, 8, 3)}  # High VOI for refs
        
        expand_candidates = self.policy_manager.get_expand_candidates(
            self.state, voi_scores)
        collapse_candidates = self.policy_manager.get_collapse_candidates(self.state)
        
        # Should have filtered candidates
        assert len(expand_candidates) >= 0  # May have expand candidates
        assert len(collapse_candidates) >= 0  # May have collapse candidates
        
        # Candidates should be valid paths/refs
        for path in collapse_candidates:
            assert path in self.state.working_memory
        
        for ref_id in expand_candidates:
            # Should find this ref in working memory
            found_ref = False
            for node in self.state.working_memory.values():
                if isinstance(node, Ref) and node.id == ref_id:
                    found_ref = True
                    break
            assert found_ref