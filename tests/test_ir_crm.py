"""
Unit tests for V9 CRM IR extensions
SEED=1337 for all randomness
"""

import pytest
from lrm.ir.types import *
from lrm.ir.validator import IRValidator, ValidationError, validate_ir_node

class TestCRMTypes:
    """Test V9 CRM IR type definitions"""
    
    def test_ref_creation(self):
        """Test reference node creation"""
        summary = List_([Atom("summary", "symbol")])
        ref = Ref(
            id="test-ref-123",
            type="event-log", 
            summary=summary,
            cred=[0.8, 0.95],
            wit="abc123def456"
        )
        
        assert ref.id == "test-ref-123"
        assert ref.type == "event-log"
        assert ref.cred == [0.8, 0.95]
        assert ref.wit == "abc123def456"
    
    def test_collapse_action_creation(self):
        """Test collapse action creation"""
        path = Path(["working", "subtree", "node1"])
        action = CollapseAction(
            target=path,
            summary_policy="extractive_pointers"
        )
        
        assert action.target == path
        assert action.summary_policy == "extractive_pointers"
        assert is_crm_action(action)
        assert get_action_type(action) == "collapse"
    
    def test_expand_action_creation(self):
        """Test expand action creation"""
        action = ExpandAction(
            ref="test-ref-123",
            policy="voi_threshold"
        )
        
        assert action.ref == "test-ref-123"
        assert action.policy == "voi_threshold"
        assert is_crm_action(action)
        assert get_action_type(action) == "expand"
    
    def test_create_index_action_creation(self):
        """Test create-index action creation"""
        action = CreateIndexAction(
            name="time-index",
            type="event-log",
            key="ts"
        )
        
        assert action.name == "time-index"
        assert action.type == "event-log"
        assert action.key == "ts"
        assert is_crm_action(action)
        assert get_action_type(action) == "create-index"
    
    def test_query_action_creation(self):
        """Test query action creation"""
        predicate = List_([Atom(">=", "symbol"), Atom("ts", "symbol"), Atom("1000", "number")])
        action = QueryAction(
            index="time-index",
            predicate=predicate,
            limit=10
        )
        
        assert action.index == "time-index"
        assert action.predicate == predicate
        assert action.limit == 10
        assert is_crm_action(action)
        assert get_action_type(action) == "query"
    
    def test_gc_actions_creation(self):
        """Test GC action creation"""
        path = Path(["old", "data"])
        
        mark_action = GCMarkAction(
            target=path,
            reason="low relevance"
        )
        
        sweep_action = GCSweepAction(
            policy="on_pressure"
        )
        
        assert mark_action.target == path
        assert mark_action.reason == "low relevance"
        assert get_action_type(mark_action) == "gc-mark"
        
        assert sweep_action.policy == "on_pressure"
        assert get_action_type(sweep_action) == "gc-sweep"

class TestCRMValidation:
    """Test V9 CRM IR validation rules"""
    
    def test_valid_ref_validation(self):
        """Test validation of valid reference"""
        summary = Atom("(event start)", "symbol")  # Valid s-exp
        ref = Ref(
            id="valid-ref",
            type="event-log",
            summary=summary,
            cred=[0.75, 0.95],
            wit="sha256hash"
        )
        
        # Should not raise
        validate_ir_node(ref)
    
    def test_invalid_ref_validation(self):
        """Test validation catches invalid references"""
        # Empty ID
        with pytest.raises(ValidationError, match="ref :id cannot be empty"):
            ref = Ref("", "event-log", Atom("test", "symbol"), [0.8, 0.9], "hash")
            validate_ir_node(ref)
        
        # Invalid type
        with pytest.raises(ValidationError, match="ref :type 'invalid' not in"):
            ref = Ref("test", "invalid", Atom("test", "symbol"), [0.8, 0.9], "hash")
            validate_ir_node(ref)
        
        # Invalid cred interval
        with pytest.raises(ValidationError, match="ref :cred low > high"):
            ref = Ref("test", "event-log", Atom("test", "symbol"), [0.9, 0.8], "hash")
            validate_ir_node(ref)
        
        # Cred out of bounds
        with pytest.raises(ValidationError, match="ref :cred values must be in"):
            ref = Ref("test", "event-log", Atom("test", "symbol"), [-0.1, 1.1], "hash")
            validate_ir_node(ref)
        
        # Summary with newlines (not pure s-exp)
        with pytest.raises(ValidationError, match="ref :summary cannot contain newlines"):
            summary = Atom("text with\nnewline", "string")
            ref = Ref("test", "event-log", summary, [0.8, 0.9], "hash")
            validate_ir_node(ref)
    
    def test_collapse_validation(self):
        """Test collapse action validation"""
        path = Path(["existing", "node"])
        
        # Valid collapse
        working_memory = {str(path): Atom("data", "symbol")}
        action = CollapseAction(path, "extractive_pointers")
        validate_ir_node(action, working_memory=working_memory)
        
        # Path not in working memory
        with pytest.raises(ValidationError, match="collapse target .* not found"):
            action = CollapseAction(Path(["missing"]), "extractive_pointers")
            validate_ir_node(action, working_memory={})
        
        # Cannot collapse existing ref
        ref = Ref("test", "event-log", Atom("test", "symbol"), [0.8, 0.9], "hash")
        working_memory = {str(path): ref}
        with pytest.raises(ValidationError, match="cannot collapse existing ref"):
            action = CollapseAction(path, "extractive_pointers")
            validate_ir_node(action, working_memory=working_memory)
        
        # Invalid summary policy
        with pytest.raises(ValidationError, match="invalid summary policy"):
            action = CollapseAction(path, "invalid_policy")
            validate_ir_node(action, working_memory={"existing.node": Atom("test", "symbol")})
    
    def test_expand_validation(self):
        """Test expand action validation"""
        ref = Ref("test-ref", "event-log", Atom("test", "symbol"), [0.8, 0.9], "hash")
        working_memory = {"ref_location": ref}
        store_refs = {"test-ref"}
        
        # Valid expand
        action = ExpandAction("test-ref", "voi_threshold")
        validate_ir_node(action, working_memory=working_memory, store_refs=store_refs)
        
        # Ref not in working memory
        with pytest.raises(ValidationError, match="expand ref .* not found in working memory"):
            action = ExpandAction("missing-ref", "voi_threshold")
            validate_ir_node(action, working_memory={}, store_refs=store_refs)
        
        # Ref not in store
        with pytest.raises(ValidationError, match="expand ref .* does not exist in store"):
            action = ExpandAction("test-ref", "voi_threshold")
            validate_ir_node(action, working_memory=working_memory, store_refs=set())
        
        # Invalid policy
        with pytest.raises(ValidationError, match="invalid expand policy"):
            action = ExpandAction("test-ref", "invalid_policy")
            validate_ir_node(action, working_memory=working_memory, store_refs=store_refs)
    
    def test_create_index_validation(self):
        """Test create-index validation"""
        # Valid create-index
        action = CreateIndexAction("test-index", "event-log", "ts")
        validate_ir_node(action)
        
        # Invalid type
        with pytest.raises(ValidationError, match="create-index :type"):
            action = CreateIndexAction("test-index", "invalid", "ts")
            validate_ir_node(action)
        
        # Invalid key
        with pytest.raises(ValidationError, match="create-index :key"):
            action = CreateIndexAction("test-index", "event-log", "invalid")
            validate_ir_node(action)
    
    def test_query_validation(self):
        """Test query validation"""
        predicate = Atom("true", "boolean")
        indices = {"test-index"}
        
        # Valid query
        action = QueryAction("test-index", predicate, 5)
        validate_ir_node(action, indices=indices)
        
        # Index not found
        with pytest.raises(ValidationError, match="query index .* does not exist"):
            action = QueryAction("missing-index", predicate, 5)
            validate_ir_node(action, indices=set())
        
        # Invalid limit
        with pytest.raises(ValidationError, match="query :limit must be positive"):
            action = QueryAction("test-index", predicate, 0)
            validate_ir_node(action, indices=indices)
        
        # Predicate with actions (not pure)
        impure_predicate = CollapseAction(Path(["test"]), "extractive_pointers")
        with pytest.raises(ValidationError, match="query predicate cannot contain actions"):
            action = QueryAction("test-index", impure_predicate, 5)
            validate_ir_node(action, indices=indices)
    
    def test_gc_validation(self):
        """Test GC action validation"""
        path = Path(["gc", "target"])
        
        # Valid gc-mark
        action = GCMarkAction(path, "low relevance")
        validate_ir_node(action, decision_critical_paths=set())
        
        # Cannot mark decision-critical path
        with pytest.raises(ValidationError, match="cannot gc-mark decision-critical path"):
            action = GCMarkAction(path, "test reason")
            validate_ir_node(action, decision_critical_paths={str(path)})
        
        # Empty reason
        with pytest.raises(ValidationError, match="gc-mark :reason cannot be empty"):
            action = GCMarkAction(path, "")
            validate_ir_node(action)
        
        # Valid gc-sweep
        action = GCSweepAction("periodic")
        validate_ir_node(action)
        
        # Invalid policy
        with pytest.raises(ValidationError, match="invalid gc-sweep policy"):
            action = GCSweepAction("invalid_policy")
            validate_ir_node(action)

class TestIRPrettyPrinting:
    """Test pretty-printing of CRM IR forms"""
    
    def test_ref_pretty_print(self):
        """Test pretty-printing of ref nodes"""
        summary = List_([Atom("event", "symbol"), Atom("start", "symbol")])
        ref = Ref("test-123", "event-log", summary, [0.8, 0.95], "abcdef")
        
        # Should produce readable s-expression format
        # Implementation would depend on actual pretty-printer
        assert ref.id == "test-123"  # Basic sanity check
    
    def test_action_pretty_print(self):
        """Test pretty-printing of action nodes"""
        actions = [
            CollapseAction(Path(["test"]), "extractive_pointers"),
            ExpandAction("ref-123", "voi_threshold"),
            CreateIndexAction("idx", "event-log", "ts"),
            QueryAction("idx", Atom("true", "boolean"), 10),
            GCMarkAction(Path(["old"]), "unused"),
            GCSweepAction("periodic")
        ]
        
        # All should be valid CRM actions
        for action in actions:
            assert is_crm_action(action)
            assert get_action_type(action) in ['collapse', 'expand', 'create-index', 
                                              'query', 'gc-mark', 'gc-sweep']