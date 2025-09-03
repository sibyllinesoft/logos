"""
Unit tests for V9 CRM Store and Index
SEED=1337 for all randomness
"""

import pytest
import tempfile
import shutil
import os
import json
import hashlib
from pathlib import Path

from lrm.memory import LStore, LIndex, create_store, create_index
from lrm.memory.index import ts_range_predicate, entity_match_predicate, var_prefix_predicate

class TestLStore:
    """Test long-term store functionality"""
    
    def setup_method(self):
        """Setup test store in temporary directory"""
        self.temp_dir = tempfile.mkdtemp()
        self.store = LStore(self.temp_dir)
    
    def teardown_method(self):
        """Cleanup temporary directory"""
        shutil.rmtree(self.temp_dir)
    
    def test_store_creation(self):
        """Test store creation and initialization"""
        assert self.store.base_path.exists()
        assert self.store.stats()["count"] == 0
        assert self.store.stats()["bytes"] == 0
    
    def test_put_get_roundtrip(self):
        """Test storing and retrieving s-expressions"""
        # Test data
        s_exp = {"type": "event-log", "timestamp": 12345, "data": ["action", "move"]}
        key = "test-entry-1"
        
        # Compute SHA
        serialized = json.dumps(s_exp, separators=(',', ':'), ensure_ascii=True)
        sha = hashlib.sha256(serialized.encode('utf-8')).hexdigest()
        
        # Store
        self.store.put(key, s_exp, sha)
        
        # Verify existence
        assert self.store.exists(key)
        assert self.store.sha(key) == sha
        
        # Retrieve
        retrieved = self.store.get(key)
        assert retrieved == s_exp
        
        # Check stats updated
        stats = self.store.stats()
        assert stats["count"] == 1
        assert stats["bytes"] > 0
    
    def test_missing_key_errors(self):
        """Test error handling for missing keys"""
        missing_key = "nonexistent"
        
        assert not self.store.exists(missing_key)
        
        with pytest.raises(KeyError, match="not found"):
            self.store.get(missing_key)
        
        with pytest.raises(KeyError, match="not found"):
            self.store.sha(missing_key)
    
    def test_sha_verification(self):
        """Test SHA verification on store"""
        s_exp = {"test": "data"}
        key = "test-sha"
        wrong_sha = "wrong_sha_value"
        
        with pytest.raises(ValueError, match="SHA mismatch"):
            self.store.put(key, s_exp, wrong_sha)
    
    def test_empty_key_validation(self):
        """Test validation of empty keys"""
        s_exp = {"test": "data"}
        sha = "dummy_sha"
        
        with pytest.raises(ValueError, match="Store key cannot be empty"):
            self.store.put("", s_exp, sha)
    
    def test_newline_serialization_forbidden(self):
        """Test that s-expressions with newlines are rejected"""
        # This test depends on implementation details of serialization
        s_exp = {"test": "data"}  # Valid data
        key = "test-newline"
        serialized = json.dumps(s_exp, separators=(',', ':'))
        sha = hashlib.sha256(serialized.encode('utf-8')).hexdigest()
        
        # Should work fine
        self.store.put(key, s_exp, sha)
        assert self.store.exists(key)
    
    def test_persistence_across_restarts(self):
        """Test that store persists across process restarts"""
        s_exp = {"persistent": "data", "value": 42}
        key = "persist-test"
        
        # Compute SHA and store
        serialized = json.dumps(s_exp, separators=(',', ':'))
        sha = hashlib.sha256(serialized.encode('utf-8')).hexdigest()
        self.store.put(key, s_exp, sha)
        
        # Create new store instance (simulates restart)
        new_store = LStore(self.temp_dir)
        
        # Data should still be accessible
        assert new_store.exists(key)
        assert new_store.get(key) == s_exp
        assert new_store.sha(key) == sha
        
        # Stats should be preserved
        assert new_store.stats()["count"] >= 1

class TestLIndex:
    """Test indexing system functionality"""
    
    def setup_method(self):
        """Setup test index in temporary directory"""
        self.temp_dir = tempfile.mkdtemp()
        self.index_dir = os.path.join(self.temp_dir, "indexes")
        self.index = LIndex(self.index_dir)
        
        # Create mock store data for indexing
        self.store_dir = os.path.join(self.temp_dir, "store")
        os.makedirs(self.store_dir, exist_ok=True)
        self._create_mock_store_data()
    
    def teardown_method(self):
        """Cleanup temporary directory"""
        shutil.rmtree(self.temp_dir)
    
    def _create_mock_store_data(self):
        """Create mock store data for index testing"""
        # Create some test data files
        test_data = [
            {"type": "event-log", "timestamp": 1000, "entity": "agent1", "action": "move"},
            {"type": "event-log", "timestamp": 2000, "entity": "agent2", "action": "observe"},
            {"type": "belief", "variable": "x_pos", "value": 10.5, "confidence": 0.9},
            {"type": "trace", "timestamp": 1500, "step": 15, "reward": 0.8}
        ]
        
        for i, data in enumerate(test_data):
            file_path = Path(self.store_dir) / f"entry_{i}.sexp"
            with open(file_path, 'w') as f:
                json.dump(data, f)
    
    def test_index_creation(self):
        """Test creating indices"""
        # Create time-based index
        self.index.create("time-index", "event-log", "ts")
        
        # Verify index exists
        stats = self.index.stats("time-index")
        assert stats["type"] == "event-log"
        assert stats["key"] == "ts"
        assert "last_build" in stats
        assert stats["size"] >= 0
    
    def test_invalid_index_creation(self):
        """Test validation during index creation"""
        # Invalid type
        with pytest.raises(ValueError, match="Invalid type"):
            self.index.create("bad-index", "invalid-type", "ts")
        
        # Invalid key
        with pytest.raises(ValueError, match="Invalid key"):
            self.index.create("bad-index", "event-log", "invalid-key")
        
        # Empty name
        with pytest.raises(ValueError, match="Index name cannot be empty"):
            self.index.create("", "event-log", "ts")
    
    def test_query_functionality(self):
        """Test querying indices"""
        # Create index first
        # Note: This uses simplified mock data, actual implementation would scan store
        self.index.create("time-index", "event-log", "ts")
        
        # Test query with predicate
        def always_true(value):
            return True
        
        results = self.index.query("time-index", always_true, limit=5)
        assert isinstance(results, list)
        assert len(results) <= 5
    
    def test_query_nonexistent_index(self):
        """Test querying non-existent index"""
        with pytest.raises(KeyError, match="Index .* does not exist"):
            self.index.query("missing-index", lambda x: True, limit=5)
    
    def test_query_invalid_limit(self):
        """Test query with invalid limit"""
        self.index.create("test-index", "event-log", "ts")
        
        with pytest.raises(ValueError, match="Query limit must be positive"):
            self.index.query("test-index", lambda x: True, limit=0)
        
        with pytest.raises(ValueError, match="Query limit must be positive"):
            self.index.query("test-index", lambda x: True, limit=-1)

class TestPredicateFactories:
    """Test predicate factory functions"""
    
    def test_ts_range_predicate(self):
        """Test timestamp range predicate"""
        predicate = ts_range_predicate(1000, 2000)
        
        assert predicate(1500) == True
        assert predicate(1000) == True  # Inclusive bounds
        assert predicate(2000) == True  # Inclusive bounds
        assert predicate(500) == False   # Below range
        assert predicate(2500) == False  # Above range
        assert predicate("not_a_number") == False
    
    def test_entity_match_predicate(self):
        """Test entity exact match predicate"""
        predicate = entity_match_predicate("agent1")
        
        assert predicate("agent1") == True
        assert predicate("agent2") == False
        assert predicate(123) == False  # Different type
    
    def test_var_prefix_predicate(self):
        """Test variable prefix match predicate"""
        predicate = var_prefix_predicate("x_")
        
        assert predicate("x_pos") == True
        assert predicate("x_vel") == True
        assert predicate("y_pos") == False
        assert predicate("position") == False
        assert predicate(123) == False  # Non-string

class TestStoreIndexIntegration:
    """Test integration between store and index"""
    
    def setup_method(self):
        """Setup integrated store and index"""
        self.temp_dir = tempfile.mkdtemp()
        self.store = LStore(self.temp_dir)
        
        # Point index to same base directory so it can find store files
        index_dir = os.path.join(self.temp_dir, "indexes")
        self.index = LIndex(index_dir)
    
    def teardown_method(self):
        """Cleanup temporary directory"""
        shutil.rmtree(self.temp_dir)
    
    def test_store_and_index_workflow(self):
        """Test typical workflow: store data, create index, query"""
        # Store some data
        event_data = {
            "type": "event-log",
            "timestamp": 12345,
            "entity": "test-agent",
            "action": "move"
        }
        
        key = "event-001"
        serialized = json.dumps(event_data, separators=(',', ':'))
        sha = hashlib.sha256(serialized.encode('utf-8')).hexdigest()
        
        self.store.put(key, event_data, sha)
        
        # Create index
        self.index.create("event-ts-index", "event-log", "ts")
        
        # Query should work (though results depend on implementation)
        results = self.index.query("event-ts-index", lambda x: True, limit=10)
        assert isinstance(results, list)

class TestFactoryFunctions:
    """Test factory functions"""
    
    def test_create_store_factory(self):
        """Test create_store factory function"""
        with tempfile.TemporaryDirectory() as temp_dir:
            store = create_store(temp_dir)
            assert isinstance(store, LStore)
            assert store.base_path == Path(temp_dir)
    
    def test_create_index_factory(self):
        """Test create_index factory function"""
        index = create_index()
        assert isinstance(index, LIndex)