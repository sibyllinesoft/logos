"""
V9 CRM Indexing System for Long-Term Store
SEED=1337 for all randomness
"""

import os
import json
import time
from typing import List, Callable, Dict, Any, Set
from pathlib import Path
from collections import defaultdict

class LIndex:
    """Index for querying archived nodes in long-term store"""
    
    def __init__(self, base_path: str = "artifacts/memory/indexes"):
        """Initialize indexing system"""
        self.base_path = Path(base_path)
        self.base_path.mkdir(parents=True, exist_ok=True)
        
        # Keep index metadata in memory
        self._indices: Dict[str, Dict[str, Any]] = {}
        self._load_index_metadata()
    
    def create(self, name: str, type_: str, key: str) -> None:
        """Create index over archived nodes"""
        if not name:
            raise ValueError("Index name cannot be empty")
        
        # Validate type and key
        valid_types = {'event-log', 'belief', 'trace'}
        valid_keys = {'ts', 'entity', 'var'}
        
        if type_ not in valid_types:
            raise ValueError(f"Invalid type '{type_}', must be one of {valid_types}")
        
        if key not in valid_keys:
            raise ValueError(f"Invalid key '{key}', must be one of {valid_keys}")
        
        # Build index structure
        index_data = self._build_index(type_, key)
        
        # Save index to disk
        index_path = self.base_path / f"{name}.idx"
        with open(index_path, 'w') as f:
            json.dump(index_data, f)
        
        # Update metadata
        self._indices[name] = {
            "type": type_,
            "key": key,
            "size": len(index_data),
            "last_build": int(time.time())
        }
        self._save_index_metadata()
    
    def query(self, name: str, predicate: Callable[[Any], bool], limit: int) -> List[str]:
        """Query index returning matching keys"""
        if name not in self._indices:
            raise KeyError(f"Index '{name}' does not exist")
        
        if limit <= 0:
            raise ValueError("Query limit must be positive")
        
        # Load index data
        index_path = self.base_path / f"{name}.idx"
        if not index_path.exists():
            return []
        
        with open(index_path, 'r') as f:
            index_data = json.load(f)
        
        # Apply predicate filter
        results = []
        for entry_key, entry_value in index_data.items():
            if len(results) >= limit:
                break
            
            try:
                if predicate(entry_value):
                    results.append(entry_key)
            except Exception:
                # Skip entries that cause predicate evaluation errors
                continue
        
        return results
    
    def stats(self, name: str) -> dict:
        """Get statistics for named index"""
        if name not in self._indices:
            raise KeyError(f"Index '{name}' does not exist")
        
        return self._indices[name].copy()
    
    def _build_index(self, type_: str, key: str) -> Dict[str, Any]:
        """Build index over store entries matching type/key"""
        # This is a simplified implementation
        # In practice, would scan store and extract relevant entries
        
        # For demonstration, create mock index structure
        index_data = {}
        
        # Scan artifacts/memory for matching entries
        store_path = Path("artifacts/memory")
        if store_path.exists():
            for sexp_file in store_path.glob("*.sexp"):
                try:
                    with open(sexp_file, 'r') as f:
                        content = json.load(f)
                    
                    # Extract indexing value based on type and key
                    index_value = self._extract_index_value(content, type_, key)
                    if index_value is not None:
                        entry_key = sexp_file.stem
                        index_data[entry_key] = index_value
                
                except (json.JSONDecodeError, IOError):
                    # Skip corrupted files
                    continue
        
        return index_data
    
    def _extract_index_value(self, content: Any, type_: str, key: str) -> Any:
        """Extract indexable value from content based on type/key"""
        # Simplified extraction logic
        if isinstance(content, dict):
            if type_ == "event-log" and key == "ts":
                return content.get("timestamp") or content.get("ts")
            elif type_ == "event-log" and key == "entity":
                return content.get("entity") or content.get("actor")
            elif type_ == "belief" and key == "var":
                return content.get("variable") or content.get("var")
            elif key == "ts":
                # Generic timestamp extraction
                return content.get("ts") or content.get("timestamp") or content.get("time")
        
        # For simple values, use heuristics
        if isinstance(content, (int, float)) and key == "ts":
            return content
        elif isinstance(content, str) and key == "entity":
            return content
        
        return None
    
    def _load_index_metadata(self) -> None:
        """Load index metadata from disk"""
        metadata_path = self.base_path / "metadata.json"
        if metadata_path.exists():
            try:
                with open(metadata_path, 'r') as f:
                    self._indices = json.load(f)
            except (json.JSONDecodeError, IOError):
                self._indices = {}
    
    def _save_index_metadata(self) -> None:
        """Save index metadata to disk"""
        metadata_path = self.base_path / "metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(self._indices, f, indent=2)

# Predicate factory functions for common queries
def ts_range_predicate(min_ts: float, max_ts: float) -> Callable[[Any], bool]:
    """Create predicate for timestamp range queries"""
    def predicate(value):
        if isinstance(value, (int, float)):
            return min_ts <= value <= max_ts
        return False
    return predicate

def entity_match_predicate(entity: str) -> Callable[[Any], bool]:
    """Create predicate for exact entity matches"""
    def predicate(value):
        return str(value) == entity
    return predicate

def var_prefix_predicate(prefix: str) -> Callable[[Any], bool]:
    """Create predicate for variable name prefix matches"""
    def predicate(value):
        return str(value).startswith(prefix)
    return predicate

def create_index() -> LIndex:
    """Factory function to create index instance"""
    return LIndex()