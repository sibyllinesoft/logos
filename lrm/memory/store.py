"""
V9 CRM Long-Term Store (KV of s-expressions)
SEED=1337 for all randomness
"""

import os
import json
import hashlib
from typing import Any, Dict
from pathlib import Path

class LStore:
    """Long-term store for collapsed memory as s-expressions"""
    
    def __init__(self, base_path: str = "artifacts/memory"):
        """Initialize store with base directory"""
        self.base_path = Path(base_path)
        self.base_path.mkdir(parents=True, exist_ok=True)
        
        # Keep stats in memory for performance
        self._stats = {
            "bytes": 0,
            "count": 0, 
            "last_gc": None
        }
        self._load_stats()
    
    def put(self, key: str, s_exp: Any, sha: str) -> None:
        """Store s-expression with SHA witness"""
        if not key:
            raise ValueError("Store key cannot be empty")
        
        # Serialize s-expression (forbid NL text)
        serialized = self._serialize_sexp(s_exp)
        
        # Verify SHA matches serialized content
        computed_sha = self._compute_sha(serialized)
        if sha != computed_sha:
            raise ValueError(f"SHA mismatch: expected {sha}, got {computed_sha}")
        
        # Write both content and SHA files
        sexp_path = self.base_path / f"{key}.sexp"
        sha_path = self.base_path / f"{key}.sha"
        
        with open(sexp_path, 'w') as f:
            f.write(serialized)
        
        with open(sha_path, 'w') as f:
            f.write(sha)
        
        # Update stats
        self._stats["bytes"] += len(serialized)
        self._stats["count"] += 1
        self._save_stats()
    
    def get(self, key: str) -> Any:
        """Retrieve s-expression by key"""
        if not self.exists(key):
            raise KeyError(f"Store key '{key}' not found")
        
        sexp_path = self.base_path / f"{key}.sexp"
        with open(sexp_path, 'r') as f:
            serialized = f.read()
        
        return self._deserialize_sexp(serialized)
    
    def exists(self, key: str) -> bool:
        """Check if key exists in store"""
        sexp_path = self.base_path / f"{key}.sexp"
        sha_path = self.base_path / f"{key}.sha"
        return sexp_path.exists() and sha_path.exists()
    
    def sha(self, key: str) -> str:
        """Get SHA witness for key"""
        if not self.exists(key):
            raise KeyError(f"Store key '{key}' not found")
        
        sha_path = self.base_path / f"{key}.sha"
        with open(sha_path, 'r') as f:
            return f.read().strip()
    
    def stats(self) -> dict:
        """Get store statistics"""
        return self._stats.copy()
    
    def _serialize_sexp(self, s_exp: Any) -> str:
        """Serialize s-expression to string format"""
        # Use JSON as s-expression serializer (forbid newlines)
        serialized = json.dumps(s_exp, separators=(',', ':'), ensure_ascii=True)
        
        # Verify no newlines in serialized form
        if '\n' in serialized or '\r' in serialized:
            raise ValueError("Serialized s-expression cannot contain newlines")
        
        return serialized
    
    def _deserialize_sexp(self, serialized: str) -> Any:
        """Deserialize s-expression from string format"""
        return json.loads(serialized)
    
    def _compute_sha(self, content: str) -> str:
        """Compute SHA256 over content bytes"""
        return hashlib.sha256(content.encode('utf-8')).hexdigest()
    
    def _load_stats(self) -> None:
        """Load stats from disk if available"""
        stats_path = self.base_path / "stats.json"
        if stats_path.exists():
            try:
                with open(stats_path, 'r') as f:
                    stored_stats = json.load(f)
                self._stats.update(stored_stats)
            except (json.JSONDecodeError, IOError):
                # Reset stats if corrupted
                self._stats = {"bytes": 0, "count": 0, "last_gc": None}
    
    def _save_stats(self) -> None:
        """Save current stats to disk"""
        stats_path = self.base_path / "stats.json"
        with open(stats_path, 'w') as f:
            json.dump(self._stats, f)
    
    def _gc_update_stats(self) -> None:
        """Update stats after garbage collection"""
        import time
        self._stats["last_gc"] = int(time.time())
        self._save_stats()

def create_store(base_path: str = "artifacts/memory") -> LStore:
    """Factory function to create store instance"""
    return LStore(base_path)