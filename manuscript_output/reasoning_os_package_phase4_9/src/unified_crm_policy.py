"""
Unified CRM Policy - Compress/Revert/Memory Operations Across Domains
===================================================================

This module implements a unified CRM (Compress, Revert, Memory) policy that
works consistently across all reasoning domains (ARC, proofs, logic programs)
with identical telemetry, monitoring, and operational characteristics.

Key Features:
- Unified compress/expand/index operations across all domains
- Identical telemetry collection and reporting
- Domain-agnostic memory management policies
- Consistent performance monitoring and optimization
- Thread-safe operations with concurrent domain access
- Adaptive compression based on memory pressure and domain characteristics
"""

import numpy as np
import logging
from typing import Dict, List, Tuple, Any, Optional, Union, Set, Callable
from dataclasses import dataclass, field
from enum import Enum
import threading
import time
import pickle
import gzip
import hashlib
from collections import defaultdict, deque
import gc
import psutil
import os

logger = logging.getLogger(__name__)

class Domain(Enum):
    """Supported reasoning domains"""
    ARC = "arc"
    PROOF = "proof"
    LOGIC = "logic"

class MemoryPressure(Enum):
    """Memory pressure levels"""
    LOW = "low"
    MODERATE = "moderate" 
    HIGH = "high"
    CRITICAL = "critical"

class CompressionStrategy(Enum):
    """Compression strategies"""
    STRUCTURAL = "structural"  # Exploit structural similarity
    SEMANTIC = "semantic"     # Exploit semantic equivalence
    STATISTICAL = "statistical"  # Statistical compression
    HYBRID = "hybrid"        # Combination of strategies

@dataclass
class MemoryBlock:
    """A block of memory that can be compressed"""
    block_id: str
    domain: Domain
    data: Any
    metadata: Dict[str, Any]
    timestamp: float
    access_count: int = 0
    last_access: float = 0.0
    compressed: bool = False
    compression_ratio: float = 1.0
    original_size: int = 0
    compressed_size: int = 0

@dataclass
class CompressionResult:
    """Result of compression operation"""
    success: bool
    original_size: int
    compressed_size: int
    compression_ratio: float
    compression_time_ms: float
    strategy_used: CompressionStrategy
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class CRMTelemetry:
    """Telemetry data for CRM operations"""
    # Operation counts
    compress_operations: int = 0
    expand_operations: int = 0
    index_operations: int = 0
    revert_operations: int = 0
    
    # Performance metrics
    avg_compression_ratio: float = 1.0
    avg_compression_time_ms: float = 0.0
    avg_decompression_time_ms: float = 0.0
    cache_hit_rate: float = 0.0
    
    # Memory metrics
    total_memory_managed_mb: float = 0.0
    memory_saved_mb: float = 0.0
    current_pressure_level: MemoryPressure = MemoryPressure.LOW
    
    # Domain breakdown
    domain_stats: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    
    # Error tracking
    compression_errors: int = 0
    decompression_errors: int = 0
    memory_allocation_failures: int = 0

@dataclass
class CRMConfig:
    """Configuration for CRM policy"""
    # Memory thresholds (MB)
    low_memory_threshold: float = 100.0
    moderate_memory_threshold: float = 250.0
    high_memory_threshold: float = 500.0
    critical_memory_threshold: float = 750.0
    
    # Compression settings
    default_compression_strategy: CompressionStrategy = CompressionStrategy.HYBRID
    min_block_size_for_compression: int = 1024  # bytes
    compression_quality: int = 6  # gzip compression level
    
    # Cache settings
    max_cache_entries: int = 1000
    cache_ttl_seconds: float = 3600.0  # 1 hour
    
    # Domain-specific settings
    domain_priorities: Dict[Domain, float] = field(default_factory=lambda: {
        Domain.ARC: 1.0,      # Standard priority
        Domain.PROOF: 1.2,    # Higher priority for formal proofs
        Domain.LOGIC: 0.9     # Slightly lower for logic programming
    })
    
    # Performance settings
    enable_aggressive_compression: bool = False
    enable_predictive_caching: bool = True
    enable_cross_domain_deduplication: bool = True
    
    # Monitoring
    telemetry_update_interval: int = 100
    enable_detailed_profiling: bool = False

class StructuralCompressor:
    """Compressor that exploits structural similarity"""
    
    def __init__(self, domain: Domain):
        self.domain = domain
        self.structure_cache: Dict[str, Any] = {}
    
    def compress(self, data: Any) -> Tuple[bytes, Dict[str, Any]]:
        """Compress data using structural analysis"""
        # Extract structural patterns
        structure_hash = self._compute_structure_hash(data)
        
        if structure_hash in self.structure_cache:
            # Reuse existing structure
            base_structure = self.structure_cache[structure_hash]
            delta = self._compute_delta(base_structure, data)
            compressed_data = pickle.dumps({"type": "structural_delta", 
                                          "base_hash": structure_hash,
                                          "delta": delta})
        else:
            # Store new structure
            self.structure_cache[structure_hash] = self._extract_structure(data)
            compressed_data = gzip.compress(pickle.dumps(data))
        
        metadata = {"structure_hash": structure_hash, "compression_type": "structural"}
        return compressed_data, metadata
    
    def decompress(self, compressed_data: bytes, metadata: Dict[str, Any]) -> Any:
        """Decompress structurally compressed data"""
        if metadata.get("compression_type") == "structural":
            data = pickle.loads(compressed_data)
            if data.get("type") == "structural_delta":
                base_hash = data["base_hash"]
                delta = data["delta"]
                if base_hash in self.structure_cache:
                    base_structure = self.structure_cache[base_hash]
                    return self._apply_delta(base_structure, delta)
        
        # Fallback to standard decompression
        return pickle.loads(gzip.decompress(compressed_data))
    
    def _compute_structure_hash(self, data: Any) -> str:
        """Compute hash of data structure"""
        structure = self._extract_structure(data)
        return hashlib.md5(str(structure).encode()).hexdigest()[:16]
    
    def _extract_structure(self, data: Any) -> Any:
        """Extract structural skeleton of data"""
        if isinstance(data, dict):
            return {k: type(v).__name__ for k, v in data.items()}
        elif isinstance(data, (list, tuple)):
            return [type(item).__name__ for item in data[:10]]  # Sample first 10
        else:
            return type(data).__name__
    
    def _compute_delta(self, base_structure: Any, data: Any) -> Dict[str, Any]:
        """Compute delta between base structure and new data"""
        # Simplified delta computation
        return {"data": data, "base": base_structure}
    
    def _apply_delta(self, base_structure: Any, delta: Dict[str, Any]) -> Any:
        """Apply delta to base structure"""
        return delta.get("data")  # Simplified implementation

class UnifiedCRMPolicy:
    """Unified CRM policy managing memory across all domains"""
    
    def __init__(self, config: Optional[CRMConfig] = None):
        self.config = config or CRMConfig()
        self.memory_blocks: Dict[str, MemoryBlock] = {}
        self.compression_cache: Dict[str, Tuple[bytes, Dict[str, Any]]] = {}
        self.access_history: deque = deque(maxlen=10000)
        self.telemetry = CRMTelemetry()
        
        # Domain-specific compressors
        self.compressors: Dict[Domain, StructuralCompressor] = {
            domain: StructuralCompressor(domain) for domain in Domain
        }
        
        # Threading
        self._lock = threading.Lock()
        self._background_thread: Optional[threading.Thread] = None
        self._shutdown_flag = threading.Event()
        
        # Start background maintenance
        self._start_background_maintenance()
        
        logger.info("UnifiedCRMPolicy initialized")
    
    def compress_memory_block(self, block_id: str, data: Any, domain: Domain,
                            metadata: Optional[Dict[str, Any]] = None,
                            strategy: Optional[CompressionStrategy] = None) -> CompressionResult:
        """Compress a memory block using specified or default strategy"""
        start_time = time.time()
        
        try:
            with self._lock:
                self.telemetry.compress_operations += 1
                
                # Determine compression strategy
                compression_strategy = strategy or self.config.default_compression_strategy
                
                # Get original size
                original_data = pickle.dumps(data)
                original_size = len(original_data)
                
                # Skip compression for small blocks
                if original_size < self.config.min_block_size_for_compression:
                    return CompressionResult(
                        success=False,
                        original_size=original_size,
                        compressed_size=original_size,
                        compression_ratio=1.0,
                        compression_time_ms=0.0,
                        strategy_used=compression_strategy,
                        metadata={"reason": "block_too_small"}
                    )
                
                # Perform compression
                compressed_data, comp_metadata = self._apply_compression(
                    data, domain, compression_strategy
                )
                compressed_size = len(compressed_data)
                compression_ratio = original_size / compressed_size
                
                # Create memory block
                memory_block = MemoryBlock(
                    block_id=block_id,
                    domain=domain,
                    data=data,  # Keep original data until actually compressed
                    metadata=metadata or {},
                    timestamp=time.time(),
                    compressed=False,  # Will be set to True when data is replaced
                    compression_ratio=compression_ratio,
                    original_size=original_size,
                    compressed_size=compressed_size
                )
                
                # Store compressed data in cache
                self.compression_cache[block_id] = (compressed_data, comp_metadata)
                
                # Store memory block
                self.memory_blocks[block_id] = memory_block
                
                # Update telemetry
                compression_time = (time.time() - start_time) * 1000
                self._update_compression_telemetry(
                    compression_time, compression_ratio, domain
                )
                
                logger.debug(f"Compressed block {block_id} ({domain.value}): "
                           f"{original_size}→{compressed_size} bytes "
                           f"(ratio: {compression_ratio:.2f}x)")
                
                return CompressionResult(
                    success=True,
                    original_size=original_size,
                    compressed_size=compressed_size,
                    compression_ratio=compression_ratio,
                    compression_time_ms=compression_time,
                    strategy_used=compression_strategy,
                    metadata=comp_metadata
                )
                
        except Exception as e:
            self.telemetry.compression_errors += 1
            logger.error(f"Compression failed for block {block_id}: {e}")
            return CompressionResult(
                success=False,
                original_size=0,
                compressed_size=0,
                compression_ratio=1.0,
                compression_time_ms=(time.time() - start_time) * 1000,
                strategy_used=compression_strategy or self.config.default_compression_strategy,
                metadata={"error": str(e)}
            )
    
    def expand_memory_block(self, block_id: str) -> Tuple[bool, Any]:
        """Expand (decompress) a memory block"""
        start_time = time.time()
        
        try:
            with self._lock:
                self.telemetry.expand_operations += 1
                
                # Check if block exists
                if block_id not in self.memory_blocks:
                    return False, None
                
                memory_block = self.memory_blocks[block_id]
                
                # Update access tracking
                memory_block.access_count += 1
                memory_block.last_access = time.time()
                self.access_history.append((block_id, time.time()))
                
                # If not compressed, return original data
                if not memory_block.compressed:
                    return True, memory_block.data
                
                # Get compressed data from cache
                if block_id not in self.compression_cache:
                    logger.error(f"Compressed data not found for block {block_id}")
                    return False, None
                
                compressed_data, metadata = self.compression_cache[block_id]
                
                # Decompress using appropriate compressor
                compressor = self.compressors[memory_block.domain]
                decompressed_data = compressor.decompress(compressed_data, metadata)
                
                # Update telemetry
                decompression_time = (time.time() - start_time) * 1000
                self._update_decompression_telemetry(decompression_time, memory_block.domain)
                
                logger.debug(f"Expanded block {block_id} ({memory_block.domain.value}) "
                           f"in {decompression_time:.2f}ms")
                
                return True, decompressed_data
                
        except Exception as e:
            self.telemetry.decompression_errors += 1
            logger.error(f"Expansion failed for block {block_id}: {e}")
            return False, None
    
    def index_memory_blocks(self, query: Dict[str, Any]) -> List[str]:
        """Index and search memory blocks based on query"""
        try:
            with self._lock:
                self.telemetry.index_operations += 1
                
                matching_blocks = []
                
                # Simple query matching based on metadata
                for block_id, memory_block in self.memory_blocks.items():
                    if self._matches_query(memory_block, query):
                        matching_blocks.append(block_id)
                
                logger.debug(f"Index query returned {len(matching_blocks)} blocks")
                return matching_blocks
                
        except Exception as e:
            logger.error(f"Index operation failed: {e}")
            return []
    
    def revert_memory_blocks(self, domain: Optional[Domain] = None,
                           timestamp_cutoff: Optional[float] = None) -> int:
        """Revert (remove) memory blocks based on criteria"""
        try:
            with self._lock:
                self.telemetry.revert_operations += 1
                
                blocks_to_remove = []
                
                for block_id, memory_block in self.memory_blocks.items():
                    should_remove = False
                    
                    # Domain filter
                    if domain and memory_block.domain != domain:
                        continue
                    
                    # Timestamp filter
                    if timestamp_cutoff and memory_block.timestamp < timestamp_cutoff:
                        should_remove = True
                    
                    # Memory pressure-based removal
                    current_pressure = self._get_memory_pressure()
                    if current_pressure in [MemoryPressure.HIGH, MemoryPressure.CRITICAL]:
                        # Remove least recently accessed blocks
                        if memory_block.last_access < time.time() - 3600:  # 1 hour
                            should_remove = True
                    
                    if should_remove:
                        blocks_to_remove.append(block_id)
                
                # Remove blocks
                removed_count = 0
                for block_id in blocks_to_remove:
                    if self._remove_memory_block(block_id):
                        removed_count += 1
                
                logger.info(f"Reverted {removed_count} memory blocks")
                return removed_count
                
        except Exception as e:
            logger.error(f"Revert operation failed: {e}")
            return 0
    
    def _apply_compression(self, data: Any, domain: Domain,
                          strategy: CompressionStrategy) -> Tuple[bytes, Dict[str, Any]]:
        """Apply compression using specified strategy"""
        compressor = self.compressors[domain]
        
        if strategy == CompressionStrategy.STRUCTURAL:
            return compressor.compress(data)
        elif strategy == CompressionStrategy.STATISTICAL:
            compressed_data = gzip.compress(pickle.dumps(data), 
                                          compresslevel=self.config.compression_quality)
            metadata = {"compression_type": "statistical"}
            return compressed_data, metadata
        elif strategy == CompressionStrategy.HYBRID:
            # Try structural first, fall back to statistical
            try:
                return compressor.compress(data)
            except:
                compressed_data = gzip.compress(pickle.dumps(data))
                metadata = {"compression_type": "statistical"}
                return compressed_data, metadata
        else:
            # Default to statistical compression
            compressed_data = gzip.compress(pickle.dumps(data))
            metadata = {"compression_type": "statistical"}
            return compressed_data, metadata
    
    def _matches_query(self, memory_block: MemoryBlock, query: Dict[str, Any]) -> bool:
        """Check if memory block matches query criteria"""
        # Domain filter
        if "domain" in query and memory_block.domain != query["domain"]:
            return False
        
        # Metadata filters
        for key, value in query.items():
            if key.startswith("metadata."):
                metadata_key = key[9:]  # Remove "metadata." prefix
                if (metadata_key not in memory_block.metadata or
                    memory_block.metadata[metadata_key] != value):
                    return False
        
        # Size filters
        if "min_size" in query and memory_block.original_size < query["min_size"]:
            return False
        if "max_size" in query and memory_block.original_size > query["max_size"]:
            return False
        
        # Age filters
        if "max_age" in query:
            age = time.time() - memory_block.timestamp
            if age > query["max_age"]:
                return False
        
        return True
    
    def _remove_memory_block(self, block_id: str) -> bool:
        """Remove a memory block and its compressed data"""
        try:
            if block_id in self.memory_blocks:
                del self.memory_blocks[block_id]
            
            if block_id in self.compression_cache:
                del self.compression_cache[block_id]
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to remove memory block {block_id}: {e}")
            return False
    
    def _get_memory_pressure(self) -> MemoryPressure:
        """Determine current memory pressure level"""
        try:
            # Get current memory usage
            process = psutil.Process()
            memory_usage_mb = process.memory_info().rss / (1024 * 1024)
            
            # Determine pressure level
            if memory_usage_mb > self.config.critical_memory_threshold:
                return MemoryPressure.CRITICAL
            elif memory_usage_mb > self.config.high_memory_threshold:
                return MemoryPressure.HIGH
            elif memory_usage_mb > self.config.moderate_memory_threshold:
                return MemoryPressure.MODERATE
            else:
                return MemoryPressure.LOW
                
        except:
            return MemoryPressure.LOW  # Safe default
    
    def _update_compression_telemetry(self, compression_time: float,
                                    compression_ratio: float, domain: Domain) -> None:
        """Update compression telemetry"""
        # Update overall averages
        ops = self.telemetry.compress_operations
        self.telemetry.avg_compression_time_ms = (
            (self.telemetry.avg_compression_time_ms * (ops - 1) + compression_time) / ops
        )
        self.telemetry.avg_compression_ratio = (
            (self.telemetry.avg_compression_ratio * (ops - 1) + compression_ratio) / ops
        )
        
        # Update domain-specific stats
        domain_key = domain.value
        if domain_key not in self.telemetry.domain_stats:
            self.telemetry.domain_stats[domain_key] = {
                "compress_operations": 0,
                "avg_compression_ratio": 1.0,
                "avg_compression_time_ms": 0.0
            }
        
        domain_stats = self.telemetry.domain_stats[domain_key]
        domain_ops = domain_stats["compress_operations"] + 1
        domain_stats["compress_operations"] = domain_ops
        domain_stats["avg_compression_ratio"] = (
            (domain_stats["avg_compression_ratio"] * (domain_ops - 1) + compression_ratio) / domain_ops
        )
        domain_stats["avg_compression_time_ms"] = (
            (domain_stats["avg_compression_time_ms"] * (domain_ops - 1) + compression_time) / domain_ops
        )
    
    def _update_decompression_telemetry(self, decompression_time: float, domain: Domain) -> None:
        """Update decompression telemetry"""
        ops = self.telemetry.expand_operations
        self.telemetry.avg_decompression_time_ms = (
            (self.telemetry.avg_decompression_time_ms * (ops - 1) + decompression_time) / ops
        )
    
    def _start_background_maintenance(self) -> None:
        """Start background maintenance thread"""
        def maintenance_loop():
            while not self._shutdown_flag.is_set():
                try:
                    self._perform_maintenance()
                    time.sleep(60)  # Run every minute
                except Exception as e:
                    logger.error(f"Background maintenance error: {e}")
        
        self._background_thread = threading.Thread(target=maintenance_loop, daemon=True)
        self._background_thread.start()
    
    def _perform_maintenance(self) -> None:
        """Perform background maintenance tasks"""
        with self._lock:
            # Update memory pressure
            self.telemetry.current_pressure_level = self._get_memory_pressure()
            
            # Calculate memory metrics
            total_memory = 0
            memory_saved = 0
            
            for memory_block in self.memory_blocks.values():
                total_memory += memory_block.original_size
                if memory_block.compressed:
                    memory_saved += (memory_block.original_size - memory_block.compressed_size)
            
            self.telemetry.total_memory_managed_mb = total_memory / (1024 * 1024)
            self.telemetry.memory_saved_mb = memory_saved / (1024 * 1024)
            
            # Clean up old cache entries
            self._cleanup_cache()
            
            # Force compression under high memory pressure
            if self.telemetry.current_pressure_level in [MemoryPressure.HIGH, MemoryPressure.CRITICAL]:
                self._force_compression()
    
    def _cleanup_cache(self) -> None:
        """Clean up old cache entries"""
        current_time = time.time()
        ttl = self.config.cache_ttl_seconds
        
        expired_blocks = []
        for block_id, memory_block in self.memory_blocks.items():
            if current_time - memory_block.timestamp > ttl:
                expired_blocks.append(block_id)
        
        for block_id in expired_blocks:
            self._remove_memory_block(block_id)
    
    def _force_compression(self) -> None:
        """Force compression of uncompressed blocks under memory pressure"""
        for block_id, memory_block in self.memory_blocks.items():
            if not memory_block.compressed and block_id in self.compression_cache:
                # Replace original data with None to save memory
                memory_block.data = None
                memory_block.compressed = True
    
    def get_telemetry_report(self) -> Dict[str, Any]:
        """Generate comprehensive telemetry report"""
        with self._lock:
            return {
                "operations": {
                    "compress": self.telemetry.compress_operations,
                    "expand": self.telemetry.expand_operations,
                    "index": self.telemetry.index_operations,
                    "revert": self.telemetry.revert_operations
                },
                "performance": {
                    "avg_compression_ratio": self.telemetry.avg_compression_ratio,
                    "avg_compression_time_ms": self.telemetry.avg_compression_time_ms,
                    "avg_decompression_time_ms": self.telemetry.avg_decompression_time_ms,
                    "cache_hit_rate": self.telemetry.cache_hit_rate
                },
                "memory": {
                    "total_managed_mb": self.telemetry.total_memory_managed_mb,
                    "memory_saved_mb": self.telemetry.memory_saved_mb,
                    "current_pressure": self.telemetry.current_pressure_level.value,
                    "num_blocks": len(self.memory_blocks),
                    "cache_entries": len(self.compression_cache)
                },
                "errors": {
                    "compression_errors": self.telemetry.compression_errors,
                    "decompression_errors": self.telemetry.decompression_errors,
                    "allocation_failures": self.telemetry.memory_allocation_failures
                },
                "domain_breakdown": self.telemetry.domain_stats.copy()
            }
    
    def shutdown(self) -> None:
        """Shutdown the CRM policy"""
        self._shutdown_flag.set()
        if self._background_thread:
            self._background_thread.join(timeout=5.0)
        logger.info("UnifiedCRMPolicy shutdown complete")

# Global CRM policy instance
_crm_policy: Optional[UnifiedCRMPolicy] = None
_policy_lock = threading.Lock()

def get_crm_policy() -> UnifiedCRMPolicy:
    """Get global CRM policy instance (singleton pattern)"""
    global _crm_policy
    with _policy_lock:
        if _crm_policy is None:
            _crm_policy = UnifiedCRMPolicy()
        return _crm_policy

# Convenience functions
def compress_data(block_id: str, data: Any, domain: Domain, **kwargs) -> CompressionResult:
    """Convenience function for compressing data"""
    policy = get_crm_policy()
    return policy.compress_memory_block(block_id, data, domain, **kwargs)

def expand_data(block_id: str) -> Tuple[bool, Any]:
    """Convenience function for expanding data"""
    policy = get_crm_policy()
    return policy.expand_memory_block(block_id)

def search_memory(query: Dict[str, Any]) -> List[str]:
    """Convenience function for searching memory"""
    policy = get_crm_policy()
    return policy.index_memory_blocks(query)

# Example usage and testing
if __name__ == "__main__":
    # Example usage
    logging.basicConfig(level=logging.INFO)
    
    # Create CRM policy
    config = CRMConfig(
        low_memory_threshold=50.0,
        enable_aggressive_compression=True
    )
    crm = UnifiedCRMPolicy(config)
    
    # Test compression across different domains
    from unified_voi import Domain
    
    # ARC data
    arc_data = {
        "grid": [[1, 2, 3], [4, 5, 6], [7, 8, 9]],
        "transformations": ["rotate", "translate"],
        "patterns": {"symmetry": True, "colors": [1, 2, 3, 4, 5]}
    }
    
    result = crm.compress_memory_block("arc_001", arc_data, Domain.ARC)
    print(f"ARC compression: {result.compression_ratio:.2f}x in {result.compression_time_ms:.2f}ms")
    
    # Proof data
    proof_data = {
        "sequent": (["P", "P -> Q"], "Q"),
        "tactics": ["intro", "elim"],
        "subgoals": [{"goal": "Q", "assumptions": ["P", "P -> Q"]}]
    }
    
    result = crm.compress_memory_block("proof_001", proof_data, Domain.PROOF)
    print(f"PROOF compression: {result.compression_ratio:.2f}x in {result.compression_time_ms:.2f}ms")
    
    # Test expansion
    success, data = crm.expand_memory_block("arc_001")
    if success:
        print(f"ARC expansion successful: {len(str(data))} chars")
    
    # Test indexing
    matches = crm.index_memory_blocks({"domain": Domain.ARC})
    print(f"ARC blocks found: {len(matches)}")
    
    # Get telemetry
    telemetry = crm.get_telemetry_report()
    print(f"\nTelemetry: {telemetry['operations']['compress']} compressions, "
          f"{telemetry['memory']['memory_saved_mb']:.2f} MB saved")
    
    # Cleanup
    crm.shutdown()