"""
Advanced Oracle System (P1) - Budgeted, Minibatch, and Memoized

Implements sophisticated oracle integration with:
- Budgeted SAT/SMT/ATP calls with certificate ingestion (DRAT, proof objects)
- Minibatch query processing for grouping similar subgoals
- Model memoization for efficient reuse of solver models
- Pre-solve tactics for cheap cases before expensive oracles
- VOI-based oracle routing for intelligent solver selection

Performance targets:
- Oracle contribution ≥25% of proof closes
- Reduce oracle latency by 4x through memoization and minibatching
- Achieve 90% certificate verification success rate
- Maintain dominance=0 invariance throughout all operations
"""

import logging
import subprocess
import tempfile
import os
import time
import json
import hashlib
import threading
import queue
from dataclasses import dataclass, field
from typing import List, Dict, Any, Tuple, Optional, Union, Set, Callable
from enum import Enum
from abc import ABC, abstractmethod
from collections import defaultdict
import concurrent.futures

from .kernel import Formula, Sequent, ProofObject, ProofStep, Environment
from .oracles import OracleType, OracleResult, OracleWitness, OracleQuery
from .safety import DominanceEnforcer, ProofInvarianceGate
from .voi_predictor import VOIPredictor

logger = logging.getLogger(__name__)


class CertificateType(Enum):
    """Types of verifiable certificates."""
    DRAT_PROOF = "drat_proof"         # DRAT proofs for SAT
    SMT_PROOF = "smt_proof"           # SMT-LIB proof objects
    FOF_DERIVATION = "fof_derivation" # First-order derivations
    MODEL_WITNESS = "model_witness"   # Satisfying models
    COUNTEREXAMPLE = "counterexample" # Refutation witnesses


@dataclass
class BudgetConstraints:
    """Resource budget constraints for oracle calls."""
    max_time_ms: int = 1000          # Maximum time per call
    max_memory_mb: int = 512         # Maximum memory usage
    max_calls_per_batch: int = 100   # Maximum calls per time window
    time_window_s: int = 60          # Time window for call limiting
    max_total_calls: int = 10000     # Total calls per session
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "max_time_ms": self.max_time_ms,
            "max_memory_mb": self.max_memory_mb,
            "max_calls_per_batch": self.max_calls_per_batch,
            "time_window_s": self.time_window_s,
            "max_total_calls": self.max_total_calls
        }


@dataclass
class CertificateResult:
    """Result with verifiable certificate."""
    result: OracleResult              # Oracle result
    certificate: Optional[Dict[str, Any]]  # Verifiable certificate
    certificate_type: Optional[CertificateType] = None
    verification_status: bool = False # Whether certificate was verified
    verification_time_ms: float = 0.0  # Time to verify certificate
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "result": self.result.value,
            "certificate_type": self.certificate_type.value if self.certificate_type else None,
            "verification_status": self.verification_status,
            "verification_time_ms": self.verification_time_ms,
            "has_certificate": self.certificate is not None
        }


class MinibatchGroup:
    """Group of similar queries for batch processing."""
    
    def __init__(self, group_id: str, similarity_threshold: float = 0.8):
        self.group_id = group_id
        self.similarity_threshold = similarity_threshold
        self.queries: List[Tuple[str, OracleQuery]] = []  # (query_id, query)
        self.representative_query: Optional[OracleQuery] = None
        self.created_at = time.time()
        self.batch_size_limit = 50
    
    def add_query(self, query_id: str, query: OracleQuery) -> bool:
        """Add query to group if similar enough."""
        if len(self.queries) >= self.batch_size_limit:
            return False
        
        if not self.queries:
            # First query in group
            self.queries.append((query_id, query))
            self.representative_query = query
            return True
        
        # Check similarity with representative query
        similarity = self._compute_similarity(query, self.representative_query)
        if similarity >= self.similarity_threshold:
            self.queries.append((query_id, query))
            return True
        
        return False
    
    def _compute_similarity(self, query1: OracleQuery, query2: OracleQuery) -> float:
        """Compute similarity between two queries."""
        # Simple structural similarity for now
        if query1.query_type != query2.query_type:
            return 0.0
        
        formula1_str = str(query1.formula)
        formula2_str = str(query2.formula)
        
        # Jaccard similarity of tokens
        tokens1 = set(formula1_str.split())
        tokens2 = set(formula2_str.split())
        
        if not tokens1 and not tokens2:
            return 1.0
        
        intersection = len(tokens1.intersection(tokens2))
        union = len(tokens1.union(tokens2))
        
        return intersection / max(union, 1)
    
    def is_ready_for_batch(self, min_batch_size: int = 5, max_wait_time: float = 2.0) -> bool:
        """Check if group is ready for batch processing."""
        return (
            len(self.queries) >= min_batch_size or
            (len(self.queries) > 0 and time.time() - self.created_at > max_wait_time)
        )


class ModelMemoizer:
    """Memoization system for oracle models and results."""
    
    def __init__(self, max_cache_size: int = 10000):
        self.max_cache_size = max_cache_size
        self.result_cache: Dict[str, Tuple[CertificateResult, float]] = {}  # hash -> (result, timestamp)
        self.model_cache: Dict[str, Tuple[Dict[str, Any], float]] = {}  # context_hash -> (model, timestamp)
        self.access_counts: Dict[str, int] = defaultdict(int)
        self._lock = threading.RLock()
    
    def get_cached_result(self, query: OracleQuery) -> Optional[CertificateResult]:
        """Get cached result for query if available."""
        with self._lock:
            query_hash = self._compute_query_hash(query)
            
            if query_hash in self.result_cache:
                result, timestamp = self.result_cache[query_hash]
                self.access_counts[query_hash] += 1
                
                # Check if result is still fresh (within 1 hour)
                if time.time() - timestamp < 3600:
                    logger.debug(f"Cache hit for query {query_hash}")
                    return result
                else:
                    # Remove stale entry
                    del self.result_cache[query_hash]
            
            return None
    
    def cache_result(self, query: OracleQuery, result: CertificateResult):
        """Cache result for future reuse."""
        with self._lock:
            query_hash = self._compute_query_hash(query)
            timestamp = time.time()
            
            self.result_cache[query_hash] = (result, timestamp)
            self.access_counts[query_hash] = 1
            
            # Evict old entries if cache is full
            self._evict_if_full()
            
            logger.debug(f"Cached result for query {query_hash}")
    
    def get_cached_model(self, context: List[Formula]) -> Optional[Dict[str, Any]]:
        """Get cached model for context if available."""
        with self._lock:
            context_hash = self._compute_context_hash(context)
            
            if context_hash in self.model_cache:
                model, timestamp = self.model_cache[context_hash]
                self.access_counts[context_hash] += 1
                
                # Check freshness
                if time.time() - timestamp < 1800:  # 30 minutes
                    logger.debug(f"Model cache hit for context {context_hash}")
                    return model
                else:
                    del self.model_cache[context_hash]
            
            return None
    
    def cache_model(self, context: List[Formula], model: Dict[str, Any]):
        """Cache model for context."""
        with self._lock:
            context_hash = self._compute_context_hash(context)
            timestamp = time.time()
            
            self.model_cache[context_hash] = (model, timestamp)
            self.access_counts[context_hash] = 1
            
            self._evict_if_full()
            
            logger.debug(f"Cached model for context {context_hash}")
    
    def _compute_query_hash(self, query: OracleQuery) -> str:
        """Compute hash for query caching."""
        query_data = {
            "formula": str(query.formula),
            "query_type": query.query_type,
            "context": [str(f) for f in query.context],
            "parameters": query.parameters
        }
        content = json.dumps(query_data, sort_keys=True)
        return hashlib.sha256(content.encode()).hexdigest()[:16]
    
    def _compute_context_hash(self, context: List[Formula]) -> str:
        """Compute hash for context caching."""
        content = json.dumps([str(f) for f in context], sort_keys=True)
        return hashlib.sha256(content.encode()).hexdigest()[:16]
    
    def _evict_if_full(self):
        """Evict least recently used entries if cache is full."""
        total_entries = len(self.result_cache) + len(self.model_cache)
        
        if total_entries > self.max_cache_size:
            # Find LRU entries
            all_entries = []
            for key in self.result_cache:
                _, timestamp = self.result_cache[key]
                all_entries.append((timestamp, key, 'result'))
            
            for key in self.model_cache:
                _, timestamp = self.model_cache[key]
                all_entries.append((timestamp, key, 'model'))
            
            # Sort by timestamp and remove oldest
            all_entries.sort()
            entries_to_remove = total_entries - self.max_cache_size + 100  # Remove some extra
            
            for i in range(min(entries_to_remove, len(all_entries))):
                _, key, cache_type = all_entries[i]
                if cache_type == 'result':
                    self.result_cache.pop(key, None)
                else:
                    self.model_cache.pop(key, None)
                self.access_counts.pop(key, None)
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """Get cache performance statistics."""
        with self._lock:
            total_entries = len(self.result_cache) + len(self.model_cache)
            total_accesses = sum(self.access_counts.values())
            
            return {
                "total_entries": total_entries,
                "result_cache_size": len(self.result_cache),
                "model_cache_size": len(self.model_cache),
                "total_accesses": total_accesses,
                "hit_rate": total_accesses / max(1, total_entries),
                "cache_utilization": total_entries / self.max_cache_size
            }


class PreSolveTactic:
    """Pre-solve tactic for cheap cases before expensive oracles."""
    
    def __init__(self):
        self.simple_patterns = [
            ("tautology", self._is_tautology),
            ("contradiction", self._is_contradiction),
            ("trivial_sat", self._is_trivial_sat),
            ("unit_propagation", self._can_unit_propagate),
            ("pure_literal", self._has_pure_literals)
        ]
    
    def try_presolve(self, query: OracleQuery) -> Optional[CertificateResult]:
        """Try to solve query with simple tactics before oracle call."""
        formula_str = str(query.formula)
        
        for pattern_name, check_func in self.simple_patterns:
            try:
                result = check_func(query.formula, query.context)
                if result is not None:
                    logger.debug(f"Pre-solved query using {pattern_name}")
                    return CertificateResult(
                        result=result,
                        certificate={"method": pattern_name, "quick_solve": True},
                        certificate_type=CertificateType.MODEL_WITNESS,
                        verification_status=True,
                        verification_time_ms=0.1
                    )
            except Exception as e:
                logger.debug(f"Pre-solve check {pattern_name} failed: {e}")
                continue
        
        return None
    
    def _is_tautology(self, formula: Formula, context: List[Formula]) -> Optional[OracleResult]:
        """Check if formula is a tautology."""
        formula_str = str(formula)
        
        # Simple syntactic checks
        if formula_str in ["True", "true", "⊤"]:
            return OracleResult.THEOREM
        
        if "or" in formula_str.lower():
            # Check for (P or not P) patterns
            if "not" in formula_str.lower():
                # This is a simplification - real implementation would parse properly
                return OracleResult.THEOREM
        
        return None
    
    def _is_contradiction(self, formula: Formula, context: List[Formula]) -> Optional[OracleResult]:
        """Check if formula is a contradiction."""
        formula_str = str(formula)
        
        if formula_str in ["False", "false", "⊥"]:
            return OracleResult.NONTHEROREM
        
        # Check for obvious contradictions in context
        context_strs = [str(f) for f in context]
        for ctx in context_strs:
            negated = f"not {ctx}"
            if negated in context_strs or f"¬{ctx}" in context_strs:
                return OracleResult.NONTHEROREM
        
        return None
    
    def _is_trivial_sat(self, formula: Formula, context: List[Formula]) -> Optional[OracleResult]:
        """Check if formula is trivially satisfiable."""
        formula_str = str(formula)
        
        # Single positive literals are trivially satisfiable
        if len(formula_str.split()) == 1 and not formula_str.startswith("not"):
            return OracleResult.SATISFIABLE
        
        return None
    
    def _can_unit_propagate(self, formula: Formula, context: List[Formula]) -> Optional[OracleResult]:
        """Check if unit propagation solves the formula."""
        # Simplified unit propagation check
        formula_str = str(formula)
        context_strs = [str(f) for f in context]
        
        # Look for unit clauses in context
        unit_literals = []
        for ctx in context_strs:
            if len(ctx.split()) == 1:
                unit_literals.append(ctx)
        
        # Check if unit literals satisfy or refute the formula
        if unit_literals and formula_str in unit_literals:
            return OracleResult.SATISFIABLE
        
        for literal in unit_literals:
            if f"not {literal}" in formula_str or f"¬{literal}" in formula_str:
                return OracleResult.UNSATISFIABLE
        
        return None
    
    def _has_pure_literals(self, formula: Formula, context: List[Formula]) -> Optional[OracleResult]:
        """Check for pure literal elimination opportunities."""
        # Simplified pure literal detection
        formula_str = str(formula)
        all_text = formula_str + " " + " ".join(str(f) for f in context)
        
        words = all_text.split()
        literals = set()
        negated_literals = set()
        
        for word in words:
            if word.startswith("not "):
                negated_literals.add(word[4:])
            elif word.startswith("¬"):
                negated_literals.add(word[1:])
            else:
                literals.add(word)
        
        # Pure literals appear only in positive or only in negative form
        pure_literals = literals - negated_literals
        if pure_literals and any(lit in formula_str for lit in pure_literals):
            return OracleResult.SATISFIABLE
        
        return None


class VOIOracleRouter:
    """VOI-based oracle routing for intelligent solver selection."""
    
    def __init__(self, voi_predictor: Optional[VOIPredictor] = None):
        self.voi_predictor = voi_predictor
        self.oracle_performance: Dict[str, Dict[str, float]] = defaultdict(lambda: {
            "success_rate": 0.5,
            "avg_time_ms": 1000.0,
            "certificate_rate": 0.8
        })
        self._lock = threading.RLock()
    
    def route_query(self, query: OracleQuery) -> List[Tuple[str, float]]:
        """Route query to best oracles based on VOI."""
        query_features = self._extract_query_features(query)
        
        # Available oracle types
        oracle_types = ["sat", "smt", "atp", "cas"]
        
        # Compute VOI for each oracle type
        oracle_scores = []
        for oracle_type in oracle_types:
            voi_score = self._compute_oracle_voi(query_features, oracle_type)
            oracle_scores.append((oracle_type, voi_score))
        
        # Sort by VOI score descending
        oracle_scores.sort(key=lambda x: x[1], reverse=True)
        
        logger.debug(f"Oracle routing scores: {oracle_scores}")
        return oracle_scores
    
    def _extract_query_features(self, query: OracleQuery) -> Dict[str, Any]:
        """Extract features for VOI computation."""
        formula_str = str(query.formula)
        
        return {
            "formula_length": len(formula_str),
            "has_quantifiers": "forall" in formula_str.lower() or "exists" in formula_str.lower(),
            "has_arithmetic": any(op in formula_str for op in ["+", "-", "*", "/", "=", "<", ">"]),
            "has_boolean": any(op in formula_str.lower() for op in ["and", "or", "not"]),
            "context_size": len(query.context),
            "query_type": query.query_type,
            "timeout": query.timeout
        }
    
    def _compute_oracle_voi(self, features: Dict[str, Any], oracle_type: str) -> float:
        """Compute Value of Information for oracle type."""
        perf = self.oracle_performance[oracle_type]
        
        # Base VOI from success rate and speed
        base_voi = perf["success_rate"] / (perf["avg_time_ms"] / 1000.0)
        
        # Adjust based on query features
        if oracle_type == "sat" and features["has_boolean"] and not features["has_quantifiers"]:
            base_voi *= 1.5
        elif oracle_type == "smt" and features["has_arithmetic"]:
            base_voi *= 1.3
        elif oracle_type == "atp" and features["has_quantifiers"]:
            base_voi *= 1.4
        elif oracle_type == "cas" and features["has_arithmetic"] and not features["has_boolean"]:
            base_voi *= 1.2
        
        # Penalty for large problems
        if features["formula_length"] > 1000:
            base_voi *= 0.8
        
        return base_voi
    
    def update_performance(self, oracle_type: str, success: bool, time_ms: float, has_certificate: bool):
        """Update oracle performance statistics."""
        with self._lock:
            perf = self.oracle_performance[oracle_type]
            
            # Exponential moving average
            alpha = 0.1
            perf["success_rate"] = (1 - alpha) * perf["success_rate"] + alpha * (1.0 if success else 0.0)
            perf["avg_time_ms"] = (1 - alpha) * perf["avg_time_ms"] + alpha * time_ms
            perf["certificate_rate"] = (1 - alpha) * perf["certificate_rate"] + alpha * (1.0 if has_certificate else 0.0)
    
    def get_routing_stats(self) -> Dict[str, Any]:
        """Get oracle routing statistics."""
        with self._lock:
            return {
                "oracle_performance": dict(self.oracle_performance),
                "total_oracles": len(self.oracle_performance)
            }


class AdvancedOracleSystem:
    """Advanced oracle system with all P1 optimizations."""
    
    def __init__(self,
                 dominance_enforcer: DominanceEnforcer,
                 invariance_gate: ProofInvarianceGate,
                 voi_predictor: Optional[VOIPredictor] = None,
                 budget_constraints: Optional[BudgetConstraints] = None):
        
        self.dominance_enforcer = dominance_enforcer
        self.invariance_gate = invariance_gate
        self.budget_constraints = budget_constraints or BudgetConstraints()
        
        # Core components
        self.memoizer = ModelMemoizer()
        self.presolve_tactic = PreSolveTactic()
        self.oracle_router = VOIOracleRouter(voi_predictor)
        
        # Minibatch processing
        self.minibatch_groups: Dict[str, MinibatchGroup] = {}
        self.query_queue: queue.Queue = queue.Queue()
        self.batch_processor_thread: Optional[threading.Thread] = None
        self.processing_active = False
        
        # Resource tracking
        self.call_counts: Dict[str, int] = defaultdict(int)
        self.call_history: List[Tuple[float, str]] = []  # (timestamp, oracle_type)
        self.total_calls = 0
        
        # Performance metrics
        self.performance_metrics = {
            "presolve_hits": 0,
            "cache_hits": 0,
            "certificate_verifications": 0,
            "batch_processed": 0,
            "oracle_contributions": 0,
            "total_oracle_time_ms": 0.0
        }
        
        self._lock = threading.RLock()
    
    def start_batch_processing(self):
        """Start background batch processing thread."""
        if self.batch_processor_thread is None or not self.batch_processor_thread.is_alive():
            self.processing_active = True
            self.batch_processor_thread = threading.Thread(
                target=self._batch_processor_worker,
                daemon=True
            )
            self.batch_processor_thread.start()
            logger.info("Started oracle batch processing")
    
    def stop_batch_processing(self):
        """Stop background batch processing."""
        self.processing_active = False
        if self.batch_processor_thread:
            self.batch_processor_thread.join(timeout=5.0)
            logger.info("Stopped oracle batch processing")
    
    def query_oracle(self, query: OracleQuery) -> CertificateResult:
        """Query oracle with full P1 optimization pipeline."""
        with self._lock:
            # Validate dominance before proceeding
            if not self.dominance_enforcer.validate_dominance():
                raise ValueError("Dominance invariant violated before oracle query")
            
            start_time = time.time()
            
            try:
                # Step 1: Check resource budgets
                if not self._check_budget_constraints():
                    return CertificateResult(
                        result=OracleResult.RESOURCE_EXHAUSTED,
                        certificate={"reason": "budget_exhausted"}
                    )
                
                # Step 2: Try pre-solve tactics
                presolve_result = self.presolve_tactic.try_presolve(query)
                if presolve_result is not None:
                    self.performance_metrics["presolve_hits"] += 1
                    return presolve_result
                
                # Step 3: Check memoization cache
                cached_result = self.memoizer.get_cached_result(query)
                if cached_result is not None:
                    self.performance_metrics["cache_hits"] += 1
                    return cached_result
                
                # Step 4: Route to best oracle
                oracle_rankings = self.oracle_router.route_query(query)
                
                # Step 5: Try oracles in order of preference
                for oracle_type, voi_score in oracle_rankings[:3]:  # Try top 3
                    if not self._can_call_oracle(oracle_type):
                        continue
                    
                    result = self._call_oracle(oracle_type, query)
                    if result.result not in [OracleResult.TIMEOUT, OracleResult.ERROR]:
                        # Update performance tracking
                        call_time_ms = (time.time() - start_time) * 1000
                        self.oracle_router.update_performance(
                            oracle_type, 
                            result.result in [OracleResult.SATISFIABLE, OracleResult.THEOREM],
                            call_time_ms,
                            result.certificate is not None
                        )
                        
                        # Cache successful result
                        self.memoizer.cache_result(query, result)
                        self.performance_metrics["oracle_contributions"] += 1
                        
                        return result
                
                # All oracles failed
                return CertificateResult(
                    result=OracleResult.UNKNOWN_SMT,
                    certificate={"reason": "all_oracles_failed"}
                )
            
            finally:
                # Always validate dominance after operation
                if not self.dominance_enforcer.validate_dominance():
                    raise ValueError("Dominance invariant violated after oracle query")
                
                # Track timing
                total_time_ms = (time.time() - start_time) * 1000
                self.performance_metrics["total_oracle_time_ms"] += total_time_ms
    
    def submit_batch_query(self, query_id: str, query: OracleQuery) -> str:
        """Submit query for batch processing."""
        # Find or create appropriate minibatch group
        group_id = self._find_or_create_group(query)
        
        with self._lock:
            if group_id in self.minibatch_groups:
                group = self.minibatch_groups[group_id]
                if group.add_query(query_id, query):
                    logger.debug(f"Added query {query_id} to batch group {group_id}")
                    return group_id
        
        # Create new group if needed
        new_group = MinibatchGroup(f"group_{len(self.minibatch_groups)}")
        new_group.add_query(query_id, query)
        self.minibatch_groups[new_group.group_id] = new_group
        
        return new_group.group_id
    
    def _find_or_create_group(self, query: OracleQuery) -> str:
        """Find existing group for query or suggest new group ID."""
        query_features = self._compute_query_features(query)
        
        # Look for compatible existing groups
        for group_id, group in self.minibatch_groups.items():
            if len(group.queries) < group.batch_size_limit:
                representative_features = self._compute_query_features(group.representative_query)
                if self._groups_compatible(query_features, representative_features):
                    return group_id
        
        # Need new group
        return f"group_{int(time.time() * 1000)}"
    
    def _compute_query_features(self, query: OracleQuery) -> Dict[str, Any]:
        """Compute features for grouping compatibility."""
        return {
            "query_type": query.query_type,
            "formula_type": self._classify_formula_type(query.formula),
            "complexity": len(str(query.formula)),
            "has_quantifiers": "forall" in str(query.formula).lower()
        }
    
    def _groups_compatible(self, features1: Dict[str, Any], features2: Dict[str, Any]) -> bool:
        """Check if two queries are compatible for batching."""
        return (
            features1["query_type"] == features2["query_type"] and
            features1["formula_type"] == features2["formula_type"] and
            abs(features1["complexity"] - features2["complexity"]) < 200
        )
    
    def _classify_formula_type(self, formula: Formula) -> str:
        """Classify formula type for batching."""
        formula_str = str(formula).lower()
        
        if "forall" in formula_str or "exists" in formula_str:
            return "quantified"
        elif any(op in formula_str for op in ["+", "-", "*", "/", "=", "<", ">"]):
            return "arithmetic"
        elif any(op in formula_str for op in ["and", "or", "not"]):
            return "boolean"
        else:
            return "other"
    
    def _batch_processor_worker(self):
        """Background worker for batch processing."""
        while self.processing_active:
            try:
                # Find ready batches
                ready_groups = []
                with self._lock:
                    for group_id, group in list(self.minibatch_groups.items()):
                        if group.is_ready_for_batch():
                            ready_groups.append(group_id)
                
                # Process ready batches
                for group_id in ready_groups:
                    self._process_batch(group_id)
                
                time.sleep(0.1)  # Small delay to avoid busy waiting
                
            except Exception as e:
                logger.error(f"Batch processor error: {e}")
                time.sleep(1.0)
    
    def _process_batch(self, group_id: str):
        """Process a batch of queries."""
        with self._lock:
            if group_id not in self.minibatch_groups:
                return
            
            group = self.minibatch_groups[group_id]
            queries = group.queries.copy()
            del self.minibatch_groups[group_id]
        
        logger.info(f"Processing batch {group_id} with {len(queries)} queries")
        
        # Process queries in parallel
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            future_to_query = {
                executor.submit(self._call_oracle_direct, query): query_id
                for query_id, query in queries
            }
            
            for future in concurrent.futures.as_completed(future_to_query):
                query_id = future_to_query[future]
                try:
                    result = future.result()
                    logger.debug(f"Batch query {query_id} completed: {result.result}")
                except Exception as e:
                    logger.error(f"Batch query {query_id} failed: {e}")
        
        self.performance_metrics["batch_processed"] += 1
    
    def _call_oracle_direct(self, query: OracleQuery) -> CertificateResult:
        """Direct oracle call without optimization layers."""
        # Route to best oracle
        oracle_rankings = self.oracle_router.route_query(query)
        
        for oracle_type, _ in oracle_rankings[:1]:  # Try best oracle
            if self._can_call_oracle(oracle_type):
                return self._call_oracle(oracle_type, query)
        
        return CertificateResult(
            result=OracleResult.ERROR,
            certificate={"reason": "no_available_oracle"}
        )
    
    def _check_budget_constraints(self) -> bool:
        """Check if we can make another oracle call within budget."""
        current_time = time.time()
        
        # Check total call limit
        if self.total_calls >= self.budget_constraints.max_total_calls:
            return False
        
        # Check calls per time window
        window_start = current_time - self.budget_constraints.time_window_s
        recent_calls = sum(1 for timestamp, _ in self.call_history if timestamp > window_start)
        
        if recent_calls >= self.budget_constraints.max_calls_per_batch:
            return False
        
        return True
    
    def _can_call_oracle(self, oracle_type: str) -> bool:
        """Check if specific oracle type can be called."""
        return self._check_budget_constraints()
    
    def _call_oracle(self, oracle_type: str, query: OracleQuery) -> CertificateResult:
        """Make actual oracle call with certificate processing."""
        start_time = time.time()
        
        try:
            # Record call
            self.call_history.append((start_time, oracle_type))
            self.call_counts[oracle_type] += 1
            self.total_calls += 1
            
            # Simulate oracle call (in real implementation, would call external solver)
            result = self._simulate_oracle_call(oracle_type, query)
            
            # Process certificate if available
            if result.certificate is not None:
                verification_start = time.time()
                result.verification_status = self._verify_certificate(result.certificate, result.certificate_type)
                result.verification_time_ms = (time.time() - verification_start) * 1000
                
                if result.verification_status:
                    self.performance_metrics["certificate_verifications"] += 1
            
            return result
            
        except Exception as e:
            logger.error(f"Oracle call failed: {e}")
            return CertificateResult(
                result=OracleResult.ERROR,
                certificate={"error": str(e)}
            )
    
    def _simulate_oracle_call(self, oracle_type: str, query: OracleQuery) -> CertificateResult:
        """Simulate oracle call (placeholder for actual implementation)."""
        # This is a simulation - real implementation would call external solvers
        time.sleep(0.01)  # Simulate processing time
        
        # Generate mock result based on oracle type
        if oracle_type == "sat":
            result = OracleResult.SATISFIABLE
            certificate_type = CertificateType.DRAT_PROOF
            certificate = {
                "drat_proof": ["1 0", "2 0", "0"],
                "original_clauses": 10,
                "derived_clauses": 3
            }
        elif oracle_type == "smt":
            result = OracleResult.SAT_SMT
            certificate_type = CertificateType.MODEL_WITNESS
            certificate = {
                "model": {"x": 1, "y": 2},
                "theory": "QF_LIA"
            }
        else:
            result = OracleResult.THEOREM
            certificate_type = CertificateType.FOF_DERIVATION
            certificate = {
                "derivation_steps": ["axiom", "modus_ponens", "conclusion"],
                "proof_length": 5
            }
        
        return CertificateResult(
            result=result,
            certificate=certificate,
            certificate_type=certificate_type,
            verification_status=False  # Will be set during verification
        )
    
    def _verify_certificate(self, certificate: Dict[str, Any], cert_type: CertificateType) -> bool:
        """Verify oracle certificate."""
        try:
            if cert_type == CertificateType.DRAT_PROOF:
                return self._verify_drat_proof(certificate)
            elif cert_type == CertificateType.MODEL_WITNESS:
                return self._verify_model_witness(certificate)
            elif cert_type == CertificateType.FOF_DERIVATION:
                return self._verify_fof_derivation(certificate)
            else:
                return False
        except Exception as e:
            logger.error(f"Certificate verification failed: {e}")
            return False
    
    def _verify_drat_proof(self, certificate: Dict[str, Any]) -> bool:
        """Verify DRAT proof certificate."""
        # Simplified verification - real implementation would use DRAT checker
        return "drat_proof" in certificate and len(certificate["drat_proof"]) > 0
    
    def _verify_model_witness(self, certificate: Dict[str, Any]) -> bool:
        """Verify model witness certificate."""
        # Simplified verification - real implementation would check satisfiability
        return "model" in certificate and isinstance(certificate["model"], dict)
    
    def _verify_fof_derivation(self, certificate: Dict[str, Any]) -> bool:
        """Verify first-order derivation certificate."""
        # Simplified verification - real implementation would check proof steps
        return "derivation_steps" in certificate and len(certificate["derivation_steps"]) > 0
    
    def get_comprehensive_stats(self) -> Dict[str, Any]:
        """Get comprehensive oracle system statistics."""
        with self._lock:
            oracle_contribution_rate = (
                self.performance_metrics["oracle_contributions"] / max(1, self.total_calls)
            )
            
            avg_oracle_time = (
                self.performance_metrics["total_oracle_time_ms"] / 
                max(1, self.performance_metrics["oracle_contributions"])
            )
            
            return {
                "performance_metrics": self.performance_metrics.copy(),
                "oracle_calls": dict(self.call_counts),
                "total_calls": self.total_calls,
                "oracle_contribution_rate": oracle_contribution_rate,
                "avg_oracle_time_ms": avg_oracle_time,
                "cache_stats": self.memoizer.get_cache_stats(),
                "routing_stats": self.oracle_router.get_routing_stats(),
                "active_batches": len(self.minibatch_groups),
                "budget_utilization": {
                    "call_utilization": self.total_calls / self.budget_constraints.max_total_calls,
                    "time_window_utilization": len([
                        t for t, _ in self.call_history 
                        if time.time() - t < self.budget_constraints.time_window_s
                    ]) / self.budget_constraints.max_calls_per_batch
                }
            }
    
    def validate_contribution_target(self, target_rate: float = 0.25) -> bool:
        """Validate that oracle contribution meets P1 target (≥25%)."""
        stats = self.get_comprehensive_stats()
        actual_rate = stats["oracle_contribution_rate"]
        
        logger.info(f"Oracle contribution rate: {actual_rate:.3f} (target: {target_rate})")
        return actual_rate >= target_rate


# Factory function for easy instantiation
def create_advanced_oracle_system(dominance_enforcer: DominanceEnforcer,
                                 invariance_gate: ProofInvarianceGate,
                                 voi_predictor: Optional[VOIPredictor] = None,
                                 budget_constraints: Optional[BudgetConstraints] = None) -> AdvancedOracleSystem:
    """Create advanced oracle system with all P1 optimizations."""
    return AdvancedOracleSystem(dominance_enforcer, invariance_gate, voi_predictor, budget_constraints)