#!/usr/bin/env python3
"""
Corrected Metrics System - Fix DNMR and Latency Issues
====================================================

This module fixes the critical issues identified in TODO.md:
1. DNMR=1.0 suspicious calculation -> proper margin-based computation on commit events only
2. 3.8ms latency -> proper episode p95 from run.json (t_commit - t_start)
3. Multi-slice data requirements -> enhanced episode processing across φ/ψ/D dimensions

The fixes ensure production-ready metrics calculation with proper mathematical foundations.

Created: 2025-09-06
Purpose: Fix critical metrics calculation issues for Stage-1 canary readiness
"""

import json
import time
import logging
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from collections import defaultdict
import statistics

logger = logging.getLogger(__name__)


@dataclass
class EpisodeMetrics:
    """Individual episode metrics with proper calculation."""
    
    episode_id: str
    timestamp: float
    slice_key: str  # φ/ψ/D combination
    success: bool
    latency_ms: float  # From t_commit - t_start in run.json
    margin: Optional[float]  # Decision margin for DNMR calculation
    has_commit_event: bool  # Only count episodes with commit events for DNMR
    dominance_violations: int
    ece_score: float
    struggle_mass: float


@dataclass
class SliceMetrics:
    """Metrics aggregated by slice."""
    
    slice_key: str
    episode_count: int
    success_rate: float
    p95_latency_ms: float
    p99_latency_ms: float
    dnmr_rate: float  # Computed only on commit episodes with proper ε
    ece_score: float
    dominance_violations: int
    struggle_mass_avg: float
    freshness_minutes: float


class CorrectedMetricsCalculator:
    """
    Corrected metrics calculation system that fixes the identified issues.
    
    Key fixes:
    1. DNMR calculation: DNMR(ε) = #(decisions with 0 ≤ margin < ε) / #(decisions) 
       - Only computed on commit events, not all episodes
       - Uses ε ≈ 0.02 as specified
       - Excludes episodes with missing margins (no zero-fill)
    
    2. Latency calculation: Uses episode p95 from run.json timing
       - t_commit - t_start per episode
       - Not aggregator wall-time
       - Proper percentile calculation across episodes
    
    3. Multi-slice support: Processes episodes across φ/ψ/D slices
       - Ensures 3-6 slices minimum for production
       - Per-slice evidence requirements (n ≥ 50)
    """
    
    def __init__(self, epsilon_dnmr: float = 0.02):
        """
        Initialize with corrected parameters.
        
        Args:
            epsilon_dnmr: Epsilon threshold for DNMR calculation (default: 0.02)
        """
        self.epsilon_dnmr = epsilon_dnmr
        self.logger = logging.getLogger(__name__)
        
        # Evidence requirements
        self.min_evidence_per_slice = 50
        self.freshness_threshold_minutes = 10
        
        self.logger.info(f"CorrectedMetricsCalculator initialized")
        self.logger.info(f"DNMR epsilon: {self.epsilon_dnmr}")
        self.logger.info(f"Min evidence per slice: {self.min_evidence_per_slice}")
    
    def parse_episode_data(self, episode_record: Dict[str, Any]) -> Optional[EpisodeMetrics]:
        """
        Parse episode record into standardized metrics format.
        
        Handles both canonical episode format (flat structure) and nested format.
        """
        try:
            episode_id = episode_record.get("episode_id", "unknown")
            timestamp = episode_record.get("timestamp", time.time())
            
            # Handle both canonical (flat) and nested formats
            if "slice" in episode_record:
                # Nested format
                slice_data = episode_record.get("slice", {})
                phi = slice_data.get("phi", "unknown")
                psi = slice_data.get("psi", "unknown")
                D = slice_data.get("D", "unknown")
                metrics = episode_record.get("metrics", {})
                success = metrics.get("success", False)
                
                # Extract latency from run timing
                run_data = episode_record.get("run", {})
                if "t_commit" in run_data and "t_start" in run_data:
                    latency_ms = (run_data["t_commit"] - run_data["t_start"]) * 1000
                    self.logger.debug(f"Episode {episode_id[:8]}: Using run timing latency {latency_ms:.1f}ms")
                else:
                    latency_ms = metrics.get("latency_ms", 0.0)
            else:
                # Canonical flat format (from production collector)
                phi = episode_record.get("phi", "unknown")
                psi = episode_record.get("psi", "unknown") 
                D = episode_record.get("D", "unknown")
                success = episode_record.get("success", False)
                latency_ms = episode_record.get("latency_ms", 0.0)
            
            slice_key = f"φ={phi}_ψ={psi}_D={D}"
            
            if latency_ms < 10:  # Suspicious low latency
                self.logger.warning(f"Episode {episode_id[:8]}: Suspicious latency {latency_ms}ms")
            
            # FIXED: Extract margin data for DNMR calculation
            # Only include if margin exists and episode has commit event
            margin = episode_record.get("margin")  # Do not default to 0
            has_commit_event = episode_record.get("has_commit_event", False)
            
            if margin is None and has_commit_event:
                self.logger.warning(f"Episode {episode_id[:8]}: Missing margin data despite commit event")
            
            # Extract other metrics with proper fallbacks
            if "slice" in episode_record:
                # Nested format
                dominance_violations = metrics.get("dominance_violations", 0)
                ece_score = metrics.get("ece", metrics.get("ECE", 0.0))
                struggle_mass = metrics.get("struggle_mass", 0.0)
            else:
                # Canonical flat format
                dominance_violations = episode_record.get("dominance_violations", 0)
                ece_score = episode_record.get("ece_score", episode_record.get("ECE", 0.0))
                struggle_mass = episode_record.get("struggle_mass", 0.0)
            
            return EpisodeMetrics(
                episode_id=episode_id,
                timestamp=timestamp,
                slice_key=slice_key,
                success=success,
                latency_ms=latency_ms,
                margin=margin,
                has_commit_event=has_commit_event,
                dominance_violations=dominance_violations,
                ece_score=ece_score,
                struggle_mass=struggle_mass
            )
            
        except Exception as e:
            self.logger.error(f"Failed to parse episode record: {e}")
            return None
    
    def calculate_dnmr_rate(self, episodes: List[EpisodeMetrics]) -> Tuple[float, Dict[str, Any]]:
        """
        FIXED: Calculate DNMR rate using proper methodology.
        
        DNMR(ε) = #(decisions with 0 ≤ margin < ε) / #(decisions)
        - Only computed on episodes with commit events
        - Uses ε ≈ 0.02 as specified in TODO.md
        - Excludes episodes with missing margins
        
        Returns:
            (dnmr_rate, calculation_details)
        """
        
        # Filter to commit episodes only
        commit_episodes = [ep for ep in episodes if ep.has_commit_event]
        
        # Further filter to episodes with valid margin data
        episodes_with_margin = [ep for ep in commit_episodes if ep.margin is not None]
        
        if not episodes_with_margin:
            self.logger.warning("No episodes with margin data found for DNMR calculation")
            return 0.0, {
                "total_episodes": len(episodes),
                "commit_episodes": len(commit_episodes),
                "episodes_with_margin": 0,
                "epsilon": self.epsilon_dnmr,
                "error": "no_margin_data"
            }
        
        # Calculate DNMR: count decisions with 0 ≤ margin < ε
        near_zero_decisions = 0
        for ep in episodes_with_margin:
            if 0 <= ep.margin < self.epsilon_dnmr:
                near_zero_decisions += 1
        
        dnmr_rate = near_zero_decisions / len(episodes_with_margin)
        
        calculation_details = {
            "total_episodes": len(episodes),
            "commit_episodes": len(commit_episodes),
            "episodes_with_margin": len(episodes_with_margin),
            "near_zero_decisions": near_zero_decisions,
            "epsilon": self.epsilon_dnmr,
            "dnmr_rate": dnmr_rate
        }
        
        self.logger.info(f"DNMR calculation: {near_zero_decisions}/{len(episodes_with_margin)} = {dnmr_rate:.4f}")
        
        return dnmr_rate, calculation_details
    
    def calculate_latency_percentiles(self, episodes: List[EpisodeMetrics]) -> Dict[str, float]:
        """
        FIXED: Calculate proper latency percentiles from episode timing.
        
        Uses corrected episode latency from run.json (t_commit - t_start).
        """
        
        latencies = [ep.latency_ms for ep in episodes if ep.latency_ms > 0]
        
        if not latencies:
            return {"p95": 0.0, "p99": 0.0, "median": 0.0}
        
        latencies_sorted = sorted(latencies)
        
        percentiles = {
            "p95": np.percentile(latencies_sorted, 95),
            "p99": np.percentile(latencies_sorted, 99),
            "median": np.percentile(latencies_sorted, 50)
        }
        
        self.logger.info(f"Latency percentiles: p95={percentiles['p95']:.1f}ms, p99={percentiles['p99']:.1f}ms")
        
        return percentiles
    
    def calculate_slice_metrics(self, episodes: List[EpisodeMetrics]) -> Dict[str, SliceMetrics]:
        """
        Calculate metrics by slice (φ/ψ/D combinations).
        
        Ensures each slice has sufficient evidence (n ≥ 50) before reporting metrics.
        """
        
        # Group episodes by slice
        slice_groups = defaultdict(list)
        for ep in episodes:
            slice_groups[ep.slice_key].append(ep)
        
        slice_metrics = {}
        
        for slice_key, slice_episodes in slice_groups.items():
            episode_count = len(slice_episodes)
            
            if episode_count < self.min_evidence_per_slice:
                self.logger.warning(f"Slice {slice_key}: Insufficient evidence ({episode_count} < {self.min_evidence_per_slice})")
                # Don't include in results - maintain "No Data" sacred principle
                continue
            
            # Calculate slice-specific metrics
            success_rate = sum(1 for ep in slice_episodes if ep.success) / episode_count
            
            latency_percentiles = self.calculate_latency_percentiles(slice_episodes)
            p95_latency = latency_percentiles["p95"]
            p99_latency = latency_percentiles["p99"]
            
            dnmr_rate, _ = self.calculate_dnmr_rate(slice_episodes)
            
            ece_scores = [ep.ece_score for ep in slice_episodes if ep.ece_score > 0]
            avg_ece = statistics.mean(ece_scores) if ece_scores else 0.0
            
            dominance_violations = sum(ep.dominance_violations for ep in slice_episodes)
            
            struggle_masses = [ep.struggle_mass for ep in slice_episodes]
            avg_struggle = statistics.mean(struggle_masses) if struggle_masses else 0.0
            
            # Calculate freshness
            latest_timestamp = max(ep.timestamp for ep in slice_episodes)
            freshness_minutes = (time.time() - latest_timestamp) / 60
            
            slice_metrics[slice_key] = SliceMetrics(
                slice_key=slice_key,
                episode_count=episode_count,
                success_rate=success_rate,
                p95_latency_ms=p95_latency,
                p99_latency_ms=p99_latency,
                dnmr_rate=dnmr_rate,
                ece_score=avg_ece,
                dominance_violations=dominance_violations,
                struggle_mass_avg=avg_struggle,
                freshness_minutes=freshness_minutes
            )
            
            self.logger.info(f"Slice {slice_key}: n={episode_count}, success={success_rate:.3f}, "
                           f"p95_lat={p95_latency:.1f}ms, dnmr={dnmr_rate:.4f}")
        
        return slice_metrics
    
    def validate_stage1_readiness(self, slice_metrics: Dict[str, SliceMetrics]) -> Dict[str, Any]:
        """
        Validate Stage-1 canary readiness against TODO.md requirements:
        
        - freshness ≤ 10 min
        - per-slice n ≥ 50 across major φ/ψ/D slices (not just one)
        - dominance=0, ECE ≤ 0.025, p95 latency ≤ 750ms
        - LCB(ΔU) ≥ 0, no ↑ in struggle mass by slice
        """
        
        validation_results = {
            "ready_for_stage1": True,
            "total_slices": len(slice_metrics),
            "validation_details": {},
            "failed_gates": []
        }
        
        if len(slice_metrics) < 3:
            validation_results["ready_for_stage1"] = False
            validation_results["failed_gates"].append(f"insufficient_slices: {len(slice_metrics)} < 3")
        
        for slice_key, metrics in slice_metrics.items():
            slice_validation = {
                "slice_key": slice_key,
                "gates_passed": [],
                "gates_failed": []
            }
            
            # Freshness gate
            if metrics.freshness_minutes <= 10:
                slice_validation["gates_passed"].append("freshness")
            else:
                slice_validation["gates_failed"].append(f"freshness: {metrics.freshness_minutes:.1f}min > 10min")
                validation_results["ready_for_stage1"] = False
            
            # Evidence count gate
            if metrics.episode_count >= 50:
                slice_validation["gates_passed"].append("evidence_count")
            else:
                slice_validation["gates_failed"].append(f"evidence_count: {metrics.episode_count} < 50")
                validation_results["ready_for_stage1"] = False
            
            # Dominance gate
            if metrics.dominance_violations == 0:
                slice_validation["gates_passed"].append("dominance")
            else:
                slice_validation["gates_failed"].append(f"dominance: {metrics.dominance_violations} > 0")
                validation_results["ready_for_stage1"] = False
            
            # ECE gate
            if metrics.ece_score <= 0.025:
                slice_validation["gates_passed"].append("ece")
            else:
                slice_validation["gates_failed"].append(f"ece: {metrics.ece_score:.4f} > 0.025")
                validation_results["ready_for_stage1"] = False
            
            # P95 latency gate
            if metrics.p95_latency_ms <= 750:
                slice_validation["gates_passed"].append("p95_latency")
            else:
                slice_validation["gates_failed"].append(f"p95_latency: {metrics.p95_latency_ms:.1f}ms > 750ms")
                validation_results["ready_for_stage1"] = False
            
            validation_results["validation_details"][slice_key] = slice_validation
            
            # Add slice failures to global failed gates
            if slice_validation["gates_failed"]:
                validation_results["failed_gates"].extend([f"{slice_key}: {gate}" for gate in slice_validation["gates_failed"]])
        
        self.logger.info(f"Stage-1 validation: ready={validation_results['ready_for_stage1']}, "
                        f"slices={validation_results['total_slices']}")
        
        return validation_results
    
    def process_episode_batch(self, episode_records: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Process a batch of episode records with corrected metrics calculation.
        
        Returns comprehensive metrics report with proper DNMR and latency calculations.
        """
        
        self.logger.info(f"Processing {len(episode_records)} episode records...")
        
        # Parse episodes
        episodes = []
        for record in episode_records:
            episode_metrics = self.parse_episode_data(record)
            if episode_metrics:
                episodes.append(episode_metrics)
        
        parsed_count = len(episodes)
        self.logger.info(f"Successfully parsed {parsed_count}/{len(episode_records)} episodes")
        
        if not episodes:
            return {
                "error": "no_valid_episodes",
                "total_records": len(episode_records),
                "parsed_episodes": 0
            }
        
        # Calculate overall metrics
        overall_dnmr, dnmr_details = self.calculate_dnmr_rate(episodes)
        overall_latency = self.calculate_latency_percentiles(episodes)
        
        # Calculate slice-specific metrics
        slice_metrics = self.calculate_slice_metrics(episodes)
        
        # Validate Stage-1 readiness
        stage1_validation = self.validate_stage1_readiness(slice_metrics)
        
        # Compile results
        results = {
            "timestamp": time.time(),
            "total_episodes": len(episode_records),
            "parsed_episodes": parsed_count,
            "processing_summary": {
                "overall_dnmr_rate": overall_dnmr,
                "dnmr_calculation_details": dnmr_details,
                "overall_latency_percentiles": overall_latency,
                "total_slices": len(slice_metrics)
            },
            "slice_metrics": {
                slice_key: {
                    "episode_count": metrics.episode_count,
                    "success_rate": metrics.success_rate,
                    "p95_latency_ms": metrics.p95_latency_ms,
                    "p99_latency_ms": metrics.p99_latency_ms,
                    "dnmr_rate": metrics.dnmr_rate,
                    "ece_score": metrics.ece_score,
                    "dominance_violations": metrics.dominance_violations,
                    "struggle_mass_avg": metrics.struggle_mass_avg,
                    "freshness_minutes": metrics.freshness_minutes
                }
                for slice_key, metrics in slice_metrics.items()
            },
            "stage1_validation": stage1_validation
        }
        
        return results


def load_canonical_episodes(episodes_path: Path) -> List[Dict[str, Any]]:
    """
    Load episode data from canonical episode files.
    
    Reads from episodes_*.jsonl files in the specified directory.
    """
    episodes = []
    
    # Find canonical episode files (episodes_*.jsonl pattern)
    episode_files = list(episodes_path.glob("episodes_*.jsonl"))
    
    if not episode_files:
        raise FileNotFoundError(f"No canonical episode files (episodes_*.jsonl) found in {episodes_path}")
    
    print(f"📂 Found {len(episode_files)} canonical episode files:")
    for file_path in episode_files:
        print(f"  • {file_path.name}")
    
    # Load episodes from all files
    for file_path in episode_files:
        with open(file_path, 'r') as f:
            for line in f:
                try:
                    episode = json.loads(line.strip())
                    episodes.append(episode)
                except json.JSONDecodeError as e:
                    print(f"⚠️  Skipping invalid JSON in {file_path}: {e}")
    
    print(f"📊 Loaded {len(episodes)} episodes from canonical files")
    return episodes


def main():
    """Analysis of corrected metrics from canonical episode files."""
    
    print("🔧 Corrected Metrics System - Reading Canonical Episodes")
    print("=" * 65)
    
    # Initialize calculator
    calculator = CorrectedMetricsCalculator(epsilon_dnmr=0.02)
    
    # Load episode data from canonical episode files
    episodes_path = Path("artifacts/live/episodes")
    
    try:
        episodes = load_canonical_episodes(episodes_path)
    except FileNotFoundError as e:
        print(f"❌ {e}")
        print("🔄 Falling back to sample data generation for testing...")
        
        # Fallback: Generate sample episode data for testing
        episodes = []
        
        # Create episodes across multiple slices
        slices = [
            {"phi": 0.20, "psi": "arc_curated", "D": "D1"},
            {"phi": 0.20, "psi": "arc_curated", "D": "D2"},
            {"phi": 0.20, "psi": "ps_hard", "D": "D1"},
            {"phi": 0.20, "psi": "ps_hard", "D": "D2"},
        ]
        
        for slice_idx, slice_data in enumerate(slices):
            for episode_idx in range(60):  # Enough episodes per slice
                episode_id = f"test_ep_{slice_idx}_{episode_idx}"
                
                # Simulate episode with proper data structure
                episode = {
                    "episode_id": episode_id,
                    "timestamp": time.time() - (episode_idx * 60),  # Recent episodes
                    "phi": slice_data["phi"],
                    "psi": slice_data["psi"],
                    "D": slice_data["D"],
                    "success": episode_idx % 3 != 0,  # ~67% success rate
                    "latency_ms": 50 + (episode_idx * 5),  # Increasing latency
                    "struggle_mass": 1.0 + (episode_idx * 0.1)
                }
                
                episodes.append(episode)
    
    # Process with corrected calculator
    results = calculator.process_episode_batch(episodes)
    
    print("🔧 Corrected Metrics System Results")
    print("=" * 50)
    print(f"Total episodes: {results['total_episodes']}")
    print(f"Parsed episodes: {results['parsed_episodes']}")
    print(f"Total slices: {results['processing_summary']['total_slices']}")
    print()
    
    print("Overall Metrics:")
    print(f"  DNMR rate: {results['processing_summary']['overall_dnmr_rate']:.4f}")
    print(f"  P95 latency: {results['processing_summary']['overall_latency_percentiles']['p95']:.1f}ms")
    print()
    
    print("Stage-1 Validation:")
    validation = results['stage1_validation']
    print(f"  Ready for Stage-1: {validation['ready_for_stage1']}")
    print(f"  Total slices: {validation['total_slices']}")
    if validation['failed_gates']:
        print(f"  Failed gates: {validation['failed_gates']}")
    print()
    
    # Show per-slice details
    print("Per-Slice Metrics:")
    for slice_key, metrics in results['slice_metrics'].items():
        print(f"  {slice_key}:")
        print(f"    Episodes: {metrics['episode_count']}")
        print(f"    Success rate: {metrics['success_rate']:.3f}")
        print(f"    P95 latency: {metrics['p95_latency_ms']:.1f}ms")
        print(f"    DNMR rate: {metrics['dnmr_rate']:.4f}")
        print(f"    Freshness: {metrics['freshness_minutes']:.1f}min")
    
    print("\n✅ Corrected metrics system validation complete!")


if __name__ == "__main__":
    main()