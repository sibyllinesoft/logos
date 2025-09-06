"""
Struggle Auditor v1 - Comprehensive failure analysis and regret tracking

Per TODO.md: "Add a first-class Struggle Audit that tags, quantifies, and replays 
hard failures; feed those signals into (a) PS-Hard family expansion and 
(b) the trust-region knob scheduler; gate merges on 'struggle mass' going down."

Implements per-episode metrics:
• DNMR(ε): dominance near-miss rate = P(0 ≤ margin < ε), ε=0.02
• RIH: rank-instability hits = P(forced_expands > N), N=2
• FEO: forced-expand overhead = steps_expand / steps_total
• CDI: calibration drift index = CUSUM of ECE residuals vs bound
• DCR: decoy confusion rate = P(decoy program beats ground truth on visible tests but fails hidden)
• ORR: oracle reliance ratio = oracle_steps / total_steps
• OFR: oracle failure rate
• HDG: hint-dependency gap = Δ success/time with vs. without skeptical hints
• ψ-resilience: P(recovery time > 2 steps) under disruptions

Regret mass = bucket_share × (Δ runtime over budget or Δ failure risk)
"""

import json
import hashlib
import time
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional, Tuple, Union
from collections import defaultdict
from pathlib import Path
import numpy as np
from enum import Enum


class StruggleBucket(Enum):
    """Buckets for categorizing struggle patterns."""
    DOMINANCE_NEAR_MISS = "dominance_near_miss"
    RANK_INSTABILITY = "rank_instability" 
    FORCED_EXPAND_OVERHEAD = "forced_expand_overhead"
    CALIBRATION_DRIFT = "calibration_drift"
    DECOY_CONFUSION = "decoy_confusion"
    ORACLE_RELIANCE = "oracle_reliance"
    ORACLE_FAILURE = "oracle_failure"
    HINT_DEPENDENCY = "hint_dependency"
    PSI_RESILIENCE = "psi_resilience"


@dataclass
class StruggleMetrics:
    """Per-episode struggle metrics."""
    
    # Core metrics from TODO.md
    dnmr: float = 0.0  # Dominance near-miss rate (ε=0.02)
    rih: float = 0.0   # Rank-instability hits (P(forced_expands > 2))
    feo: float = 0.0   # Forced-expand overhead (steps_expand / steps_total)
    cdi: float = 0.0   # Calibration drift index (CUSUM ECE residuals)
    dcr: float = 0.0   # Decoy confusion rate
    orr: float = 0.0   # Oracle reliance ratio (oracle_steps / total_steps)
    ofr: float = 0.0   # Oracle failure rate
    hdg: float = 0.0   # Hint-dependency gap (Δ success/time with/without hints)
    psi_resilience: float = 0.0  # P(recovery time > 2 steps) under disruptions
    
    # Contextual information
    episode_id: str = ""
    family_phi: str = ""  # φ family identifier
    disruption_psi: str = ""  # ψ disruption type
    difficulty_rung: int = 0  # D rung (D0..D3)
    knob_vector: Dict[str, float] = field(default_factory=dict)  # θ parameters
    
    # Runtime information
    total_steps: int = 0
    expand_steps: int = 0
    oracle_steps: int = 0
    recovery_time: float = 0.0
    budget_exceeded: bool = False
    failure_occurred: bool = False
    
    # Timestamps
    start_time: float = field(default_factory=time.time)
    end_time: float = 0.0
    
    def compute_regret_mass(self, bucket_share: float, budget_ms: float = 5000.0) -> float:
        """
        Compute regret mass = bucket_share × (Δ runtime over budget or Δ failure risk).
        
        Args:
            bucket_share: Share of episodes this bucket represents
            budget_ms: Runtime budget in milliseconds
            
        Returns:
            Regret mass score for prioritization
        """
        runtime_ms = (self.end_time - self.start_time) * 1000
        runtime_penalty = max(0.0, runtime_ms - budget_ms) / budget_ms
        failure_penalty = 1.0 if self.failure_occurred else 0.0
        
        regret = runtime_penalty + failure_penalty
        return bucket_share * regret
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "dnmr": self.dnmr,
            "rih": self.rih, 
            "feo": self.feo,
            "cdi": self.cdi,
            "dcr": self.dcr,
            "orr": self.orr,
            "ofr": self.ofr,
            "hdg": self.hdg,
            "psi_resilience": self.psi_resilience,
            "episode_id": self.episode_id,
            "family_phi": self.family_phi,
            "disruption_psi": self.disruption_psi,
            "difficulty_rung": self.difficulty_rung,
            "knob_vector": self.knob_vector.copy(),
            "total_steps": self.total_steps,
            "expand_steps": self.expand_steps,
            "oracle_steps": self.oracle_steps,
            "recovery_time": self.recovery_time,
            "budget_exceeded": self.budget_exceeded,
            "failure_occurred": self.failure_occurred,
            "start_time": self.start_time,
            "end_time": self.end_time
        }


@dataclass
class StruggleEpisode:
    """Single episode with struggle metrics and replay information."""
    
    episode_id: str
    metrics: StruggleMetrics
    trace_data: Dict[str, Any]  # Raw trace data for replay
    regret_mass: float = 0.0
    bucket_assignments: List[StruggleBucket] = field(default_factory=list)
    counterfactual_results: Dict[str, Any] = field(default_factory=dict)
    
    def classify_into_buckets(self, thresholds: Dict[str, float]) -> List[StruggleBucket]:
        """Classify episode into struggle buckets based on thresholds."""
        buckets = []
        
        # DNMR threshold (default 0.01 = 1%)
        if self.metrics.dnmr >= thresholds.get("dnmr", 0.01):
            buckets.append(StruggleBucket.DOMINANCE_NEAR_MISS)
        
        # RIH threshold (default 0.10 = 10%)
        if self.metrics.rih >= thresholds.get("rih", 0.10):
            buckets.append(StruggleBucket.RANK_INSTABILITY)
        
        # FEO threshold (default 0.20 = 20%)
        if self.metrics.feo >= thresholds.get("feo", 0.20):
            buckets.append(StruggleBucket.FORCED_EXPAND_OVERHEAD)
        
        # CDI threshold (default 0.1)
        if self.metrics.cdi >= thresholds.get("cdi", 0.1):
            buckets.append(StruggleBucket.CALIBRATION_DRIFT)
        
        # DCR threshold (default 0.05 = 5%)
        if self.metrics.dcr >= thresholds.get("dcr", 0.05):
            buckets.append(StruggleBucket.DECOY_CONFUSION)
        
        # ORR threshold (default 0.30 = 30%)
        if self.metrics.orr >= thresholds.get("orr", 0.30):
            buckets.append(StruggleBucket.ORACLE_RELIANCE)
        
        # OFR threshold (default 0.10 = 10%)
        if self.metrics.ofr >= thresholds.get("ofr", 0.10):
            buckets.append(StruggleBucket.ORACLE_FAILURE)
        
        # HDG threshold (default 0.20 = 20% performance gap)
        if self.metrics.hdg >= thresholds.get("hdg", 0.20):
            buckets.append(StruggleBucket.HINT_DEPENDENCY)
        
        # ψ-resilience threshold (default 0.30 = 30%)
        if self.metrics.psi_resilience >= thresholds.get("psi_resilience", 0.30):
            buckets.append(StruggleBucket.PSI_RESILIENCE)
        
        self.bucket_assignments = buckets
        return buckets


@dataclass
class StruggleBucketReport:
    """Aggregated report for a struggle bucket."""
    
    bucket: StruggleBucket
    episode_count: int
    total_regret_mass: float
    avg_regret_mass: float
    bucket_share: float  # Fraction of total episodes
    trend_direction: str  # "improving", "worsening", "stable"
    top_episodes: List[str]  # Top-K episode IDs by regret mass
    recommended_actions: List[str] = field(default_factory=list)
    
    def generate_recommendations(self) -> List[str]:
        """Generate research recommendations based on bucket type."""
        recommendations = {
            StruggleBucket.DOMINANCE_NEAR_MISS: [
                "Expand policy + Blackwell witness audit + calibrator refresh",
                "Review dominance threshold sensitivity",
                "Validate posterior collapse fidelity"
            ],
            StruggleBucket.RANK_INSTABILITY: [
                "CRM/indexing and transposition-table tuning",
                "Investigate VOI predictor miss (μ high, realized ΔΦ low)",
                "Forced-expand budget optimization"
            ],
            StruggleBucket.FORCED_EXPAND_OVERHEAD: [
                "CRM/indexing optimization",
                "VOI threshold calibration", 
                "Memory pressure analysis"
            ],
            StruggleBucket.CALIBRATION_DRIFT: [
                "Calibrator refresh with expanded reference set",
                "CUSUM threshold adjustment",
                "Bucket frequency rebalancing"
            ],
            StruggleBucket.DECOY_CONFUSION: [
                "Stronger hidden-test generation",
                "Decoy detectors in VOI (penalize lookalikes)",
                "Solver UNSAT core analysis"
            ],
            StruggleBucket.ORACLE_RELIANCE: [
                "Oracle trigger thresholds optimization",
                "Certificate import path refinement",
                "MBQI/E-matching trigger adjustment"
            ],
            StruggleBucket.ORACLE_FAILURE: [
                "Oracle timeout and retry policy",
                "Fallback solver integration",
                "Oracle result validation"
            ],
            StruggleBucket.HINT_DEPENDENCY: [
                "Hint-trust modeling (V11)",
                "Dual-view invariance gate per commit",
                "Skeptical hint integration"
            ],
            StruggleBucket.PSI_RESILIENCE: [
                "Disruption recovery optimization",
                "ψ-family robustness testing",
                "Recovery time budget adjustment"
            ]
        }
        
        self.recommended_actions = recommendations.get(self.bucket, [])
        return self.recommended_actions


class StruggleAuditor:
    """
    Main Struggle Auditor that aggregates traces into metrics and generates reports.
    
    Per TODO.md: "Build a Struggle Auditor that (1) aggregates crm_actions/safety/
    calibration/*_runs/oracle_calls/voi_decisions.jsonl into per-episode features;
    (2) computes metrics by family φ, disruption ψ, D rung, and knob vector θ;
    (3) emits counterfactual replays for top-K struggle episodes."
    """
    
    def __init__(
        self, 
        trace_dirs: List[Path],
        thresholds: Optional[Dict[str, float]] = None,
        top_k_episodes: int = 10
    ):
        """
        Initialize Struggle Auditor.
        
        Args:
            trace_dirs: Directories containing trace JSONL files
            thresholds: Threshold values for bucket classification
            top_k_episodes: Number of top episodes to track per bucket
        """
        self.trace_dirs = trace_dirs
        self.top_k_episodes = top_k_episodes
        
        # Default thresholds per TODO.md
        self.thresholds = thresholds or {
            "dnmr": 0.01,  # 1%
            "rih": 0.10,   # 10% 
            "feo": 0.20,   # 20%
            "cdi": 0.1,    # Calibration drift
            "dcr": 0.05,   # 5%
            "orr": 0.30,   # 30%
            "ofr": 0.10,   # 10%
            "hdg": 0.20,   # 20%
            "psi_resilience": 0.30  # 30%
        }
        
        # Storage
        self.episodes: Dict[str, StruggleEpisode] = {}
        self.bucket_reports: Dict[StruggleBucket, StruggleBucketReport] = {}
        self.audit_timestamp = time.time()
    
    def aggregate_traces(self) -> Dict[str, Any]:
        """
        Aggregate trace JSONL files into per-episode metrics.
        
        Returns:
            Aggregation summary with episode count and processing stats
        """
        aggregation_stats = {
            "episodes_processed": 0,
            "trace_files_read": 0,
            "processing_errors": [],
            "start_time": time.time()
        }
        
        for trace_dir in self.trace_dirs:
            try:
                # Process different trace file types
                trace_files = [
                    "crm_actions.jsonl",
                    "safety.jsonl", 
                    "calibration.jsonl",
                    "oracle_calls.jsonl",
                    "voi_decisions.jsonl"
                ]
                
                for trace_file in trace_files:
                    trace_path = trace_dir / trace_file
                    if trace_path.exists():
                        self._process_trace_file(trace_path)
                        aggregation_stats["trace_files_read"] += 1
                        
            except Exception as e:
                aggregation_stats["processing_errors"].append({
                    "trace_dir": str(trace_dir),
                    "error": str(e)
                })
        
        aggregation_stats["episodes_processed"] = len(self.episodes)
        aggregation_stats["end_time"] = time.time()
        
        return aggregation_stats
    
    def _process_trace_file(self, trace_path: Path):
        """Process a single trace JSONL file."""
        try:
            with open(trace_path, 'r') as f:
                for line in f:
                    if line.strip():
                        trace_data = json.loads(line)
                        episode_id = trace_data.get("episode_id", "unknown")
                        
                        # Get or create episode
                        if episode_id not in self.episodes:
                            self.episodes[episode_id] = StruggleEpisode(
                                episode_id=episode_id,
                                metrics=StruggleMetrics(episode_id=episode_id),
                                trace_data={}
                            )
                        
                        # Update episode with trace data
                        self._update_episode_metrics(self.episodes[episode_id], trace_data)
                        
        except Exception as e:
            raise RuntimeError(f"Failed to process {trace_path}: {e}")
    
    def _update_episode_metrics(self, episode: StruggleEpisode, trace_data: Dict[str, Any]):
        """Update episode metrics from trace data."""
        metrics = episode.metrics
        
        # Extract trace type and update appropriate metrics
        trace_type = trace_data.get("trace_type", "")
        
        if trace_type == "crm_action":
            self._update_crm_metrics(metrics, trace_data)
        elif trace_type == "safety":
            self._update_safety_metrics(metrics, trace_data)
        elif trace_type == "calibration":
            self._update_calibration_metrics(metrics, trace_data)
        elif trace_type == "oracle_call":
            self._update_oracle_metrics(metrics, trace_data)
        elif trace_type == "voi_decision":
            self._update_voi_metrics(metrics, trace_data)
        
        # Update contextual information
        metrics.family_phi = trace_data.get("family_phi", metrics.family_phi)
        metrics.disruption_psi = trace_data.get("disruption_psi", metrics.disruption_psi)
        metrics.difficulty_rung = trace_data.get("difficulty_rung", metrics.difficulty_rung)
        
        if "knob_vector" in trace_data:
            metrics.knob_vector.update(trace_data["knob_vector"])
        
        # Update episode trace data
        episode.trace_data[f"{trace_type}_{len(episode.trace_data)}"] = trace_data
    
    def _update_crm_metrics(self, metrics: StruggleMetrics, trace_data: Dict[str, Any]):
        """Update CRM-related metrics from trace."""
        if "action_type" in trace_data:
            if trace_data["action_type"] == "expand":
                metrics.expand_steps += 1
            
            metrics.total_steps += 1
        
        # Update FEO (forced-expand overhead)
        if metrics.total_steps > 0:
            metrics.feo = metrics.expand_steps / metrics.total_steps
    
    def _update_safety_metrics(self, metrics: StruggleMetrics, trace_data: Dict[str, Any]):
        """Update safety-related metrics from trace."""
        # DNMR: dominance near-miss rate
        if "dominance_margin" in trace_data:
            margin = trace_data["dominance_margin"]
            if 0.0 <= margin < 0.02:  # ε=0.02
                metrics.dnmr += 1.0  # Will be normalized later
        
        # Update failure status
        if trace_data.get("safety_violation", False):
            metrics.failure_occurred = True
    
    def _update_calibration_metrics(self, metrics: StruggleMetrics, trace_data: Dict[str, Any]):
        """Update calibration-related metrics from trace."""
        # CDI: calibration drift index (CUSUM of ECE residuals)
        if "ece_residual" in trace_data:
            ece_residual = trace_data["ece_residual"]
            metrics.cdi += abs(ece_residual)  # Cumulative sum of absolute residuals
        
        # DCR: decoy confusion rate
        if trace_data.get("decoy_confused", False):
            metrics.dcr += 1.0  # Will be normalized later
    
    def _update_oracle_metrics(self, metrics: StruggleMetrics, trace_data: Dict[str, Any]):
        """Update oracle-related metrics from trace."""
        if trace_data.get("oracle_called", False):
            metrics.oracle_steps += 1
            
            if trace_data.get("oracle_failed", False):
                metrics.ofr += 1.0  # Will be normalized later
        
        # Update ORR (oracle reliance ratio)
        if metrics.total_steps > 0:
            metrics.orr = metrics.oracle_steps / metrics.total_steps
    
    def _update_voi_metrics(self, metrics: StruggleMetrics, trace_data: Dict[str, Any]):
        """Update VOI-related metrics from trace."""
        # RIH: rank-instability hits
        forced_expands = trace_data.get("forced_expands", 0)
        if forced_expands > 2:  # N=2 threshold
            metrics.rih += 1.0  # Will be normalized later
        
        # HDG: hint-dependency gap
        if "hint_dependency_delta" in trace_data:
            metrics.hdg = max(metrics.hdg, trace_data["hint_dependency_delta"])
        
        # ψ-resilience: recovery time under disruptions
        if "recovery_time" in trace_data and trace_data["recovery_time"] > 2.0:
            metrics.psi_resilience += 1.0  # Will be normalized later
    
    def compute_bucket_reports(self) -> Dict[StruggleBucket, StruggleBucketReport]:
        """Compute aggregated reports for each struggle bucket."""
        # Normalize per-episode metrics first
        self._normalize_episode_metrics()
        
        # Classify episodes into buckets
        bucket_episodes: Dict[StruggleBucket, List[StruggleEpisode]] = defaultdict(list)
        
        for episode in self.episodes.values():
            buckets = episode.classify_into_buckets(self.thresholds)
            for bucket in buckets:
                bucket_episodes[bucket].append(episode)
        
        # Generate reports
        total_episodes = len(self.episodes)
        
        for bucket, episodes in bucket_episodes.items():
            # Compute regret masses
            bucket_share = len(episodes) / total_episodes if total_episodes > 0 else 0.0
            
            for episode in episodes:
                episode.regret_mass = episode.metrics.compute_regret_mass(bucket_share)
            
            # Sort by regret mass and take top-K
            episodes.sort(key=lambda e: e.regret_mass, reverse=True)
            top_episodes = episodes[:self.top_k_episodes]
            
            # Compute aggregates
            total_regret = sum(e.regret_mass for e in episodes)
            avg_regret = total_regret / len(episodes) if episodes else 0.0
            
            # Create report
            report = StruggleBucketReport(
                bucket=bucket,
                episode_count=len(episodes),
                total_regret_mass=total_regret,
                avg_regret_mass=avg_regret,
                bucket_share=bucket_share,
                trend_direction=self._compute_trend(bucket, episodes),
                top_episodes=[e.episode_id for e in top_episodes]
            )
            
            # Generate recommendations
            report.generate_recommendations()
            self.bucket_reports[bucket] = report
        
        return self.bucket_reports
    
    def _normalize_episode_metrics(self):
        """Normalize episode metrics that were accumulated as counts."""
        for episode in self.episodes.values():
            metrics = episode.metrics
            
            # Normalize count-based metrics to rates
            if metrics.total_steps > 0:
                metrics.dnmr /= metrics.total_steps
                metrics.rih /= metrics.total_steps
                metrics.dcr /= metrics.total_steps
                metrics.psi_resilience /= metrics.total_steps
            
            if metrics.oracle_steps > 0:
                metrics.ofr /= metrics.oracle_steps
    
    def _compute_trend(self, bucket: StruggleBucket, episodes: List[StruggleEpisode]) -> str:
        """Compute trend direction for bucket over time."""
        # Sort episodes by timestamp
        episodes_by_time = sorted(episodes, key=lambda e: e.metrics.start_time)
        
        if len(episodes_by_time) < 2:
            return "stable"
        
        # Simple trend: compare first half vs second half
        mid_point = len(episodes_by_time) // 2
        first_half_avg = np.mean([e.regret_mass for e in episodes_by_time[:mid_point]])
        second_half_avg = np.mean([e.regret_mass for e in episodes_by_time[mid_point:]])
        
        trend_threshold = 0.05  # 5% change threshold
        relative_change = (second_half_avg - first_half_avg) / max(first_half_avg, 1e-6)
        
        if relative_change > trend_threshold:
            return "worsening"
        elif relative_change < -trend_threshold:
            return "improving"
        else:
            return "stable"
    
    def generate_counterfactual_replays(self, max_replays: int = 5) -> Dict[str, Any]:
        """
        Generate counterfactual replays for top-K struggle episodes.
        
        Args:
            max_replays: Maximum number of replays to generate
            
        Returns:
            Dictionary of replay configurations and results
        """
        replays = {
            "generated_at": time.time(),
            "max_replays": max_replays,
            "replays": []
        }
        
        # Get highest regret mass episodes across all buckets
        all_episodes = [(e, bucket) for bucket, episodes in self.bucket_reports.items() 
                       for e in [self.episodes[ep_id] for ep_id in episodes.top_episodes]]
        all_episodes.sort(key=lambda x: x[0].regret_mass, reverse=True)
        
        for episode, bucket in all_episodes[:max_replays]:
            replay_config = self._generate_replay_config(episode, bucket)
            replays["replays"].append(replay_config)
        
        return replays
    
    def _generate_replay_config(
        self, 
        episode: StruggleEpisode, 
        bucket: StruggleBucket
    ) -> Dict[str, Any]:
        """Generate replay configuration for counterfactual analysis."""
        base_knobs = episode.metrics.knob_vector.copy()
        
        # Generate alternative knob configurations based on bucket type
        alternative_knobs = self._suggest_knob_alternatives(bucket, base_knobs)
        
        return {
            "episode_id": episode.episode_id,
            "struggle_bucket": bucket.value,
            "regret_mass": episode.regret_mass,
            "original_knobs": base_knobs,
            "alternative_knobs": alternative_knobs,
            "replay_conditions": {
                "with_hints": True,
                "without_hints": True,
                "modified_theta": True
            },
            "expected_improvements": self._predict_replay_improvements(bucket)
        }
    
    def _suggest_knob_alternatives(
        self, 
        bucket: StruggleBucket, 
        base_knobs: Dict[str, float]
    ) -> List[Dict[str, float]]:
        """Suggest alternative knob configurations based on struggle bucket."""
        alternatives = []
        
        # Default knob modifications per bucket type
        modifications = {
            StruggleBucket.DOMINANCE_NEAR_MISS: {"expand_budget": 1.2, "voi_tau": 1.1},
            StruggleBucket.RANK_INSTABILITY: {"puct_c": 0.8, "tt_size": 1.5},
            StruggleBucket.FORCED_EXPAND_OVERHEAD: {"expand_budget": 0.8, "beam": 1.2},
            StruggleBucket.CALIBRATION_DRIFT: {"voi_tau": 1.2},
            StruggleBucket.DECOY_CONFUSION: {"beam": 1.3, "expand_budget": 1.1},
            StruggleBucket.ORACLE_RELIANCE: {"voi_tau": 0.9, "expand_budget": 0.9},
            StruggleBucket.ORACLE_FAILURE: {"expand_budget": 1.1, "tt_size": 1.2},
            StruggleBucket.HINT_DEPENDENCY: {"puct_c": 1.1, "voi_tau": 0.9},
            StruggleBucket.PSI_RESILIENCE: {"beam": 1.2, "expand_budget": 1.3}
        }
        
        mods = modifications.get(bucket, {})
        for i, (knob, factor) in enumerate(mods.items()):
            alt_knobs = base_knobs.copy()
            if knob in alt_knobs:
                alt_knobs[knob] *= factor
                alternatives.append(alt_knobs)
        
        return alternatives
    
    def _predict_replay_improvements(self, bucket: StruggleBucket) -> Dict[str, str]:
        """Predict expected improvements from replay."""
        improvements = {
            StruggleBucket.DOMINANCE_NEAR_MISS: "Reduced dominance violations",
            StruggleBucket.RANK_INSTABILITY: "More stable rankings",
            StruggleBucket.FORCED_EXPAND_OVERHEAD: "Lower expand overhead",
            StruggleBucket.CALIBRATION_DRIFT: "Better calibration stability",
            StruggleBucket.DECOY_CONFUSION: "Improved decoy detection",
            StruggleBucket.ORACLE_RELIANCE: "Reduced oracle dependency",
            StruggleBucket.ORACLE_FAILURE: "Higher oracle success rate",
            StruggleBucket.HINT_DEPENDENCY: "More robust hint integration",
            StruggleBucket.PSI_RESILIENCE: "Faster disruption recovery"
        }
        
        return {"primary": improvements.get(bucket, "General improvement")}
    
    def export_report(self, output_path: Path) -> Dict[str, Any]:
        """
        Export comprehensive struggle audit report.
        
        Args:
            output_path: Path to save the report JSON
            
        Returns:
            Report summary
        """
        report = {
            "audit_metadata": {
                "timestamp": self.audit_timestamp,
                "auditor_version": "v1.0",
                "total_episodes": len(self.episodes),
                "trace_directories": [str(d) for d in self.trace_dirs],
                "thresholds": self.thresholds
            },
            "bucket_reports": {
                bucket.value: {
                    "episode_count": report.episode_count,
                    "total_regret_mass": report.total_regret_mass,
                    "avg_regret_mass": report.avg_regret_mass,
                    "bucket_share": report.bucket_share,
                    "trend_direction": report.trend_direction,
                    "top_episodes": report.top_episodes,
                    "recommended_actions": report.recommended_actions
                }
                for bucket, report in self.bucket_reports.items()
            },
            "top_regret_episodes": [
                {
                    "episode_id": episode.episode_id,
                    "regret_mass": episode.regret_mass,
                    "struggle_buckets": [b.value for b in episode.bucket_assignments],
                    "metrics": episode.metrics.to_dict()
                }
                for episode in sorted(self.episodes.values(), 
                                    key=lambda e: e.regret_mass, reverse=True)[:20]
            ],
            "counterfactual_replays": self.generate_counterfactual_replays()
        }
        
        # Save report
        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        # Generate summary
        summary = {
            "total_episodes": len(self.episodes),
            "struggling_buckets": len(self.bucket_reports),
            "highest_regret_bucket": max(self.bucket_reports.keys(), 
                                       key=lambda b: self.bucket_reports[b].total_regret_mass).value
            if self.bucket_reports else None,
            "report_saved": str(output_path)
        }
        
        return summary


def create_nightly_struggle_audit(
    artifacts_dir: Path = Path("artifacts/reports"),
    trace_dirs: Optional[List[Path]] = None
) -> Dict[str, Any]:
    """
    Create nightly struggle audit artifact per TODO.md.
    
    Args:
        artifacts_dir: Directory to save reports
        trace_dirs: Directories containing trace files
        
    Returns:
        Audit summary
    """
    if trace_dirs is None:
        # Default trace directories
        trace_dirs = [
            Path("artifacts/traces"),
            Path("artifacts/crm_logs"), 
            Path("artifacts/safety_logs")
        ]
    
    # Create auditor
    auditor = StruggleAuditor(trace_dirs)
    
    # Aggregate traces
    agg_stats = auditor.aggregate_traces()
    
    # Compute reports
    bucket_reports = auditor.compute_bucket_reports()
    
    # Export report
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    report_path = artifacts_dir / f"struggle_audit_{int(time.time())}.json"
    summary = auditor.export_report(report_path)
    
    # Create failure gallery (top-K episodes with deep-link replays)
    gallery_path = artifacts_dir / f"failure_gallery_{int(time.time())}.json"
    failure_gallery = {
        "metadata": {
            "created_at": time.time(),
            "total_episodes": len(auditor.episodes),
            "gallery_size": min(20, len(auditor.episodes))
        },
        "episodes": [
            {
                "episode_id": episode.episode_id,
                "regret_mass": episode.regret_mass,
                "struggle_buckets": [b.value for b in episode.bucket_assignments],
                "replay_url": f"http://localhost:8000/replay/{episode.episode_id}",
                "trace_summary": {
                    "total_steps": episode.metrics.total_steps,
                    "failure_occurred": episode.metrics.failure_occurred,
                    "budget_exceeded": episode.metrics.budget_exceeded
                }
            }
            for episode in sorted(auditor.episodes.values(), 
                                key=lambda e: e.regret_mass, reverse=True)[:20]
        ]
    }
    
    with open(gallery_path, 'w') as f:
        json.dump(failure_gallery, f, indent=2, default=str)
    
    return {
        **summary,
        "aggregation_stats": agg_stats,
        "failure_gallery": str(gallery_path),
        "bucket_count": len(bucket_reports)
    }


if __name__ == "__main__":
    # Test struggle auditor
    print("Struggle Auditor v1 Test")
    
    # Create test trace directories
    test_traces = [Path("test_traces")]
    
    try:
        # Run nightly audit
        result = create_nightly_struggle_audit(
            artifacts_dir=Path("test_artifacts"),
            trace_dirs=test_traces
        )
        
        print(f"Audit completed: {result}")
        
    except Exception as e:
        print(f"Audit failed: {e}")
    
    print("Struggle Auditor v1 initialized!")