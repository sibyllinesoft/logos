#!/usr/bin/env python3
"""
V10 Meta-Policy Dataset Builder
Constructs training dataset from V9 operational logs as per TODO.md

Features: {pressure stats, decision-instability proxy, φ, index type, summary width, 
          recent rank-flip rate, option family}
Labels: (collapse|expand|index) actually taken + outcomes {ΔU, dominance, ECE, ΔM}

Purpose: Train conservative policy maximizing E[ΔU] s.t. Pr[dominance>0] = 0
"""

import logging
import json
import pickle
from datetime import datetime, timedelta
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple, Any, Union
from pathlib import Path
import numpy as np
import pandas as pd
from collections import defaultdict, deque

import sys
sys.path.append(str(Path(__file__).parent.parent))

from simulator.telemetry_v2 import TelemetryCollector, EpisodeTelemetry
from simulator.variety_mixer import ParameterVector

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class MetaPolicyFeatures:
    """Feature vector for V10 meta-policy training"""
    # Pressure statistics
    memory_pressure: float  # 0-1 normalized
    memory_p95: float
    memory_trend_slope: float  # Change rate
    
    # Decision instability proxy
    recent_flip_rate: float  # Rank flips per episode
    decision_volatility: float  # Variance in CRM actions
    instability_score: float  # Composite measure
    
    # Parameter vector φ
    phi_components: List[float]  # From variety mixer
    phi_magnitude: float
    phi_diversity_index: float
    
    # Context characteristics
    index_type: str  # 'dense', 'sparse', 'mixed'
    summary_width: int  # Token count
    context_complexity: float  # Estimated complexity
    
    # Historical performance
    recent_delta_u: float  # Rolling mean
    recent_dominance_rate: float
    recent_ece: float
    recent_memory_delta: float
    
    # Option family context
    option_family: str  # Current option set identifier
    family_performance: float  # Historical performance
    
    def to_array(self) -> np.ndarray:
        """Convert to numpy array for ML training"""
        # Flatten phi components and combine with scalars
        scalars = [
            self.memory_pressure,
            self.memory_p95,
            self.memory_trend_slope,
            self.recent_flip_rate,
            self.decision_volatility,
            self.instability_score,
            self.phi_magnitude,
            self.phi_diversity_index,
            self.summary_width,
            self.context_complexity,
            self.recent_delta_u,
            self.recent_dominance_rate,
            self.recent_ece,
            self.recent_memory_delta,
            self.family_performance
        ]
        
        # Add phi components (padded/truncated to fixed size)
        phi_padded = (self.phi_components + [0.0] * 10)[:10]
        
        # One-hot encode categorical features
        index_type_onehot = [
            1.0 if self.index_type == 'dense' else 0.0,
            1.0 if self.index_type == 'sparse' else 0.0,
            1.0 if self.index_type == 'mixed' else 0.0
        ]
        
        # Combine all features
        return np.array(scalars + phi_padded + index_type_onehot)

@dataclass
class MetaPolicyOutcome:
    """Outcome vector for V10 meta-policy training"""
    action_taken: str  # 'collapse', 'expand', 'index'
    delta_utility: float
    dominance_events: int
    ece_value: float
    memory_delta: float  # Change in memory usage
    
    # Additional context
    episode_id: str
    timestamp: datetime
    successful: bool  # Whether action achieved intended effect

@dataclass 
class MetaPolicyTrainingExample:
    """Complete training example for meta-policy"""
    features: MetaPolicyFeatures
    outcome: MetaPolicyOutcome
    
    # Block information for block-aware cross-validation
    block_id: str
    user_id: Optional[str] = None
    session_id: Optional[str] = None

class MetaPolicyDatasetBuilder:
    """Builds training dataset from V9 operational telemetry"""
    
    def __init__(self, telemetry_collector: TelemetryCollector):
        self.telemetry = telemetry_collector
        
        # Feature extraction parameters
        self.lookback_hours = 24  # How far back to look for trends
        self.flip_window = 10  # Episodes to consider for flip rate
        
        # Caches for expensive computations
        self.pressure_stats_cache = {}
        self.phi_diversity_cache = {}
        
    def extract_training_data(self, 
                            start_date: datetime,
                            end_date: datetime,
                            min_examples_per_action: int = 100) -> List[MetaPolicyTrainingExample]:
        """Extract training examples from telemetry logs"""
        logger.info(f"Extracting training data from {start_date} to {end_date}")
        
        # Get all episodes in date range
        episodes = self.telemetry.get_episodes_in_range(start_date, end_date)
        logger.info(f"Found {len(episodes)} episodes")
        
        training_examples = []
        action_counts = defaultdict(int)
        
        for i, episode in enumerate(episodes):
            if i % 1000 == 0:
                logger.info(f"Processed {i}/{len(episodes)} episodes")
                
            # Extract features for this episode
            features = self._extract_features(episode, episodes[:i])
            if features is None:
                continue
                
            # Extract outcome
            outcome = self._extract_outcome(episode)
            if outcome is None:
                continue
                
            # Create training example
            example = MetaPolicyTrainingExample(
                features=features,
                outcome=outcome,
                block_id=self._get_block_id(episode),
                user_id=getattr(episode, 'user_id', None),
                session_id=getattr(episode, 'session_id', None)
            )
            
            training_examples.append(example)
            action_counts[outcome.action_taken] += 1
            
        # Check balance
        logger.info(f"Action distribution: {dict(action_counts)}")
        
        # Filter for minimum examples per action
        min_action_count = min(action_counts.values()) if action_counts else 0
        if min_action_count < min_examples_per_action:
            logger.warning(f"Insufficient examples: min={min_action_count} < {min_examples_per_action}")
            
        return training_examples
    
    def _extract_features(self, 
                         episode: EpisodeTelemetry, 
                         historical_episodes: List[EpisodeTelemetry]) -> Optional[MetaPolicyFeatures]:
        """Extract feature vector for given episode"""
        try:
            # Memory pressure statistics
            memory_pressure = self._calculate_memory_pressure(episode, historical_episodes)
            memory_p95 = getattr(episode, 'memory_p95', 0.0)
            memory_trend = self._calculate_memory_trend(historical_episodes)
            
            # Decision instability
            flip_rate = self._calculate_recent_flip_rate(historical_episodes)
            volatility = self._calculate_decision_volatility(historical_episodes)
            instability = self._calculate_instability_score(flip_rate, volatility)
            
            # Parameter vector φ
            phi_components = getattr(episode, 'phi_vector', [0.0])
            phi_magnitude = np.linalg.norm(phi_components)
            phi_diversity = self._calculate_phi_diversity(phi_components)
            
            # Context characteristics
            index_type = self._classify_index_type(episode)
            summary_width = getattr(episode, 'summary_width', 0)
            context_complexity = self._estimate_context_complexity(episode)
            
            # Historical performance
            recent_delta_u = self._calculate_recent_performance(historical_episodes, 'delta_utility')
            recent_dominance_rate = self._calculate_recent_dominance_rate(historical_episodes)
            recent_ece = self._calculate_recent_performance(historical_episodes, 'ece_value')
            recent_memory_delta = self._calculate_recent_performance(historical_episodes, 'memory_delta')
            
            # Option family
            option_family = getattr(episode, 'option_family', 'default')
            family_performance = self._calculate_family_performance(option_family, historical_episodes)
            
            return MetaPolicyFeatures(
                memory_pressure=memory_pressure,
                memory_p95=memory_p95,
                memory_trend_slope=memory_trend,
                recent_flip_rate=flip_rate,
                decision_volatility=volatility,
                instability_score=instability,
                phi_components=phi_components,
                phi_magnitude=phi_magnitude,
                phi_diversity_index=phi_diversity,
                index_type=index_type,
                summary_width=summary_width,
                context_complexity=context_complexity,
                recent_delta_u=recent_delta_u,
                recent_dominance_rate=recent_dominance_rate,
                recent_ece=recent_ece,
                recent_memory_delta=recent_memory_delta,
                option_family=option_family,
                family_performance=family_performance
            )
            
        except Exception as e:
            logger.error(f"Feature extraction failed: {e}")
            return None
    
    def _extract_outcome(self, episode: EpisodeTelemetry) -> Optional[MetaPolicyOutcome]:
        """Extract outcome vector for given episode"""
        try:
            action_taken = getattr(episode, 'crm_action', None)
            if action_taken not in ['collapse', 'expand', 'index']:
                return None
                
            return MetaPolicyOutcome(
                action_taken=action_taken,
                delta_utility=getattr(episode, 'delta_utility', 0.0),
                dominance_events=getattr(episode, 'dominance_events', 0),
                ece_value=getattr(episode, 'ece_value', 0.0),
                memory_delta=getattr(episode, 'memory_delta', 0.0),
                episode_id=episode.episode_id,
                timestamp=episode.timestamp,
                successful=getattr(episode, 'action_successful', True)
            )
            
        except Exception as e:
            logger.error(f"Outcome extraction failed: {e}")
            return None
    
    def _calculate_memory_pressure(self, 
                                 episode: EpisodeTelemetry,
                                 historical: List[EpisodeTelemetry]) -> float:
        """Calculate normalized memory pressure (0-1)"""
        current_memory = getattr(episode, 'memory_usage', 0)
        
        if not historical:
            return 0.5  # Neutral if no history
            
        # Get recent memory usage
        recent_memory = [getattr(ep, 'memory_usage', 0) for ep in historical[-50:]]
        recent_memory = [m for m in recent_memory if m > 0]
        
        if not recent_memory:
            return 0.5
            
        # Normalize against recent p95
        p95_memory = np.percentile(recent_memory, 95)
        if p95_memory == 0:
            return 0.5
            
        return min(current_memory / p95_memory, 1.0)
    
    def _calculate_memory_trend(self, historical: List[EpisodeTelemetry]) -> float:
        """Calculate memory usage trend slope"""
        if len(historical) < 10:
            return 0.0
            
        recent = historical[-20:]  # Last 20 episodes
        memory_values = [getattr(ep, 'memory_usage', 0) for ep in recent]
        
        if not any(m > 0 for m in memory_values):
            return 0.0
            
        # Simple linear regression
        x = np.arange(len(memory_values))
        y = np.array(memory_values)
        
        try:
            slope = np.polyfit(x, y, 1)[0]
            return float(slope)
        except:
            return 0.0
    
    def _calculate_recent_flip_rate(self, historical: List[EpisodeTelemetry]) -> float:
        """Calculate recent rank flip rate"""
        if len(historical) < self.flip_window:
            return 0.0
            
        recent = historical[-self.flip_window:]
        flip_count = sum(1 for ep in recent if getattr(ep, 'rank_flips', 0) > 0)
        
        return flip_count / len(recent)
    
    def _calculate_decision_volatility(self, historical: List[EpisodeTelemetry]) -> float:
        """Calculate volatility in CRM decisions"""
        if len(historical) < 10:
            return 0.0
            
        recent = historical[-20:]
        actions = [getattr(ep, 'crm_action', 'none') for ep in recent]
        
        # Map actions to numeric values
        action_map = {'collapse': 0, 'expand': 1, 'index': 2}
        numeric_actions = [action_map.get(a, 1) for a in actions]
        
        if len(set(numeric_actions)) == 1:
            return 0.0  # No volatility
            
        return float(np.var(numeric_actions))
    
    def _calculate_instability_score(self, flip_rate: float, volatility: float) -> float:
        """Calculate composite instability score"""
        # Weighted combination
        return 0.6 * flip_rate + 0.4 * (volatility / 2.0)  # Normalize volatility
    
    def _calculate_phi_diversity(self, phi_components: List[float]) -> float:
        """Calculate diversity index for φ vector"""
        if len(phi_components) <= 1:
            return 0.0
            
        # Use coefficient of variation as diversity measure
        if np.mean(phi_components) == 0:
            return 0.0
            
        cv = np.std(phi_components) / abs(np.mean(phi_components))
        return min(cv, 2.0)  # Cap at 2.0
    
    def _classify_index_type(self, episode: EpisodeTelemetry) -> str:
        """Classify index type based on episode characteristics"""
        # This would use actual index characteristics
        # For now, use simple heuristics
        
        index_density = getattr(episode, 'index_density', 0.5)
        
        if index_density < 0.3:
            return 'sparse'
        elif index_density > 0.7:
            return 'dense'
        else:
            return 'mixed'
    
    def _estimate_context_complexity(self, episode: EpisodeTelemetry) -> float:
        """Estimate complexity of context"""
        # Combine multiple complexity indicators
        context_length = getattr(episode, 'context_length', 0)
        unique_entities = getattr(episode, 'unique_entities', 0)
        nesting_depth = getattr(episode, 'nesting_depth', 1)
        
        # Normalize and combine
        length_score = min(context_length / 8000, 1.0)  # Normalize to p95
        entity_score = min(unique_entities / 100, 1.0)   # Reasonable max
        depth_score = min(nesting_depth / 10, 1.0)       # Max depth
        
        return (length_score + entity_score + depth_score) / 3.0
    
    def _calculate_recent_performance(self, 
                                    historical: List[EpisodeTelemetry],
                                    metric: str) -> float:
        """Calculate recent average for given metric"""
        if len(historical) < 5:
            return 0.0
            
        recent = historical[-20:]  # Last 20 episodes
        values = [getattr(ep, metric, 0.0) for ep in recent]
        values = [v for v in values if v is not None]
        
        return float(np.mean(values)) if values else 0.0
    
    def _calculate_recent_dominance_rate(self, historical: List[EpisodeTelemetry]) -> float:
        """Calculate recent dominance event rate"""
        if len(historical) < 10:
            return 0.0
            
        recent = historical[-50:]  # Larger window for rare events
        dominance_count = sum(1 for ep in recent if getattr(ep, 'dominance_events', 0) > 0)
        
        return dominance_count / len(recent)
    
    def _calculate_family_performance(self, 
                                    family: str,
                                    historical: List[EpisodeTelemetry]) -> float:
        """Calculate historical performance for option family"""
        family_episodes = [ep for ep in historical 
                         if getattr(ep, 'option_family', 'default') == family]
        
        if not family_episodes:
            return 0.0
            
        utilities = [getattr(ep, 'delta_utility', 0.0) for ep in family_episodes]
        return float(np.mean(utilities))
    
    def _get_block_id(self, episode: EpisodeTelemetry) -> str:
        """Generate block ID for block-aware validation"""
        # Use combination of date and user for blocking
        date_str = episode.timestamp.strftime("%Y-%m-%d")
        user_id = getattr(episode, 'user_id', 'unknown')
        return f"{date_str}_{user_id}"
    
    def save_dataset(self, 
                    examples: List[MetaPolicyTrainingExample],
                    output_path: Path):
        """Save training dataset in multiple formats"""
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save as pickle for Python
        with open(output_path / "training_examples.pkl", "wb") as f:
            pickle.dump(examples, f)
            
        # Save as JSON for interoperability
        json_data = []
        for example in examples:
            json_example = {
                "features": asdict(example.features),
                "outcome": asdict(example.outcome),
                "block_id": example.block_id,
                "user_id": example.user_id,
                "session_id": example.session_id
            }
            # Convert datetime to string
            json_example["outcome"]["timestamp"] = json_example["outcome"]["timestamp"].isoformat()
            json_data.append(json_example)
            
        with open(output_path / "training_examples.json", "w") as f:
            json.dump(json_data, f, indent=2)
        
        # Create feature matrix for ML libraries
        feature_matrix = np.array([ex.features.to_array() for ex in examples])
        np.save(output_path / "feature_matrix.npy", feature_matrix)
        
        # Create labels
        actions = [ex.outcome.action_taken for ex in examples]
        utilities = [ex.outcome.delta_utility for ex in examples]
        dominance = [ex.outcome.dominance_events for ex in examples]
        
        np.save(output_path / "action_labels.npy", actions)
        np.save(output_path / "utility_labels.npy", utilities)
        np.save(output_path / "dominance_labels.npy", dominance)
        
        # Save metadata
        metadata = {
            "total_examples": len(examples),
            "feature_dimension": feature_matrix.shape[1] if len(examples) > 0 else 0,
            "action_distribution": {
                action: sum(1 for ex in examples if ex.outcome.action_taken == action)
                for action in ['collapse', 'expand', 'index']
            },
            "date_range": {
                "start": min(ex.outcome.timestamp for ex in examples).isoformat(),
                "end": max(ex.outcome.timestamp for ex in examples).isoformat()
            } if examples else {},
            "blocks": len(set(ex.block_id for ex in examples)),
            "feature_names": self._get_feature_names()
        }
        
        with open(output_path / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)
            
        logger.info(f"Saved dataset with {len(examples)} examples to {output_path}")
    
    def _get_feature_names(self) -> List[str]:
        """Get ordered list of feature names"""
        scalar_names = [
            "memory_pressure", "memory_p95", "memory_trend_slope",
            "recent_flip_rate", "decision_volatility", "instability_score",
            "phi_magnitude", "phi_diversity_index",
            "summary_width", "context_complexity",
            "recent_delta_u", "recent_dominance_rate", "recent_ece", 
            "recent_memory_delta", "family_performance"
        ]
        
        phi_names = [f"phi_{i}" for i in range(10)]
        index_type_names = ["index_dense", "index_sparse", "index_mixed"]
        
        return scalar_names + phi_names + index_type_names

def main():
    """Build V10 meta-policy training dataset"""
    # Initialize components
    telemetry_collector = TelemetryCollector()
    builder = MetaPolicyDatasetBuilder(telemetry_collector)
    
    # Set date range for training data
    end_date = datetime.utcnow()
    start_date = end_date - timedelta(days=30)  # Last 30 days
    
    logger.info("Building V10 meta-policy training dataset")
    
    # Extract training examples
    examples = builder.extract_training_data(
        start_date=start_date,
        end_date=end_date,
        min_examples_per_action=50
    )
    
    # Save dataset
    output_path = Path("v10_training_data")
    builder.save_dataset(examples, output_path)
    
    logger.info("V10 meta-policy dataset construction complete")

if __name__ == "__main__":
    main()