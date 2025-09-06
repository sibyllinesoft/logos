#!/usr/bin/env python3
"""
Production Episode Collector - Writes per-episode JSONL with signed xrun witnesses
Wire the clean staging system into prod via guarded, canary'd ingestion path with hard data contracts.
"""

import json
import hashlib
import time
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, List, Optional, Union
from dataclasses import dataclass, asdict
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

@dataclass
class EpisodeRecord:
    """Single episode record with required schema"""
    episode_id: str
    timestamp: float
    phi: float  # Decision parameter
    psi: float  # Context parameter  
    D: str      # Domain/family
    success: bool
    struggle_mass: float
    latency_ms: float
    sha_witness: str
    xrun_id: str
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

@dataclass 
class XRunWitness:
    """Signed xrun witness for provenance tracking"""
    xrun_id: str
    timestamp: float
    imports_loaded: Dict[str, str]  # module -> version/hash
    datasets_loaded: Dict[str, str]  # dataset -> SHA
    env: Dict[str, str]  # key environment variables
    run_config: Dict[str, Any]  # runtime configuration
    sha_witness: str
    
    def compute_witness(self) -> str:
        """Compute SHA256 witness hash"""
        witness_data = {
            'xrun_id': self.xrun_id,
            'timestamp': self.timestamp,
            'imports_loaded': self.imports_loaded,
            'datasets_loaded': self.datasets_loaded,
            'env': self.env,
            'run_config': self.run_config
        }
        witness_json = json.dumps(witness_data, sort_keys=True)
        return hashlib.sha256(witness_json.encode()).hexdigest()
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

class ProductionEpisodeCollector:
    """Production episode collector with write-once semantics and data contracts"""
    
    def __init__(self, artifacts_base: Path = Path("artifacts")):
        self.artifacts_base = Path(artifacts_base)
        self.live_episodes_path = self.artifacts_base / "live" / "episodes"
        self.witnesses_path = self.artifacts_base / "live" / "witnesses"
        
        # Ensure directories exist
        self.live_episodes_path.mkdir(parents=True, exist_ok=True)
        self.witnesses_path.mkdir(parents=True, exist_ok=True)
        
        # Track written episodes for write-once semantics
        self._written_episodes = set()
        
        logger.info(f"ProductionEpisodeCollector initialized")
        logger.info(f"Episodes path: {self.live_episodes_path}")
        logger.info(f"Witnesses path: {self.witnesses_path}")
    
    def create_xrun_witness(self, xrun_id: str, config: Dict[str, Any] = None) -> XRunWitness:
        """Create signed xrun witness for current execution context"""
        import importlib.util
        import pkg_resources
        
        # Collect loaded imports with versions
        imports_loaded = {}
        try:
            for dist in pkg_resources.working_set:
                imports_loaded[dist.key] = dist.version
        except Exception as e:
            logger.warning(f"Could not collect package versions: {e}")
        
        # Collect key environment variables
        env = {
            'PYTHON_VERSION': sys.version,
            'HOSTNAME': os.environ.get('HOSTNAME', 'unknown'),
            'USER': os.environ.get('USER', 'unknown'),
            'PWD': os.environ.get('PWD', 'unknown')
        }
        
        # Create witness
        witness = XRunWitness(
            xrun_id=xrun_id,
            timestamp=time.time(),
            imports_loaded=imports_loaded,
            datasets_loaded={},  # To be filled by caller
            env=env,
            run_config=config or {},
            sha_witness=""  # Will be computed
        )
        
        # Compute and set witness hash
        witness.sha_witness = witness.compute_witness()
        return witness
    
    def write_episode_record(self, record: EpisodeRecord, witness: XRunWitness) -> bool:
        """Write episode record with write-once semantics"""
        
        # Check write-once semantics
        episode_key = f"{record.episode_id}_{record.sha_witness}"
        if episode_key in self._written_episodes:
            logger.warning(f"Episode {episode_key} already written, skipping duplicate")
            return False
        
        # Write episode JSONL record
        timestamp_str = datetime.fromtimestamp(record.timestamp, tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
        episode_file = self.live_episodes_path / f"episodes_{timestamp_str}.jsonl"
        
        try:
            with open(episode_file, 'a') as f:
                f.write(json.dumps(record.to_dict()) + '\n')
            
            # Write witness file
            witness_file = self.witnesses_path / f"{witness.xrun_id}.json"
            with open(witness_file, 'w') as f:
                json.dump(witness.to_dict(), f, indent=2)
            
            # Mark as written
            self._written_episodes.add(episode_key)
            
            logger.info(f"Episode {record.episode_id} written successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to write episode {record.episode_id}: {e}")
            return False
    
    def collect_live_episode(self, episode_data: Dict[str, Any], xrun_id: str = None) -> bool:
        """Collect a single live episode with full provenance"""
        
        if xrun_id is None:
            xrun_id = f"xrun_{int(time.time())}_{hashlib.sha256(str(episode_data).encode()).hexdigest()[:8]}"
        
        # Create xrun witness
        witness = self.create_xrun_witness(xrun_id, episode_data.get('config', {}))
        
        # Create episode record
        try:
            record = EpisodeRecord(
                episode_id=episode_data['episode_id'],
                timestamp=time.time(),
                phi=episode_data['phi'],
                psi=episode_data['psi'], 
                D=episode_data['D'],
                success=episode_data['success'],
                struggle_mass=episode_data['struggle_mass'],
                latency_ms=episode_data['latency_ms'],
                sha_witness=witness.sha_witness,
                xrun_id=xrun_id
            )
        except KeyError as e:
            logger.error(f"Missing required field in episode data: {e}")
            return False
        
        return self.write_episode_record(record, witness)
    
    def get_episode_files(self) -> List[Path]:
        """Get all episode JSONL files"""
        return list(self.live_episodes_path.glob("episodes_*.jsonl"))
    
    def get_witness_files(self) -> List[Path]:
        """Get all witness JSON files"""  
        return list(self.witnesses_path.glob("*.json"))
    
    def read_episodes_since(self, since_timestamp: float) -> List[EpisodeRecord]:
        """Read episodes since given timestamp"""
        episodes = []
        
        for episode_file in self.get_episode_files():
            try:
                with open(episode_file, 'r') as f:
                    for line in f:
                        if line.strip():
                            episode_data = json.loads(line)
                            if episode_data['timestamp'] >= since_timestamp:
                                # Handle both nested and canonical flat formats
                                if 'slice' in episode_data:
                                    # Nested format: episode_data['slice']['phi']
                                    phi = episode_data['slice']['phi']
                                    psi = episode_data['slice']['psi']
                                    D = episode_data['slice']['D']
                                    success = episode_data['metrics']['success']
                                    struggle_mass = episode_data['metrics']['struggle_mass']
                                    latency_ms = episode_data['metrics']['latency_ms']
                                    sha_witness = episode_data['sha']
                                    xrun_id = episode_data['provenance']['xrun']
                                else:
                                    # Canonical flat format: episode_data['phi']
                                    phi = episode_data['phi']
                                    psi = episode_data['psi']
                                    D = episode_data['D']
                                    success = episode_data['success']
                                    struggle_mass = episode_data['struggle_mass']
                                    latency_ms = episode_data['latency_ms']
                                    sha_witness = episode_data['sha_witness']
                                    xrun_id = episode_data['xrun_id']
                                
                                # Map to EpisodeRecord format
                                mapped_episode = {
                                    'episode_id': episode_data['episode_id'],
                                    'timestamp': episode_data['timestamp'],
                                    'phi': phi,
                                    'psi': psi,
                                    'D': D,
                                    'success': success,
                                    'struggle_mass': struggle_mass,
                                    'latency_ms': latency_ms,
                                    'sha_witness': sha_witness,
                                    'xrun_id': xrun_id
                                }
                                episodes.append(EpisodeRecord(**mapped_episode))
            except Exception as e:
                logger.error(f"Error reading episode file {episode_file}: {e}")
        
        return sorted(episodes, key=lambda e: e.timestamp)
    
    def validate_data_freshness(self, max_age_minutes: int = 10) -> bool:
        """Validate data freshness - newest record age <= max_age_minutes"""
        episodes = self.read_episodes_since(0)  # Get all episodes
        
        if not episodes:
            logger.warning("No episodes found for freshness check")
            return False
        
        newest_episode = max(episodes, key=lambda e: e.timestamp)
        age_minutes = (time.time() - newest_episode.timestamp) / 60
        
        is_fresh = age_minutes <= max_age_minutes
        logger.info(f"Freshness check: newest episode is {age_minutes:.1f} minutes old (limit: {max_age_minutes})")
        
        return is_fresh
    
    def validate_slice_completeness(self, min_per_slice: int = 50) -> Dict[str, bool]:
        """Validate per-slice episode counts >= min_per_slice"""
        episodes = self.read_episodes_since(0)  # Get all episodes
        
        # Group by phi/psi/D slice
        slice_counts = {}
        for episode in episodes:
            slice_key = f"phi_{episode.phi}_psi_{episode.psi}_D_{episode.D}"
            slice_counts[slice_key] = slice_counts.get(slice_key, 0) + 1
        
        # Check completeness
        slice_completeness = {}
        for slice_key, count in slice_counts.items():
            is_complete = count >= min_per_slice
            slice_completeness[slice_key] = is_complete
            logger.info(f"Slice {slice_key}: {count} episodes (min: {min_per_slice}) - {'✓' if is_complete else '✗'}")
        
        return slice_completeness


def main():
    """Test/demo the production collector"""
    collector = ProductionEpisodeCollector()
    
    # Create sample episode data
    sample_episodes = [
        {
            'episode_id': f'test_ep_{i}',
            'phi': 0.20 if i % 2 == 0 else 0.15,
            'psi': 0.8 if i % 3 == 0 else 0.6,
            'D': 'arc' if i % 4 == 0 else 'toyworld',
            'success': i % 5 != 0,  # 80% success rate
            'struggle_mass': 0.3 + (i % 10) * 0.05,
            'latency_ms': 150 + (i % 20) * 10,
            'config': {'test_mode': True, 'seed': 1337}
        }
        for i in range(100)  # 100 sample episodes
    ]
    
    logger.info("Writing sample episodes...")
    for episode_data in sample_episodes:
        success = collector.collect_live_episode(episode_data)
        if not success:
            logger.error(f"Failed to collect episode {episode_data['episode_id']}")
    
    # Validate freshness and completeness
    logger.info("Validating data quality...")
    is_fresh = collector.validate_data_freshness(max_age_minutes=10)
    slice_completeness = collector.validate_slice_completeness(min_per_slice=10)  # Lower threshold for test
    
    logger.info(f"Data freshness: {'✓' if is_fresh else '✗'}")
    logger.info(f"Slice completeness: {sum(slice_completeness.values())} of {len(slice_completeness)} slices complete")
    
    return is_fresh and all(slice_completeness.values())


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)