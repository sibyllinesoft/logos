"""
V9 Enhancement Step 1: Episode Header Integration
Implementation of TODO.md requirement: Include (sha_kernel, sha_configs, sha_scripts) in each episode header

This module provides episode header stamping functionality that integrates with the 
freeze & provenance system to ensure all episodes have complete SHA witnesses.
"""

import json
import time
from dataclasses import dataclass, asdict
from typing import Dict, Any, Optional, List
from pathlib import Path
import threading

from .freeze_provenance import get_freeze_tracker, EpisodeHeader


class EpisodeHeaderManager:
    """
    Manages episode headers with SHA witnesses for V9 enhancement.
    
    Integrates with freeze provenance system to automatically stamp each episode
    with (sha_kernel, sha_configs, sha_scripts) as required by TODO.md.
    """
    
    def __init__(self, episode_log_path: str = "artifacts/episodes/episode_headers.jsonl"):
        self.episode_log_path = Path(episode_log_path)
        self._lock = threading.Lock()
        self._ensure_log_exists()
        
        print(f"EpisodeHeaderManager initialized")
        print(f"  Episode log: {self.episode_log_path.absolute()}")
        print(f"  SHA witness stamping: enabled")
    
    def _ensure_log_exists(self) -> None:
        """Ensure episode log directory and file exist."""
        self.episode_log_path.parent.mkdir(parents=True, exist_ok=True)
        
        if not self.episode_log_path.exists():
            with open(self.episode_log_path, 'w') as f:
                pass  # Create empty file
    
    def create_episode_header(self,
                             game: str,
                             session_id: str,
                             episode_id: Optional[str] = None,
                             additional_context: Optional[Dict[str, Any]] = None) -> EpisodeHeader:
        """
        Create episode header with SHA witnesses.
        
        Args:
            game: Game type (mastermind, battleship, etc.)
            session_id: Session identifier
            episode_id: Optional episode ID (generated if not provided)
            additional_context: Optional additional context for episode
            
        Returns:
            EpisodeHeader with complete SHA witnesses
        """
        try:
            tracker = get_freeze_tracker()
            header = tracker.create_episode_header(
                game=game,
                session_id=session_id, 
                episode_id=episode_id
            )
            
            # Log episode header for audit trail
            self._log_episode_header(header, additional_context)
            
            return header
            
        except Exception as e:
            # Fallback: create minimal header if freeze tracker unavailable
            print(f"Warning: Could not get SHA witnesses from freeze tracker: {e}")
            return self._create_fallback_header(game, session_id, episode_id)
    
    def _create_fallback_header(self,
                               game: str, 
                               session_id: str,
                               episode_id: Optional[str]) -> EpisodeHeader:
        """Create fallback header when freeze tracker is unavailable."""
        import uuid
        
        episode_id = episode_id or f"ep-{int(time.time())}-{str(uuid.uuid4())[:8]}"
        
        return EpisodeHeader(
            build_id="unknown",
            episode_id=episode_id,
            timestamp=time.time(),
            sha_kernel="unknown",
            sha_configs="unknown", 
            sha_scripts="unknown",
            game=game,
            session_id=session_id,
            delta_frozen=0.0,
            lambda_frozen=0.0,
            parent_snapshot_hash="unknown"
        )
    
    def _log_episode_header(self, 
                           header: EpisodeHeader,
                           additional_context: Optional[Dict[str, Any]] = None) -> None:
        """Log episode header to episode log file."""
        with self._lock:
            try:
                # Convert to log record
                log_record = {
                    **asdict(header),
                    "log_timestamp": time.time(),
                    "log_type": "episode_header"
                }
                
                # Add additional context if provided
                if additional_context:
                    log_record["additional_context"] = additional_context
                
                # Write to log
                json_line = json.dumps(log_record, separators=(',', ':'))
                
                with open(self.episode_log_path, 'a') as f:
                    f.write(json_line + '\n')
                    f.flush()
                    
            except Exception as e:
                print(f"Failed to log episode header: {e}")
    
    def get_episode_by_id(self, episode_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve episode header by episode ID."""
        if not self.episode_log_path.exists():
            return None
        
        try:
            with open(self.episode_log_path, 'r') as f:
                for line in f:
                    if line.strip():
                        record = json.loads(line)
                        if record.get('episode_id') == episode_id:
                            return record
        except (json.JSONDecodeError, IOError):
            pass
        
        return None
    
    def get_recent_episodes(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Get most recent episode headers."""
        if not self.episode_log_path.exists():
            return []
        
        episodes = []
        try:
            with open(self.episode_log_path, 'r') as f:
                for line in f:
                    if line.strip():
                        try:
                            record = json.loads(line)
                            episodes.append(record)
                        except json.JSONDecodeError:
                            continue
        except IOError:
            return []
        
        # Return most recent episodes first
        return sorted(episodes, key=lambda x: x.get('timestamp', 0), reverse=True)[:limit]
    
    def validate_episode_integrity(self, episode_id: str) -> Dict[str, Any]:
        """
        Validate episode header integrity against current system state.
        
        Args:
            episode_id: Episode ID to validate
            
        Returns:
            Validation results with integrity status
        """
        episode = self.get_episode_by_id(episode_id)
        if not episode:
            return {"valid": False, "error": "Episode not found"}
        
        try:
            # Get current system state
            tracker = get_freeze_tracker()
            current_audit = tracker.get_audit_trail()
            
            # Compare SHA witnesses
            validation = {
                "valid": True,
                "episode_id": episode_id,
                "episode_timestamp": episode.get('timestamp', 0),
                "sha_kernel_match": False,
                "sha_configs_match": False,
                "sha_scripts_match": False,
                "build_id": episode.get('build_id'),
                "changes_detected": []
            }
            
            if current_audit.get("current_snapshot"):
                current_snapshot = current_audit["current_snapshot"]
                
                validation["sha_kernel_match"] = (
                    episode.get('sha_kernel') == current_snapshot.get('sha_kernel')
                )
                validation["sha_configs_match"] = (
                    episode.get('sha_configs') == current_snapshot.get('sha_configs')
                )
                validation["sha_scripts_match"] = (
                    episode.get('sha_scripts') == current_snapshot.get('sha_scripts')
                )
                
                if not validation["sha_kernel_match"]:
                    validation["changes_detected"].append("Kernel files changed since episode")
                if not validation["sha_configs_match"]:
                    validation["changes_detected"].append("Config files changed since episode")
                if not validation["sha_scripts_match"]:
                    validation["changes_detected"].append("Script files changed since episode")
            
            # Overall validity
            validation["valid"] = (
                validation["sha_kernel_match"] and
                validation["sha_configs_match"] and
                validation["sha_scripts_match"]
            )
            
            return validation
            
        except Exception as e:
            return {"valid": False, "error": f"Validation failed: {e}"}
    
    def get_episode_statistics(self) -> Dict[str, Any]:
        """Get statistics about logged episodes."""
        if not self.episode_log_path.exists():
            return {"total_episodes": 0, "file_exists": False}
        
        stats = {
            "file_exists": True,
            "file_size_bytes": self.episode_log_path.stat().st_size,
            "total_episodes": 0,
            "games_by_type": {},
            "episodes_by_build_id": {},
            "unique_sha_kernels": set(),
            "unique_sha_configs": set(),
            "unique_sha_scripts": set()
        }
        
        try:
            with open(self.episode_log_path, 'r') as f:
                for line in f:
                    if line.strip():
                        try:
                            record = json.loads(line)
                            stats["total_episodes"] += 1
                            
                            # Count by game type
                            game = record.get("game", "unknown")
                            stats["games_by_type"][game] = stats["games_by_type"].get(game, 0) + 1
                            
                            # Count by build ID
                            build_id = record.get("build_id", "unknown")
                            stats["episodes_by_build_id"][build_id] = stats["episodes_by_build_id"].get(build_id, 0) + 1
                            
                            # Track unique SHA witnesses
                            if record.get("sha_kernel"):
                                stats["unique_sha_kernels"].add(record["sha_kernel"])
                            if record.get("sha_configs"):
                                stats["unique_sha_configs"].add(record["sha_configs"])
                            if record.get("sha_scripts"):
                                stats["unique_sha_scripts"].add(record["sha_scripts"])
                                
                        except json.JSONDecodeError:
                            pass
                            
        except Exception as e:
            stats["read_error"] = str(e)
        
        # Convert sets to counts for JSON serialization
        stats["unique_sha_kernels"] = len(stats["unique_sha_kernels"])
        stats["unique_sha_configs"] = len(stats["unique_sha_configs"])
        stats["unique_sha_scripts"] = len(stats["unique_sha_scripts"])
        
        return stats


# Global episode header manager instance
_global_header_manager: Optional[EpisodeHeaderManager] = None

def get_episode_manager() -> EpisodeHeaderManager:
    """Get or create global episode header manager."""
    global _global_header_manager
    
    if _global_header_manager is None:
        _global_header_manager = EpisodeHeaderManager()
    
    return _global_header_manager

def stamp_episode_header(game: str,
                        session_id: str,
                        episode_id: Optional[str] = None,
                        **additional_context) -> EpisodeHeader:
    """
    Convenience function to stamp episode header with SHA witnesses.
    
    Args:
        game: Game type (mastermind, battleship, etc.) 
        session_id: Session identifier
        episode_id: Optional episode ID (generated if not provided)
        **additional_context: Additional context for episode
        
    Returns:
        EpisodeHeader with complete SHA witnesses per TODO.md requirements
    """
    manager = get_episode_manager()
    return manager.create_episode_header(
        game=game,
        session_id=session_id,
        episode_id=episode_id,
        additional_context=additional_context if additional_context else None
    )

def validate_episode(episode_id: str) -> Dict[str, Any]:
    """
    Convenience function to validate episode integrity.
    
    Args:
        episode_id: Episode ID to validate
        
    Returns:
        Validation results with integrity status
    """
    manager = get_episode_manager()
    return manager.validate_episode_integrity(episode_id)

# Export main interfaces
__all__ = [
    'EpisodeHeaderManager',
    'get_episode_manager',
    'stamp_episode_header',
    'validate_episode'
]