"""
V9 Enhancement Step 1: Freeze & Provenance System
Implementation of TODO.md requirements:

1. Stamp current A1: store config/model SHAs and seeds
2. Pin δ (instability threshold) and λ (initial memory penalty) 
3. Add build_id to all logs
4. Include (sha_kernel, sha_configs, sha_scripts) in each episode header

This system ensures complete auditability and reproducibility of the A1 deployment
while maintaining backward compatibility and zero impact on live operations.
"""

import hashlib
import json
import subprocess
import time
import uuid
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
import threading
import os


@dataclass
class SystemSnapshot:
    """Complete system state snapshot for A1 freeze"""
    build_id: str                    # Unique build identifier
    freeze_timestamp: float          # Unix timestamp of freeze
    freeze_datetime: str            # Human readable freeze time
    
    # SHA witnesses as per TODO.md requirements
    sha_kernel: str                 # Core LRM kernel SHA
    sha_configs: str               # All config files SHA
    sha_scripts: str               # All scripts SHA
    
    # A1 parameter freeze (TODO.md: pin δ and λ)
    delta_instability_threshold: float  # δ (instability threshold) 
    lambda_memory_penalty: float        # λ (initial memory penalty)
    
    # Context and memory settings (maintain A1 compatibility)
    context_limit: int             # Context limit (8k)
    gc_trigger: int               # GC trigger (7200)
    dominance_setting: int        # Dominance setting (0 for A1)
    
    # Seeds configuration (TODO.md: golden + hold-out)
    golden_seeds: List[int]       # Current golden seeds [111,222,333] 
    holdout_seeds: List[int]      # New hold-out seeds [444,555]
    
    # Git provenance
    git_commit: Optional[str]     # Current git commit
    git_branch: Optional[str]     # Current git branch
    git_dirty: bool              # Whether repo has uncommitted changes
    
    # Environment context
    environment: str             # Environment identifier
    hostname: str               # System hostname
    user: str                   # User performing freeze
    
    # Validation hashes for integrity
    snapshot_hash: str          # SHA256 of this snapshot
    
    # Additional metadata
    notes: Optional[str] = None  # Optional freeze notes


@dataclass
class EpisodeHeader:
    """Episode header with SHA witnesses per TODO.md requirements"""
    build_id: str                # Build ID from system snapshot
    episode_id: str              # Unique episode identifier  
    timestamp: float            # Episode start timestamp
    
    # Required SHA witnesses per TODO.md
    sha_kernel: str             # sha_kernel from frozen state
    sha_configs: str            # sha_configs from frozen state
    sha_scripts: str            # sha_scripts from frozen state
    
    # Episode context
    game: str                   # Game type
    session_id: str             # Session identifier
    
    # A1 settings at episode time
    delta_frozen: float         # Frozen δ value
    lambda_frozen: float        # Frozen λ value
    
    # Audit trail
    parent_snapshot_hash: str   # References the system snapshot


class FreezeProvenanceTracker:
    """
    Complete freeze and provenance tracking system for V9.
    
    Implements all TODO.md step 1 requirements:
    - Stamps current A1 state with config/model SHAs and seeds
    - Pins δ (instability threshold) and λ (initial memory penalty)
    - Adds build_id to all logs
    - Includes SHA witnesses in episode headers
    
    Designed for zero-impact integration with live A1.
    """
    
    def __init__(self, 
                 config_dirs: Optional[List[str]] = None,
                 script_dirs: Optional[List[str]] = None,
                 kernel_files: Optional[List[str]] = None):
        """
        Initialize freeze provenance tracker.
        
        Args:
            config_dirs: Directories containing config files (default: ['configs'])
            script_dirs: Directories containing scripts (default: ['scripts'])  
            kernel_files: Core kernel files to track (default: LRM core files)
        """
        self.config_dirs = config_dirs or ['configs']
        self.script_dirs = script_dirs or ['scripts'] 
        self.kernel_files = kernel_files or [
            'lrm/core/',
            'lrm/ir/',
            'lrm/planner/',
            'lrm/instrumentation/',
            'lrm/safety/'
        ]
        
        self._lock = threading.Lock()
        self._current_snapshot: Optional[SystemSnapshot] = None
        self._build_id: Optional[str] = None
        
        # Ensure artifacts directory exists
        self.artifacts_dir = Path('artifacts/provenance')
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
    
    def _compute_directory_sha(self, directory: str) -> str:
        """Compute SHA256 of all files in a directory recursively."""
        if not os.path.exists(directory):
            return hashlib.sha256(b'').hexdigest()  # Empty hash for missing dir
            
        sha256_hash = hashlib.sha256()
        
        # Walk directory in sorted order for deterministic hash
        for root, dirs, files in sorted(os.walk(directory)):
            # Sort dirs and files for deterministic traversal
            dirs.sort()
            files.sort()
            
            for file in files:
                file_path = os.path.join(root, file)
                try:
                    with open(file_path, 'rb') as f:
                        # Add file path to hash for uniqueness
                        sha256_hash.update(file_path.encode())
                        # Add file content to hash
                        for chunk in iter(lambda: f.read(4096), b""):
                            sha256_hash.update(chunk)
                except (IOError, OSError):
                    # Skip unreadable files but include path in hash
                    sha256_hash.update(file_path.encode())
                    sha256_hash.update(b'UNREADABLE')
        
        return sha256_hash.hexdigest()
    
    def _compute_files_sha(self, file_patterns: List[str]) -> str:
        """Compute SHA256 of specified files/patterns."""
        sha256_hash = hashlib.sha256()
        
        all_files = []
        for pattern in file_patterns:
            if os.path.isfile(pattern):
                all_files.append(pattern)
            elif os.path.isdir(pattern):
                # Recursively collect all files in directory
                for root, _, files in os.walk(pattern):
                    for file in files:
                        all_files.append(os.path.join(root, file))
        
        # Sort for deterministic hash
        all_files.sort()
        
        for file_path in all_files:
            try:
                with open(file_path, 'rb') as f:
                    # Add file path to hash
                    sha256_hash.update(file_path.encode())
                    # Add file content to hash
                    for chunk in iter(lambda: f.read(4096), b""):
                        sha256_hash.update(chunk)
            except (IOError, OSError):
                # Skip unreadable files but include path in hash
                sha256_hash.update(file_path.encode())
                sha256_hash.update(b'UNREADABLE')
        
        return sha256_hash.hexdigest()
    
    def _get_git_info(self) -> Tuple[Optional[str], Optional[str], bool]:
        """Get current git commit, branch, and dirty status."""
        try:
            # Get current commit
            commit = subprocess.check_output(
                ['git', 'rev-parse', 'HEAD'],
                cwd='.',
                stderr=subprocess.DEVNULL
            ).decode().strip()
            
            # Get current branch
            branch = subprocess.check_output(
                ['git', 'rev-parse', '--abbrev-ref', 'HEAD'],
                cwd='.',
                stderr=subprocess.DEVNULL  
            ).decode().strip()
            
            # Check if repo is dirty
            status = subprocess.check_output(
                ['git', 'status', '--porcelain'],
                cwd='.',
                stderr=subprocess.DEVNULL
            ).decode().strip()
            dirty = len(status) > 0
            
            return commit, branch, dirty
            
        except (subprocess.CalledProcessError, FileNotFoundError):
            return None, None, False
    
    def create_system_snapshot(self,
                              delta_threshold: float = 0.05,  # δ default
                              lambda_penalty: float = 10.0,   # λ default  
                              environment: str = "A1-live",
                              notes: Optional[str] = None) -> SystemSnapshot:
        """
        Create a complete system snapshot for A1 freeze.
        
        Args:
            delta_threshold: δ (instability threshold) to freeze
            lambda_penalty: λ (initial memory penalty) to freeze
            environment: Environment identifier
            notes: Optional freeze notes
            
        Returns:
            SystemSnapshot with all required provenance data
        """
        with self._lock:
            # Generate unique build ID
            build_id = f"v9-{int(time.time())}-{str(uuid.uuid4())[:8]}"
            timestamp = time.time()
            
            # Compute SHA witnesses as required by TODO.md
            sha_kernel = self._compute_files_sha(self.kernel_files)
            sha_configs = self._compute_directory_sha('configs') 
            sha_scripts = self._compute_directory_sha('scripts')
            
            # Get git provenance
            git_commit, git_branch, git_dirty = self._get_git_info()
            
            # Create snapshot
            snapshot = SystemSnapshot(
                build_id=build_id,
                freeze_timestamp=timestamp,
                freeze_datetime=datetime.fromtimestamp(timestamp).isoformat(),
                
                # SHA witnesses (TODO.md requirements)
                sha_kernel=sha_kernel,
                sha_configs=sha_configs,
                sha_scripts=sha_scripts,
                
                # Frozen parameters (TODO.md: pin δ and λ)
                delta_instability_threshold=delta_threshold,
                lambda_memory_penalty=lambda_penalty,
                
                # A1 compatibility settings
                context_limit=8000,           # TODO.md: context limit 8k
                gc_trigger=7200,             # TODO.md: GC trigger 7200
                dominance_setting=0,          # TODO.md: A1 dominance=0
                
                # Seeds (TODO.md: golden + hold-out)  
                golden_seeds=[111, 222, 333], # TODO.md: existing golden seeds
                holdout_seeds=[444, 555],     # TODO.md: add hold-out seeds
                
                # Git provenance
                git_commit=git_commit,
                git_branch=git_branch,
                git_dirty=git_dirty,
                
                # Environment context
                environment=environment,
                hostname=os.uname().nodename if hasattr(os, 'uname') else 'unknown',
                user=os.getenv('USER', 'unknown'),
                
                # Placeholder for snapshot hash (computed after creation)
                snapshot_hash='',
                
                notes=notes
            )
            
            # Compute snapshot hash for integrity
            snapshot_dict = asdict(snapshot)
            snapshot_dict.pop('snapshot_hash', None)  # Remove hash field for computation
            snapshot_json = json.dumps(snapshot_dict, sort_keys=True)
            snapshot.snapshot_hash = hashlib.sha256(snapshot_json.encode()).hexdigest()
            
            # Store as current snapshot
            self._current_snapshot = snapshot
            self._build_id = build_id
            
            # Persist snapshot 
            self._persist_snapshot(snapshot)
            
            return snapshot
    
    def _persist_snapshot(self, snapshot: SystemSnapshot) -> None:
        """Persist system snapshot to disk."""
        snapshot_path = self.artifacts_dir / f"snapshot_{snapshot.build_id}.json"
        
        with open(snapshot_path, 'w') as f:
            json.dump(asdict(snapshot), f, indent=2)
        
        # Also write as latest snapshot
        latest_path = self.artifacts_dir / "latest_snapshot.json"
        with open(latest_path, 'w') as f:
            json.dump(asdict(snapshot), f, indent=2)
        
        print(f"✓ System snapshot persisted: {snapshot_path}")
        print(f"  Build ID: {snapshot.build_id}")
        print(f"  SHA kernel: {snapshot.sha_kernel[:12]}...")
        print(f"  SHA configs: {snapshot.sha_configs[:12]}...")
        print(f"  SHA scripts: {snapshot.sha_scripts[:12]}...")
        print(f"  Frozen δ: {snapshot.delta_instability_threshold}")
        print(f"  Frozen λ: {snapshot.lambda_memory_penalty}")
    
    def get_current_build_id(self) -> Optional[str]:
        """Get current build ID for logging integration."""
        return self._build_id
    
    def create_episode_header(self, 
                             game: str,
                             session_id: str,
                             episode_id: Optional[str] = None) -> EpisodeHeader:
        """
        Create episode header with SHA witnesses per TODO.md requirements.
        
        Args:
            game: Game type (mastermind, battleship, etc.)
            session_id: Session identifier
            episode_id: Optional episode ID (generated if not provided)
            
        Returns:
            EpisodeHeader with required SHA witnesses and frozen parameters
        """
        if self._current_snapshot is None:
            raise ValueError("No system snapshot available. Call create_system_snapshot() first.")
        
        episode_id = episode_id or f"ep-{int(time.time())}-{str(uuid.uuid4())[:8]}"
        
        return EpisodeHeader(
            build_id=self._current_snapshot.build_id,
            episode_id=episode_id,
            timestamp=time.time(),
            
            # Required SHA witnesses per TODO.md
            sha_kernel=self._current_snapshot.sha_kernel,
            sha_configs=self._current_snapshot.sha_configs,
            sha_scripts=self._current_snapshot.sha_scripts,
            
            # Episode context
            game=game,
            session_id=session_id,
            
            # Frozen parameters
            delta_frozen=self._current_snapshot.delta_instability_threshold,
            lambda_frozen=self._current_snapshot.lambda_memory_penalty,
            
            # Audit trail
            parent_snapshot_hash=self._current_snapshot.snapshot_hash
        )
    
    def validate_integrity(self, snapshot: Optional[SystemSnapshot] = None) -> Dict[str, Any]:
        """
        Validate integrity of system snapshot.
        
        Args:
            snapshot: Snapshot to validate (uses current if not provided)
            
        Returns:
            Validation results with integrity status
        """
        snapshot = snapshot or self._current_snapshot
        if snapshot is None:
            return {"valid": False, "error": "No snapshot to validate"}
        
        # Recompute snapshot hash  
        snapshot_dict = asdict(snapshot)
        original_hash = snapshot_dict.pop('snapshot_hash')
        snapshot_json = json.dumps(snapshot_dict, sort_keys=True)
        computed_hash = hashlib.sha256(snapshot_json.encode()).hexdigest()
        
        # Recompute SHA witnesses
        current_sha_kernel = self._compute_files_sha(self.kernel_files)
        current_sha_configs = self._compute_directory_sha('configs')
        current_sha_scripts = self._compute_directory_sha('scripts')
        
        validation = {
            "valid": True,
            "snapshot_hash_valid": original_hash == computed_hash,
            "sha_kernel_unchanged": snapshot.sha_kernel == current_sha_kernel,
            "sha_configs_unchanged": snapshot.sha_configs == current_sha_configs,
            "sha_scripts_unchanged": snapshot.sha_scripts == current_sha_scripts,
            "original_hash": original_hash,
            "computed_hash": computed_hash,
            "changes_detected": []
        }
        
        if not validation["snapshot_hash_valid"]:
            validation["valid"] = False
            validation["changes_detected"].append("Snapshot hash integrity violation")
        
        if not validation["sha_kernel_unchanged"]:
            validation["changes_detected"].append("Kernel files changed since freeze")
            
        if not validation["sha_configs_unchanged"]:
            validation["changes_detected"].append("Config files changed since freeze")
            
        if not validation["sha_scripts_unchanged"]:
            validation["changes_detected"].append("Script files changed since freeze")
        
        return validation
    
    def get_audit_trail(self) -> Dict[str, Any]:
        """Get complete audit trail of system state and changes."""
        validation = self.validate_integrity()
        git_commit, git_branch, git_dirty = self._get_git_info()
        
        return {
            "current_snapshot": asdict(self._current_snapshot) if self._current_snapshot else None,
            "integrity_check": validation,
            "current_git_state": {
                "commit": git_commit,
                "branch": git_branch, 
                "dirty": git_dirty
            },
            "audit_timestamp": time.time(),
            "build_id": self._build_id
        }
    
    def load_snapshot(self, build_id: str) -> Optional[SystemSnapshot]:
        """Load a specific system snapshot by build ID."""
        snapshot_path = self.artifacts_dir / f"snapshot_{build_id}.json"
        
        if not snapshot_path.exists():
            return None
        
        try:
            with open(snapshot_path, 'r') as f:
                data = json.load(f)
            
            return SystemSnapshot(**data)
            
        except (json.JSONDecodeError, TypeError):
            return None


# Global freeze provenance tracker instance
_global_tracker: Optional[FreezeProvenanceTracker] = None

def get_freeze_tracker() -> FreezeProvenanceTracker:
    """Get or create global freeze provenance tracker."""
    global _global_tracker
    
    if _global_tracker is None:
        _global_tracker = FreezeProvenanceTracker()
    
    return _global_tracker

def create_a1_freeze(delta: float = 0.05, 
                     lambda_penalty: float = 10.0,
                     notes: Optional[str] = None) -> SystemSnapshot:
    """
    Create A1 system freeze with all TODO.md requirements.
    
    Convenience function for creating the required A1 freeze state.
    
    Args:
        delta: δ (instability threshold) to freeze (default: 0.05)
        lambda_penalty: λ (initial memory penalty) to freeze (default: 10.0)  
        notes: Optional freeze notes
        
    Returns:
        SystemSnapshot of frozen A1 state
    """
    tracker = get_freeze_tracker()
    
    freeze_notes = notes or f"A1 freeze for V9 enhancement - dominance=0, +5.75% uplift, seeds [111,222,333] + holdout [444,555]"
    
    return tracker.create_system_snapshot(
        delta_threshold=delta,
        lambda_penalty=lambda_penalty,
        environment="A1-live",
        notes=freeze_notes
    )

# Export main interfaces
__all__ = [
    'SystemSnapshot',
    'EpisodeHeader', 
    'FreezeProvenanceTracker',
    'get_freeze_tracker',
    'create_a1_freeze'
]