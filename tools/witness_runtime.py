#!/usr/bin/env python3
"""
Runtime Witness Capture System

Tracks actual execution behavior to provide complete provenance alongside static XBOM:
- Import hooks for module loading with file paths and hashes
- File system monitoring for dataset access
- Environment state capture
- Execution metadata tracking
- Performance-conscious implementation for production use
"""

import sys
import os
import hashlib
import json
import time
import socket
import threading
import importlib.util
from pathlib import Path
from typing import Dict, List, Any, Optional, Set, Tuple
from contextlib import contextmanager
from functools import wraps
import traceback
import psutil
import platform


class ImportTracker:
    """Tracks all module imports with file paths and content hashes."""
    
    def __init__(self):
        self.imports = {}
        self.original_import = __import__
        self.lock = threading.Lock()
        
    def enable(self):
        """Install import hook."""
        if not hasattr(__builtins__, '__import__'):
            __builtins__['__import__'] = self._tracked_import
        else:
            __builtins__.__import__ = self._tracked_import
            
    def disable(self):
        """Restore original import."""
        if not hasattr(__builtins__, '__import__'):
            __builtins__['__import__'] = self.original_import
        else:
            __builtins__.__import__ = self.original_import
    
    def _tracked_import(self, name, globals=None, locals=None, fromlist=(), level=0):
        """Import hook that tracks module loading."""
        module = self.original_import(name, globals, locals, fromlist, level)
        
        # Track the module
        with self.lock:
            self._record_module(name, module)
            
            # Also track fromlist items for 'from x import y'
            if fromlist:
                for item in fromlist:
                    full_name = f"{name}.{item}" if name != item else item
                    if hasattr(module, item):
                        attr = getattr(module, item)
                        if hasattr(attr, '__module__'):
                            self._record_module(full_name, attr)
        
        return module
    
    def _record_module(self, name: str, module):
        """Record module information."""
        try:
            if hasattr(module, '__file__') and module.__file__:
                file_path = Path(module.__file__).resolve()
                if file_path.exists():
                    # Calculate file hash
                    file_hash = self._calculate_file_hash(file_path)
                    
                    self.imports[name] = {
                        'file_path': str(file_path),
                        'file_hash': file_hash,
                        'timestamp': time.time(),
                        'size_bytes': file_path.stat().st_size,
                        'modified_time': file_path.stat().st_mtime
                    }
        except Exception as e:
            # Don't let tracking errors break imports
            self.imports[name] = {
                'error': str(e),
                'timestamp': time.time()
            }
    
    def _calculate_file_hash(self, file_path: Path) -> str:
        """Calculate SHA256 hash of file."""
        hasher = hashlib.sha256()
        try:
            with open(file_path, 'rb') as f:
                for chunk in iter(lambda: f.read(8192), b""):
                    hasher.update(chunk)
            return hasher.hexdigest()
        except Exception:
            return "hash_error"


class FileAccessTracker:
    """Tracks file system access for dataset loading."""
    
    def __init__(self):
        self.accesses = {}
        self.original_open = open
        self.lock = threading.Lock()
        self.tracked_extensions = {'.csv', '.json', '.txt', '.pkl', '.npy', '.npz', 
                                 '.h5', '.hdf5', '.parquet', '.tsv', '.xlsx', '.xml'}
        
    def enable(self):
        """Install file access hook."""
        import builtins
        builtins.open = self._tracked_open
        
    def disable(self):
        """Restore original open."""
        import builtins
        builtins.open = self.original_open
    
    def _tracked_open(self, file, mode='r', *args, **kwargs):
        """Open hook that tracks file access."""
        result = self.original_open(file, mode, *args, **kwargs)
        
        # Track if it's a data file being read
        try:
            if 'r' in mode and isinstance(file, (str, Path)):
                file_path = Path(file).resolve()
                if file_path.suffix.lower() in self.tracked_extensions:
                    with self.lock:
                        self._record_access(file_path, mode)
        except Exception:
            # Don't let tracking errors break file operations
            pass
            
        return result
    
    def _record_access(self, file_path: Path, mode: str):
        """Record file access information."""
        try:
            if file_path.exists():
                file_hash = self._calculate_file_hash(file_path)
                
                access_key = str(file_path)
                if access_key not in self.accesses:
                    self.accesses[access_key] = {
                        'file_path': str(file_path),
                        'file_hash': file_hash,
                        'size_bytes': file_path.stat().st_size,
                        'modified_time': file_path.stat().st_mtime,
                        'first_access': time.time(),
                        'access_count': 0,
                        'modes': set()
                    }
                
                self.accesses[access_key]['access_count'] += 1
                self.accesses[access_key]['modes'].add(mode)
                self.accesses[access_key]['last_access'] = time.time()
                
        except Exception as e:
            # Record error but don't fail
            self.accesses[str(file_path)] = {
                'error': str(e),
                'timestamp': time.time()
            }
    
    def _calculate_file_hash(self, file_path: Path) -> str:
        """Calculate SHA256 hash of file."""
        hasher = hashlib.sha256()
        try:
            with self.original_open(file_path, 'rb') as f:
                for chunk in iter(lambda: f.read(8192), b""):
                    hasher.update(chunk)
            return hasher.hexdigest()
        except Exception:
            return "hash_error"


class EnvironmentCapture:
    """Captures environment state and system information."""
    
    @staticmethod
    def capture() -> Dict[str, Any]:
        """Capture comprehensive environment state."""
        env_data = {
            'timestamp': time.time(),
            'hostname': socket.gethostname(),
            'platform': {
                'system': platform.system(),
                'release': platform.release(),
                'version': platform.version(),
                'machine': platform.machine(),
                'processor': platform.processor(),
                'python_version': platform.python_version(),
                'python_implementation': platform.python_implementation()
            },
            'process': {
                'pid': os.getpid(),
                'cwd': os.getcwd(),
                'command_line': sys.argv,
                'executable': sys.executable
            },
            'environment_variables': {},
            'python_path': sys.path.copy(),
            'loaded_modules': list(sys.modules.keys()),
            'system_resources': {}
        }
        
        # Capture relevant environment variables
        env_vars_of_interest = [
            'PYTHONPATH', 'CUDA_VISIBLE_DEVICES', 'CUDA_DEVICE_ORDER',
            'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
            'PYTORCH_CUDA_ALLOC_CONF', 'TF_CPP_MIN_LOG_LEVEL',
            'WANDB_PROJECT', 'WANDB_ENTITY', 'LOGOS_SEED', 'LOGOS_BUDGET'
        ]
        
        for var in env_vars_of_interest:
            if var in os.environ:
                env_data['environment_variables'][var] = os.environ[var]
        
        # Capture system resources
        try:
            import psutil
            env_data['system_resources'] = {
                'cpu_count': psutil.cpu_count(),
                'cpu_count_logical': psutil.cpu_count(logical=True),
                'memory_total': psutil.virtual_memory().total,
                'memory_available': psutil.virtual_memory().available,
                'disk_usage': {
                    'total': psutil.disk_usage('/').total,
                    'free': psutil.disk_usage('/').free
                }
            }
        except ImportError:
            pass
            
        # Capture CUDA information if available
        try:
            import torch
            if torch.cuda.is_available():
                env_data['cuda'] = {
                    'version': torch.version.cuda,
                    'device_count': torch.cuda.device_count(),
                    'current_device': torch.cuda.current_device(),
                    'devices': [
                        {
                            'name': torch.cuda.get_device_name(i),
                            'memory_total': torch.cuda.get_device_properties(i).total_memory,
                            'major': torch.cuda.get_device_properties(i).major,
                            'minor': torch.cuda.get_device_properties(i).minor
                        }
                        for i in range(torch.cuda.device_count())
                    ]
                }
        except ImportError:
            pass
            
        return env_data


class RuntimeWitness:
    """Main runtime witness capture system."""
    
    def __init__(self, output_dir: str = "artifacts/witnesses"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.import_tracker = ImportTracker()
        self.file_tracker = FileAccessTracker()
        self.start_time = None
        self.end_time = None
        self.run_id = None
        
    def start_capture(self, run_id: Optional[str] = None) -> str:
        """Start runtime witness capture."""
        if run_id is None:
            run_id = f"run_{int(time.time())}_{os.getpid()}"
        
        self.run_id = run_id
        self.start_time = time.time()
        
        # Enable tracking
        self.import_tracker.enable()
        self.file_tracker.enable()
        
        return run_id
    
    def stop_capture(self) -> Dict[str, str]:
        """Stop capture and write witness files."""
        self.end_time = time.time()
        
        # Disable tracking
        self.import_tracker.disable()
        self.file_tracker.disable()
        
        # Generate witness files
        witness_files = self._write_witnesses()
        
        return witness_files
    
    def _write_witnesses(self) -> Dict[str, str]:
        """Write all witness files."""
        if not self.run_id:
            raise RuntimeError("Must call start_capture first")
        
        timestamp = int(time.time())
        base_name = f"{self.run_id}.{timestamp}"
        
        # Write individual witness files
        files = {}
        
        # 1. Imports loaded
        imports_file = self.output_dir / f"{base_name}.imports_loaded.json"
        with open(imports_file, 'w') as f:
            # Convert sets to lists for JSON serialization
            imports_data = {}
            for name, data in self.import_tracker.imports.items():
                if 'modes' in data:
                    data = data.copy()
                    data['modes'] = list(data['modes'])
                imports_data[name] = data
            json.dump(imports_data, f, indent=2, default=str)
        files['imports_loaded'] = str(imports_file)
        
        # 2. Datasets loaded
        datasets_file = self.output_dir / f"{base_name}.datasets_loaded.json"
        with open(datasets_file, 'w') as f:
            # Convert sets to lists for JSON serialization
            datasets_data = {}
            for path, data in self.file_tracker.accesses.items():
                if 'modes' in data:
                    data = data.copy()
                    data['modes'] = list(data['modes'])
                datasets_data[path] = data
            json.dump(datasets_data, f, indent=2, default=str)
        files['datasets_loaded'] = str(datasets_file)
        
        # 3. Environment
        env_file = self.output_dir / f"{base_name}.env.json"
        env_data = EnvironmentCapture.capture()
        with open(env_file, 'w') as f:
            json.dump(env_data, f, indent=2, default=str)
        files['env'] = str(env_file)
        
        # 4. Run metadata
        run_file = self.output_dir / f"{base_name}.run.json"
        run_data = {
            'run_id': self.run_id,
            'start_time': self.start_time,
            'end_time': self.end_time,
            'duration_seconds': self.end_time - self.start_time if self.end_time and self.start_time else None,
            'entrypoint': sys.argv[0] if sys.argv else None,
            'arguments': sys.argv[1:] if len(sys.argv) > 1 else [],
            'working_directory': os.getcwd(),
            'python_executable': sys.executable,
            'witness_files': {
                'imports': str(imports_file.name),
                'datasets': str(datasets_file.name), 
                'env': str(env_file.name),
                'run': str(run_file.name)
            }
        }
        
        with open(run_file, 'w') as f:
            json.dump(run_data, f, indent=2, default=str)
        files['run'] = str(run_file)
        
        return files


# Decorator interface
def witness_runtime(run_id: Optional[str] = None, output_dir: str = "artifacts/witnesses"):
    """Decorator to capture runtime witnesses for a function."""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            witness = RuntimeWitness(output_dir)
            actual_run_id = witness.start_capture(run_id)
            
            try:
                result = func(*args, **kwargs)
                return result
            finally:
                witness_files = witness.stop_capture()
                print(f"Runtime witnesses captured for {actual_run_id}:")
                for witness_type, file_path in witness_files.items():
                    print(f"  {witness_type}: {file_path}")
        
        return wrapper
    return decorator


# Context manager interface
@contextmanager
def capture_runtime_witnesses(run_id: Optional[str] = None, output_dir: str = "artifacts/witnesses"):
    """Context manager to capture runtime witnesses."""
    witness = RuntimeWitness(output_dir)
    actual_run_id = witness.start_capture(run_id)
    
    try:
        yield actual_run_id
    finally:
        witness_files = witness.stop_capture()
        print(f"Runtime witnesses captured for {actual_run_id}:")
        for witness_type, file_path in witness_files.items():
            print(f"  {witness_type}: {file_path}")


if __name__ == "__main__":
    # Demo usage
    @witness_runtime("demo_run")
    def demo_function():
        import json
        import numpy as np
        
        # Simulate some data loading
        data = [1, 2, 3, 4, 5]
        
        # Simulate file access
        with open("/tmp/demo_data.txt", "w") as f:
            f.write("demo data")
        
        with open("/tmp/demo_data.txt", "r") as f:
            content = f.read()
        
        return {"result": "success", "data_length": len(data)}
    
    print("Running demo with runtime witness capture...")
    result = demo_function()
    print(f"Demo result: {result}")