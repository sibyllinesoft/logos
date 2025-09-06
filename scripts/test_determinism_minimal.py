#!/usr/bin/env python3
"""
Minimal determinism test script for policy enforcement validation.
This script is used by the determinism_check tripwire to verify reproducibility.
"""

import sys
import os
import random
import numpy as np
import hashlib
import json
import argparse
from pathlib import Path

# Fixed seed for deterministic behavior
SEED = 1337

def set_deterministic_environment():
    """Set up deterministic environment for reproducible results."""
    # Set Python random seed
    random.seed(SEED)
    
    # Set numpy random seed
    np.random.seed(SEED)
    
    # Set environment variables for determinism
    os.environ['PYTHONHASHSEED'] = '0'
    
    print(f"Deterministic environment initialized with SEED={SEED}")

def run_minimal_computation():
    """Run a minimal computation that should be deterministic."""
    # Simple mathematical operations
    data = np.random.randn(100, 10)
    
    # Matrix operations
    result = np.dot(data, data.T)
    
    # Statistical operations
    mean_val = np.mean(result)
    std_val = np.std(result)
    
    # Hash computation for verification
    result_bytes = result.tobytes()
    result_hash = hashlib.sha256(result_bytes).hexdigest()
    
    return {
        'mean': float(mean_val),
        'std': float(std_val),
        'hash': result_hash,
        'shape': result.shape
    }

def simulate_experiment_metrics():
    """Simulate experiment metrics that should be deterministic."""
    # Simulate success rate calculation
    trials = 1000
    successes = 0
    
    for i in range(trials):
        # Deterministic "experiment" based on seed
        outcome = np.random.random() > 0.25  # 75% success rate expected
        if outcome:
            successes += 1
    
    success_rate = successes / trials
    
    # Simulate accuracy measurement
    predictions = np.random.rand(500)
    targets = np.random.rand(500)
    accuracy = np.mean(np.abs(predictions - targets) < 0.1)
    
    # Simulate loss calculation
    loss = np.mean((predictions - targets) ** 2)
    
    return {
        'success_rate': success_rate,
        'accuracy': accuracy,
        'final_loss': loss
    }

def main():
    parser = argparse.ArgumentParser(description='Minimal determinism test')
    parser.add_argument('--quick', action='store_true', help='Run quick test')
    parser.add_argument('--seed', type=int, default=SEED, help='Random seed')
    args = parser.parse_args()
    
    # Override global seed if provided
    global SEED
    if args.seed != SEED:
        SEED = args.seed
    
    print("="*50)
    print("MINIMAL DETERMINISM TEST")
    print("="*50)
    
    # Set up deterministic environment
    set_deterministic_environment()
    
    # Run computation test
    print("Running minimal computation test...")
    comp_results = run_minimal_computation()
    print(f"Computation hash: {comp_results['hash'][:16]}...")
    print(f"Result shape: {comp_results['shape']}")
    print(f"Mean: {comp_results['mean']:.6f}")
    print(f"Std: {comp_results['std']:.6f}")
    
    # Run experiment metrics test
    print("\nRunning experiment metrics test...")
    metrics = simulate_experiment_metrics()
    
    # Output in format expected by policy enforcement
    print(f"success_rate: {metrics['success_rate']:.6f}")
    print(f"accuracy: {metrics['accuracy']:.6f}")  
    print(f"final_loss: {metrics['final_loss']:.8f}")
    
    # Additional verification output
    print(f"\nVerification hash: {comp_results['hash']}")
    print(f"Execution completed successfully")
    
    # Write results to file for verification
    results_file = Path("test_determinism_results.json")
    with open(results_file, 'w') as f:
        json.dump({
            'computation': comp_results,
            'metrics': metrics,
            'seed_used': SEED,
            'environment': {
                'python_hash_seed': os.environ.get('PYTHONHASHSEED'),
                'numpy_version': np.__version__
            }
        }, f, indent=2)
    
    print(f"Results written to {results_file}")
    
    return 0

if __name__ == '__main__':
    sys.exit(main())