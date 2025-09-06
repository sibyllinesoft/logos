#!/usr/bin/env python3
"""
Example ML Experiment - Comprehensive test case for XBOM scanner

This experiment demonstrates all the key patterns that should be captured
by the XBOM static analysis system:
- Multiple import types
- Dataset file operations  
- Config file loading
- Environment variable usage
- Seed declarations
- CLI argument parsing
"""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import yaml
import random


def load_config(config_path: str) -> Dict:
    """Load experiment configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def load_dataset(data_path: str) -> pd.DataFrame:
    """Load dataset from CSV file"""
    df = pd.read_csv(data_path)
    return df


def save_results(results: Dict, output_path: str):
    """Save experiment results to JSON file"""
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)


def set_random_seeds(seed: int):
    """Set all random seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


class SimpleNN(nn.Module):
    """Simple neural network for classification"""
    
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
            nn.Softmax(dim=1)
        )
    
    def forward(self, x):
        return self.layers(x)


def run_experiment(config: Dict, data_path: str, output_dir: str) -> Dict:
    """Run ML experiment with given configuration"""
    
    # Set seeds from config
    seed = config.get('seed', 42)
    set_random_seeds(seed)
    
    # Load data
    data = load_dataset(data_path)
    
    # Get environment-specific parameters
    batch_size = int(os.getenv('BATCH_SIZE', config.get('batch_size', 32)))
    learning_rate = float(os.getenv('LEARNING_RATE', config.get('learning_rate', 0.001)))
    
    # Prepare data
    X = data.drop('target', axis=1).values
    y = data['target'].values
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed
    )
    
    # Create model
    model = SimpleNN(
        input_dim=X.shape[1],
        hidden_dim=config.get('hidden_dim', 64),
        output_dim=len(np.unique(y))
    )
    
    # Training would go here...
    # For XBOM demo purposes, we'll just create dummy results
    
    results = {
        'experiment_config': config,
        'dataset_shape': data.shape,
        'train_accuracy': 0.85,
        'test_accuracy': 0.82,
        'model_params': sum(p.numel() for p in model.parameters()),
        'environment': {
            'batch_size': batch_size,
            'learning_rate': learning_rate,
            'cuda_available': torch.cuda.is_available()
        }
    }
    
    # Save results
    results_path = Path(output_dir) / 'results.json'
    save_results(results, str(results_path))
    
    return results


def main():
    """Main experiment entrypoint"""
    parser = argparse.ArgumentParser(description='ML Experiment for XBOM Testing')
    parser.add_argument('--config', type=str, required=True,
                       help='Path to experiment configuration file')
    parser.add_argument('--data', type=str, required=True,
                       help='Path to dataset CSV file')
    parser.add_argument('--output', type=str, default='./results',
                       help='Output directory for results')
    parser.add_argument('--seed', type=int, default=None,
                       help='Random seed override')
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Override seed if provided
    if args.seed is not None:
        config['seed'] = args.seed
    
    # Create output directory
    os.makedirs(args.output, exist_ok=True)
    
    # Run experiment
    results = run_experiment(config, args.data, args.output)
    
    print(f"Experiment completed successfully!")
    print(f"Results saved to: {args.output}")
    print(f"Test accuracy: {results['test_accuracy']:.3f}")


if __name__ == '__main__':
    main()