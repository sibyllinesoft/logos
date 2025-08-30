#!/usr/bin/env python3
"""
Mock LRM Training Script for Testing Pipeline

This is a simplified mock version for testing the training pipeline structure
without requiring a full PyTorch installation.

Usage:
    python scripts/train_lrm_mock.py --config configs/lrm_train.yaml
"""

import argparse
import json
import logging
import os
import random
import time
from pathlib import Path
from typing import Dict, Any, List

import yaml
import numpy as np

logger = logging.getLogger(__name__)


def load_split_ids(file_path: str) -> List[str]:
    """Load episode IDs from split file."""
    if not Path(file_path).exists():
        logger.warning(f"Split file not found: {file_path}")
        return []
    
    with open(file_path, 'r') as f:
        return [line.strip() for line in f if line.strip()]


def load_teacher_data(data_files: List[str], split_ids: List[str] = None) -> List[Dict[str, Any]]:
    """Load teacher trace data from JSONL files."""
    samples = []
    
    for file_path in data_files:
        if not Path(file_path).exists():
            logger.warning(f"Data file not found: {file_path}")
            continue
            
        with open(file_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    sample = json.loads(line)
                    # Filter by split if provided
                    if not split_ids or sample.get('episode_id') in split_ids:
                        samples.append(sample)
                except json.JSONDecodeError as e:
                    logger.warning(f"Invalid JSON in {file_path}: {e}")
                    continue
    
    return samples


def mock_training_step(samples: List[Dict[str, Any]], step: int) -> Dict[str, float]:
    """Mock training step that simulates training progress."""
    
    # Simulate improving metrics over time
    base_loss = 2.0
    improvement_factor = max(0.1, 1.0 - (step * 0.02))  # Gradual improvement
    
    # Add some noise for realism
    noise = random.uniform(-0.1, 0.1)
    
    total_loss = base_loss * improvement_factor + noise
    action_accuracy = min(1.0, 0.1 + (step * 0.015) + random.uniform(-0.05, 0.05))
    risk_loss = total_loss * 0.3
    
    return {
        'total_loss': total_loss,
        'action_ce_loss': total_loss * 0.7,
        'risk_l1_loss': risk_loss,
        'action_accuracy': action_accuracy
    }


def mock_validation(samples: List[Dict[str, Any]], step: int) -> Dict[str, float]:
    """Mock validation that simulates validation metrics."""
    
    # Validation should be slightly worse than training
    train_metrics = mock_training_step(samples, step)
    
    return {
        'total_loss': train_metrics['total_loss'] * 1.1,
        'action_ce_loss': train_metrics['action_ce_loss'] * 1.1,
        'risk_l1_loss': train_metrics['risk_l1_loss'] * 1.1,
        'action_accuracy': max(0.0, train_metrics['action_accuracy'] * 0.9)
    }


def save_mock_checkpoint(step: int, metrics: Dict[str, float], save_path: Path):
    """Save mock model checkpoint."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    checkpoint = {
        'model_state_dict': f"mock_model_step_{step}",  # Mock state
        'optimizer_state_dict': f"mock_optimizer_step_{step}",  # Mock state
        'step': step,
        'metrics': metrics,
        'vocab_size': 20,  # Mock grammar size
        'hidden_dim': 512
    }
    
    # Save as JSON for simplicity
    with open(save_path, 'w') as f:
        json.dump(checkpoint, f, indent=2)
    
    logger.info(f"Saved mock checkpoint to {save_path}")


def setup_logging(config: Dict[str, Any]):
    """Setup training logging."""
    log_file = Path(config['outputs']['train_log'])
    log_file.parent.mkdir(parents=True, exist_ok=True)
    
    # Configure logger
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    
    logger.addHandler(file_handler)


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description='Mock LRM training for pipeline testing')
    parser.add_argument('--config', required=True, help='Training configuration file')
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Set random seeds
    seed = config.get('seed', 1337)
    random.seed(seed)
    np.random.seed(seed)
    
    # Setup logging
    setup_logging(config)
    logger.info(f"Starting mock LRM training with config: {args.config}")
    logger.info(f"Seed: {seed}")
    
    # Load data splits
    train_ids = load_split_ids(config['data']['splits']['train_ids'])
    valid_ids = load_split_ids(config['data']['splits']['valid_ids'])
    
    logger.info(f"Train episodes: {len(train_ids)}")
    logger.info(f"Valid episodes: {len(valid_ids)}")
    
    # Load training data
    train_samples = load_teacher_data(config['data']['train_files'], train_ids)
    valid_samples = load_teacher_data(config['data']['train_files'], valid_ids)
    
    logger.info(f"Train samples: {len(train_samples)}")
    logger.info(f"Valid samples: {len(valid_samples)}")
    
    if not train_samples:
        logger.error("No training samples found!")
        return 1
    
    # Training loop
    step = 0
    best_metric = 0.0  # For action_accuracy, higher is better
    patience_counter = 0
    metrics_log = []
    
    logger.info("Starting mock training loop...")
    
    while step < config['training']['max_steps']:
        
        # Mock training step
        train_metrics = mock_training_step(train_samples, step)
        step += 1
        
        # Logging
        if step % config['training']['log_every'] == 0:
            logger.info(f"Step {step}: {train_metrics}")
        
        # Validation
        if step % config['training']['eval_every'] == 0:
            val_metrics = mock_validation(valid_samples, step)
            logger.info(f"Validation at step {step}: {val_metrics}")
            
            # Log metrics
            metrics_entry = {
                'step': step,
                'train': train_metrics,
                'valid': val_metrics,
                'timestamp': time.time()
            }
            metrics_log.append(metrics_entry)
            
            # Save metrics
            metrics_file = Path(config['outputs']['metrics_file'])
            metrics_file.parent.mkdir(parents=True, exist_ok=True)
            with open(metrics_file, 'a') as f:
                f.write(json.dumps(metrics_entry) + '\n')
            
            # Early stopping check
            current_metric = val_metrics[config['validation']['metric']]
            if current_metric > best_metric:
                best_metric = current_metric
                patience_counter = 0
                
                # Save best checkpoint
                save_path = Path(config['outputs']['ckpt_dir']) / 'ckpt_best.pt'
                save_mock_checkpoint(step, val_metrics, save_path)
            else:
                patience_counter += 1
            
            if patience_counter >= config['validation']['early_stop_patience']:
                logger.info(f"Early stopping triggered after {step} steps")
                break
        
        # Regular checkpointing
        if step % config['training']['save_every'] == 0:
            save_path = Path(config['outputs']['ckpt_dir']) / f'ckpt_step_{step}.pt'
            save_mock_checkpoint(step, train_metrics, save_path)
        
        # Small delay to make the mock training visible
        time.sleep(0.1)
    
    logger.info(f"Mock training completed after {step} steps")
    logger.info(f"Best {config['validation']['metric']}: {best_metric}")
    
    return 0


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    exit(main())