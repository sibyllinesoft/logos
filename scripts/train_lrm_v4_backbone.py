#!/usr/bin/env python3
"""
LRM V4 Backbone Training Script with Complete Parity Validation

This script implements the full V4 backbone training pipeline with:
- V4-compatible backbone model from simulator.lrm_v4_backbone
- Complete parity validation framework
- Integration with existing data pipeline
- Comprehensive evaluation and validation
- Artifact saving to artifacts/models/lrm_v4/ckpt_best.pt

Usage:
    python scripts/train_lrm_v4_backbone.py --config configs/lrm_v4_train.yaml
"""

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Dict, Any, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import yaml
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from simulator.lrm_v4_backbone import (
    create_v4_backbone, V4BackboneModel, V4BackboneConfig,
    create_v4_training_pipeline, run_v4_parity_validation_suite,
    save_v4_backbone, V4ParityValidator, ParityValidationConfig
)

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class V4TrainingDataset(Dataset):
    """
    Dataset for V4 backbone training with teacher traces.
    
    This dataset loads teacher traces and epistemic traces,
    preparing them for V4-compatible training.
    """
    
    def __init__(self, data_paths: List[str], split_file: str = None):
        self.data_paths = data_paths
        self.samples = []
        self.split_ids = None
        
        # Load split IDs if provided
        if split_file and Path(split_file).exists():
            with open(split_file, 'r') as f:
                self.split_ids = set(line.strip() for line in f)
        
        self._load_data()
    
    def _load_data(self):
        """Load training data from specified paths."""
        logger.info(f"Loading V4 training data from {len(self.data_paths)} files")
        
        for data_path in self.data_paths:
            data_path = Path(data_path)
            
            if data_path.exists():
                self._load_jsonl_file(data_path)
            else:
                logger.warning(f"Data file not found: {data_path}")
        
        logger.info(f"Loaded {len(self.samples)} training samples")
    
    def _load_jsonl_file(self, file_path: Path):
        """Load samples from a JSONL file."""
        with open(file_path, 'r') as f:
            for line_idx, line in enumerate(f):
                try:
                    sample = json.loads(line.strip())
                    
                    # Filter by split IDs if provided
                    if self.split_ids is None or sample.get('episode_id') in self.split_ids:
                        # Convert to V4-compatible format
                        v4_sample = self._convert_to_v4_format(sample)
                        if v4_sample:
                            self.samples.append(v4_sample)
                            
                except (json.JSONDecodeError, KeyError) as e:
                    logger.warning(f"Error parsing line {line_idx} in {file_path}: {e}")
    
    def _convert_to_v4_format(self, sample: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Convert sample to V4-compatible format."""
        try:
            # Extract required fields
            state_ir = sample.get('state_ir')
            teacher_action = sample.get('teacher_action')
            delta_risk = sample.get('delta_risk', 0.0)
            
            if state_ir is None or teacher_action is None:
                return None
            
            return {
                'state_ir': torch.tensor(state_ir, dtype=torch.float32),
                'teacher_action': teacher_action,
                'delta_risk': float(delta_risk),
                'episode_id': sample.get('episode_id'),
                'step_idx': sample.get('step_idx', 0),
                'domain': sample.get('domain', 'unknown')
            }
            
        except (ValueError, TypeError) as e:
            logger.debug(f"Error converting sample: {e}")
            return None
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        return self.samples[idx]


def collate_v4_batch(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Collate function for V4 training batches.
    
    Args:
        batch: List of samples from V4TrainingDataset
        
    Returns:
        Collated batch dictionary
    """
    # Separate the different components
    state_irs = []
    teacher_actions = []
    delta_risks = []
    episode_ids = []
    step_indices = []
    domains = []
    
    for sample in batch:
        state_irs.append(sample['state_ir'])
        teacher_actions.append(sample['teacher_action'])
        delta_risks.append(sample['delta_risk'])
        episode_ids.append(sample['episode_id'])
        step_indices.append(sample['step_idx'])
        domains.append(sample['domain'])
    
    # Stack state IRs and pad if necessary
    max_len = max(state_ir.shape[0] for state_ir in state_irs)
    embed_dim = state_irs[0].shape[-1]
    
    padded_state_irs = []
    masks = []
    lengths = []
    
    for state_ir in state_irs:
        seq_len = state_ir.shape[0]
        lengths.append(seq_len)
        
        # Create mask
        mask = torch.ones(max_len, dtype=torch.bool)
        mask[seq_len:] = False
        masks.append(mask)
        
        # Pad sequence
        if seq_len < max_len:
            padding = torch.zeros(max_len - seq_len, embed_dim)
            padded_state_ir = torch.cat([state_ir, padding], dim=0)
        else:
            padded_state_ir = state_ir
        
        padded_state_irs.append(padded_state_ir)
    
    return {
        'state_ir': torch.stack(padded_state_irs),  # [B, T, embed_dim]
        'mask': torch.stack(masks),  # [B, T]
        'lengths': torch.tensor(lengths),  # [B]
        'teacher_actions': teacher_actions,  # List[str]
        'delta_risks': torch.tensor(delta_risks, dtype=torch.float32),  # [B]
        'episode_ids': episode_ids,
        'step_indices': step_indices,
        'domains': domains
    }


def compute_v4_training_loss(model: V4BackboneModel,
                            batch: Dict[str, Any],
                            loss_weights: Dict[str, float],
                            grammar) -> Dict[str, torch.Tensor]:
    """
    Compute V4 training loss with multiple objectives.
    
    Args:
        model: V4BackboneModel instance
        batch: Training batch
        loss_weights: Loss component weights
        grammar: Grammar for action encoding
        
    Returns:
        Dictionary of loss components and total loss
    """
    # Forward pass
    outputs = model(
        batch['state_ir'], 
        batch['mask'], 
        batch['lengths'],
        return_risk=True,
        return_calibration=True
    )
    
    # Encode teacher actions
    batch_size = len(batch['teacher_actions'])
    teacher_action_ids = []
    
    for action_str in batch['teacher_actions']:
        action_id = grammar.encode_action(action_str)
        if action_id is None:
            logger.warning(f"Unknown action: {action_str}")
            action_id = 0  # Default to first action
        teacher_action_ids.append(action_id)
    
    teacher_action_ids = torch.tensor(teacher_action_ids, device=outputs['action_logits'].device)
    
    # 1. Action classification loss (primary objective)
    action_ce_loss = F.cross_entropy(outputs['action_logits'], teacher_action_ids)
    
    # 2. Risk regression loss (auxiliary objective)
    risk_l1_loss = F.l1_loss(outputs['risk_pred'], batch['delta_risks'].to(outputs['risk_pred'].device))
    
    # 3. Calibration loss (if available)
    calibration_loss = torch.tensor(0.0, device=outputs['action_logits'].device)
    if 'calibration_logits' in outputs:
        # Mock calibration targets (in real implementation, would be derived from noise regime)
        calibration_targets = torch.zeros(batch_size, device=outputs['calibration_logits'].device).long()
        calibration_loss = F.cross_entropy(outputs['calibration_logits'], calibration_targets)
    
    # Compute weighted total loss
    total_loss = (
        loss_weights['action_ce'] * action_ce_loss +
        loss_weights['delta_risk'] * risk_l1_loss +
        loss_weights['calibration'] * calibration_loss
    )
    
    return {
        'total_loss': total_loss,
        'action_ce_loss': action_ce_loss,
        'risk_l1_loss': risk_l1_loss,
        'calibration_loss': calibration_loss
    }


def train_v4_backbone(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Train V4 backbone model with comprehensive validation.
    
    Args:
        config: Training configuration
        
    Returns:
        Training results and validation report
    """
    # Set random seeds for reproducibility
    seed = config.get('seed', 2025)
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    # Create V4 backbone model
    logger.info("Creating V4 backbone model...")
    model_config = V4BackboneConfig(
        hidden_dim=512,
        num_layers=6,
        num_heads=8,
        vocab_size=24,  # Should match grammar vocab size
        dropout=0.1,
        freeze_interfaces=config['model'].get('freeze_interfaces', True),
        calibration_enabled=True
    )
    
    model = V4BackboneModel(model_config)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    logger.info(f"V4 backbone created with {sum(p.numel() for p in model.parameters()):,} parameters")
    
    # Create training pipeline
    training_pipeline = create_v4_training_pipeline(model, config)
    optimizer = training_pipeline['optimizer']
    scheduler = training_pipeline['scheduler']
    loss_weights = training_pipeline['loss_weights']
    
    # Load training data
    data_config = config.get('data', {})
    train_files = data_config.get('train_files', [])
    
    if not train_files:
        logger.warning("No training files specified, using mock data")
        # Create mock dataset for demonstration
        train_dataset = _create_mock_dataset(100)  # 100 mock samples
    else:
        train_split = data_config.get('splits', {}).get('train_ids')
        train_dataset = V4TrainingDataset(train_files, train_split)
    
    # Create data loader
    train_config = config.get('training', {})
    batch_size = train_config.get('batch_size', 32)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_v4_batch,
        num_workers=0  # Single threaded for simplicity
    )
    
    logger.info(f"Training dataset: {len(train_dataset)} samples, {len(train_loader)} batches")
    
    # Training loop
    max_steps = train_config.get('max_steps', 1000)
    log_every = train_config.get('log_every', 50)
    eval_every = train_config.get('eval_every', 200)
    
    model.train()
    step = 0
    training_metrics = []
    
    logger.info(f"Starting V4 backbone training for {max_steps} steps...")
    
    pbar = tqdm(total=max_steps, desc="Training V4 Backbone")
    
    while step < max_steps:
        for batch in train_loader:
            if step >= max_steps:
                break
            
            # Move batch to device
            for key in ['state_ir', 'mask', 'lengths', 'delta_risks']:
                if key in batch:
                    batch[key] = batch[key].to(device)
            
            # Compute loss
            loss_dict = compute_v4_training_loss(model, batch, loss_weights, model.grammar)
            
            # Backward pass
            optimizer.zero_grad()
            loss_dict['total_loss'].backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_config.get('grad_clip', 1.0))
            
            optimizer.step()
            scheduler.step()
            
            # Logging
            if step % log_every == 0:
                metrics = {
                    'step': step,
                    'total_loss': loss_dict['total_loss'].item(),
                    'action_ce_loss': loss_dict['action_ce_loss'].item(),
                    'risk_l1_loss': loss_dict['risk_l1_loss'].item(),
                    'calibration_loss': loss_dict['calibration_loss'].item(),
                    'lr': scheduler.get_last_lr()[0]
                }
                
                training_metrics.append(metrics)
                
                pbar.set_postfix({
                    'loss': f"{metrics['total_loss']:.4f}",
                    'action_ce': f"{metrics['action_ce_loss']:.4f}",
                    'risk_l1': f"{metrics['risk_l1_loss']:.4f}"
                })
            
            # Evaluation and validation
            if step % eval_every == 0 and step > 0:
                logger.info(f"Running V4 backbone validation at step {step}")
                
                model.eval()
                with torch.no_grad():
                    # Run parity validation
                    parity_report = run_v4_parity_validation_suite(model)
                    
                    if parity_report['parity_status'] == 'PASS':
                        logger.info("✓ Parity validation PASSED")
                    else:
                        logger.warning("⚠ Parity validation FAILED")
                        for rec in parity_report.get('recommendations', []):
                            logger.warning(f"  - {rec}")
                
                model.train()
            
            step += 1
            pbar.update(1)
    
    pbar.close()
    
    # Final evaluation and model saving
    logger.info("Training complete. Running final validation...")
    
    model.eval()
    
    # Run comprehensive parity validation
    final_parity_report = run_v4_parity_validation_suite(model)
    
    # Save model artifacts
    output_config = config.get('outputs', {})
    ckpt_dir = Path(output_config.get('ckpt_dir', 'artifacts/models/lrm_v4/'))
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    
    # Save best checkpoint
    best_ckpt_path = ckpt_dir / 'ckpt_best.pt'
    save_v4_backbone(model, str(best_ckpt_path))
    
    logger.info(f"V4 backbone saved to {best_ckpt_path}")
    
    # Generate training report
    training_report = {
        'version': 'V4_backbone_training',
        'timestamp': time.time(),
        'config': config,
        'model_stats': model.get_model_stats(),
        'training_metrics': training_metrics,
        'final_parity_report': final_parity_report,
        'total_steps': step,
        'model_path': str(best_ckpt_path)
    }
    
    return training_report


def _create_mock_dataset(num_samples: int) -> V4TrainingDataset:
    """Create mock dataset for testing."""
    
    class MockDataset(Dataset):
        def __init__(self, size):
            self.size = size
            
        def __len__(self):
            return self.size
            
        def __getitem__(self, idx):
            # Generate random state IR
            seq_len = np.random.randint(5, 15)
            state_ir = torch.randn(seq_len, 1024)
            
            # Random action
            actions = [
                "(act hanoi_move from_tower 0 to_tower 1)",
                "(act blocks_move block 1 to location table)",
                "(act arith_op x = x + 1)"
            ]
            
            return {
                'state_ir': state_ir,
                'teacher_action': np.random.choice(actions),
                'delta_risk': np.random.uniform(-1, 1),
                'episode_id': f'mock_{idx}',
                'step_idx': 0,
                'domain': 'mock'
            }
    
    return MockDataset(num_samples)


def main():
    parser = argparse.ArgumentParser(description='Train LRM V4 Backbone')
    parser.add_argument('--config', required=True, help='Training configuration file')
    parser.add_argument('--resume', help='Resume from checkpoint')
    parser.add_argument('--dry-run', action='store_true', help='Dry run without actual training')
    
    args = parser.parse_args()
    
    # Load configuration
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    logger.info(f"Starting V4 backbone training with config: {args.config}")
    
    if args.dry_run:
        logger.info("DRY RUN MODE - No actual training will be performed")
        
        # Just test model creation and validation
        model = create_v4_backbone()
        parity_report = run_v4_parity_validation_suite(model)
        
        print(f"\n🎯 V4 Backbone Dry Run Results:")
        print(f"✅ Model created successfully with {model.get_model_stats()['parameter_count']:,} parameters")
        print(f"✅ Parity validation: {parity_report['parity_status']}")
        
        return
    
    # Run training
    training_report = train_v4_backbone(config)
    
    # Save training log
    outputs_config = config.get('outputs', {})
    
    if 'train_log' in outputs_config:
        log_path = Path(outputs_config['train_log'])
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(log_path, 'w') as f:
            json.dump(training_report, f, indent=2)
        
        logger.info(f"Training report saved to {log_path}")
    
    # Print summary
    final_parity = training_report['final_parity_report']
    model_stats = training_report['model_stats']
    
    print(f"\n🎯 V4 BACKBONE TRAINING COMPLETE")
    print(f"=" * 50)
    print(f"✅ Total steps: {training_report['total_steps']}")
    print(f"✅ Model parameters: {model_stats['parameter_count']:,}")
    print(f"✅ Parity validation: {final_parity['parity_status']}")
    print(f"✅ Model saved to: {training_report['model_path']}")
    
    if final_parity['parity_status'] == 'PASS':
        print(f"🎉 V4 backbone training completed successfully with full parity!")
    else:
        print(f"⚠️  Training completed but parity validation failed")
        print(f"   Review recommendations in training log")


if __name__ == "__main__":
    main()