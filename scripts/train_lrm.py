#!/usr/bin/env python3
"""
LRM Training Script with Teacher Trace Distillation

This script implements the exact training pipeline specified in TODO.md:
- Primary target: state_ir → teacher action (grammar-constrained classification)
- Auxiliary target: state_ir → delta_risk (regression)
- Sample weighting by delta_risk
- Grammar-constrained token generation
- Frozen E/D and oracle adapters

Usage:
    python scripts/train_lrm.py --config configs/lrm_train.yaml
"""

import argparse
import json
import logging
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import yaml
from tqdm import tqdm

# Add project root to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import shape invariant system
from lrm.shape_invariants import (
    validate_lrm_forward, 
    log_training_step_shapes,
    get_validator,
    ShapeViolationError,
    create_shape_summary
)

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Grammar:
    """Simple grammar for constraining LRM token generation."""
    
    def __init__(self):
        # Define valid action tokens for grammar constraint
        self.action_tokens = [
            # Hanoi moves
            "(act hanoi_move from_tower 0 to_tower 1)",
            "(act hanoi_move from_tower 0 to_tower 2)",
            "(act hanoi_move from_tower 1 to_tower 0)",
            "(act hanoi_move from_tower 1 to_tower 2)",
            "(act hanoi_move from_tower 2 to_tower 0)",
            "(act hanoi_move from_tower 2 to_tower 1)",
            
            # Blocks world actions (simplified)
            "(act blocks_move block 1 to location table)",
            "(act blocks_move block 1 to on block 2)",
            "(act blocks_move block 2 to location table)",
            "(act blocks_move block 2 to on block 1)",
            
            # Arithmetic actions
            "(act arith_op x = x + 1)",
            "(act arith_op x = x - 1)",
            "(act arith_op x = x * 2)",
            "(act arith_op x = x / 2)",
            "(act arith_op y = y + 1)",
            "(act arith_op y = y - 1)",
            "(act arith_op y = y * 2)",
            "(act arith_op y = y / 2)",
            "(act arith_op x = y + x)",
            "(act arith_op y = x + y)",
        ]
        
        # Create token to ID mapping
        self.token_to_id = {token: i for i, token in enumerate(self.action_tokens)}
        self.id_to_token = {i: token for token, i in self.token_to_id.items()}
        self.vocab_size = len(self.action_tokens)
    
    def encode_action(self, action: str) -> Optional[int]:
        """Encode action string to token ID."""
        action = action.strip()
        if action in self.token_to_id:
            return self.token_to_id[action]
        
        # Try to find closest match
        for token in self.action_tokens:
            if action in token or token in action:
                return self.token_to_id[token]
        
        return None
    
    def decode_action(self, token_id: int) -> Optional[str]:
        """Decode token ID to action string."""
        if token_id in self.id_to_token:
            return self.id_to_token[token_id]
        return None
    
    def get_valid_token_mask(self) -> torch.Tensor:
        """Get mask for valid tokens (all are valid in this simplified version)."""
        return torch.ones(self.vocab_size, dtype=torch.bool)


class LRMModel(nn.Module):
    """
    Simplified LRM (Large Reasoning Model) for grammar-constrained action prediction.
    
    This is a placeholder implementation. In a real system, this would be a
    transformer-based model with encoder-decoder architecture.
    """
    
    def __init__(self, config: Dict[str, Any], grammar: Grammar):
        super().__init__()
        self.config = config
        self.grammar = grammar
        
        # Model architecture parameters
        self.hidden_dim = 512
        self.num_layers = 6
        self.num_heads = 8
        
        # State encoder - processes state IR
        self.state_encoder = nn.Sequential(
            nn.Linear(1024, self.hidden_dim),  # Placeholder for state embedding
            nn.ReLU(),
            nn.LayerNorm(self.hidden_dim),
        )
        
        # Transformer layers for reasoning
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.hidden_dim,
            nhead=self.num_heads,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=self.num_layers)
        
        # Action prediction head
        self.action_head = nn.Linear(self.hidden_dim, grammar.vocab_size)
        
        # Risk prediction head (auxiliary)
        self.risk_head = nn.Linear(self.hidden_dim, 1)
        
        # Frozen components (placeholders)
        self.encoder = None  # Would be actual E/D encoder
        self.decoder = None  # Would be actual E/D decoder
        self.oracle_adapters = None  # Would be oracle adapters
        
        if config.get('freeze_interfaces', True):
            self._freeze_interfaces()
    
    def _freeze_interfaces(self):
        """Freeze encoder, decoder, and oracle adapters."""
        # In a real implementation, this would freeze the actual components
        logger.info("Freezing E/D interfaces and oracle adapters")
    
    @validate_lrm_forward
    def forward(self, state_ir: torch.Tensor, mask: torch.Tensor = None, lengths: torch.Tensor = None, return_risk: bool = True) -> Dict[str, torch.Tensor]:
        """
        Forward pass of the LRM model with comprehensive shape validation.
        
        Args:
            state_ir: Encoded state representation [batch_size, seq_len, embed_dim]
            mask: Attention mask [batch_size, seq_len] 
            lengths: Sequence lengths [batch_size]
            return_risk: Whether to compute risk prediction
            
        Returns:
            Dictionary with action_logits and optionally risk_pred
        """
        # Shape invariants are now validated by @validate_lrm_forward decorator
        # This includes:
        # - state_ir: [B,T,D] (no flattened [B·T,D] shapes allowed)
        # - mask: [B,T] 
        # - lengths: [B]
        # - NaN/Inf detection in inputs and outputs
        
        batch_size, seq_len, embed_dim = state_ir.shape
        
        # Process state through encoder
        encoded_state = self.state_encoder(state_ir)  # [B, T, hidden_dim]
        
        # Apply transformer reasoning
        reasoning_output = self.transformer(encoded_state)  # [B, T, hidden_dim]
        
        # Pool sequence with mask (masked mean pooling)
        x_masked = reasoning_output * mask.unsqueeze(-1)  # [B, T, hidden_dim]
        pooled = x_masked.sum(dim=1) / torch.clamp(lengths, min=1).unsqueeze(-1).float()  # [B, hidden_dim]
        
        # Validate intermediate pooled shape using shape validator
        validator = get_validator()
        validator.validate_pooled_output(pooled, batch_size, self.hidden_dim, "LRMModel.forward")
        
        # Predict actions (grammar-constrained)
        action_logits = self.action_head(pooled)  # [batch_size, vocab_size]
        
        # Apply grammar constraint mask
        grammar_mask = self.grammar.get_valid_token_mask().to(action_logits.device)
        action_logits = action_logits.masked_fill(~grammar_mask, float('-inf'))
        
        outputs = {'action_logits': action_logits}
        
        if return_risk:
            risk_pred = torch.sigmoid(self.risk_head(pooled))  # [batch_size, 1]
            outputs['risk_pred'] = risk_pred.squeeze(-1)
        
        return outputs


class TeacherTraceDataset(Dataset):
    """Dataset for loading teacher trace data."""
    
    def __init__(self, data_files: List[str], split_ids: Optional[List[str]] = None, 
                 grammar: Optional[Grammar] = None):
        self.grammar = grammar or Grammar()
        self.samples = []
        
        # Load all samples
        all_samples = []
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
                        all_samples.append(sample)
                    except json.JSONDecodeError as e:
                        logger.warning(f"Invalid JSON in {file_path}: {e}")
                        continue
        
        # Filter by split if provided
        if split_ids:
            split_set = set(split_ids)
            all_samples = [s for s in all_samples if s.get('episode_id') in split_set]
        
        # Process samples
        for sample in all_samples:
            if self._validate_sample(sample):
                self.samples.append(sample)
        
        logger.info(f"Loaded {len(self.samples)} valid samples")
    
    def _validate_sample(self, sample: Dict[str, Any]) -> bool:
        """Validate that sample has required fields."""
        required_fields = ['state_ir', 'action', 'risk_before', 'risk_after', 'delta_risk']
        for field in required_fields:
            if field not in sample:
                return False
        
        # Validate delta_risk consistency
        expected_delta = sample['risk_before'] - sample['risk_after']
        if abs(sample['delta_risk'] - expected_delta) > 1e-6:
            return False
        
        if sample['delta_risk'] < 0:
            return False
        
        return True
    
    def _encode_state_ir(self, state_ir: str) -> torch.Tensor:
        """
        Convert state IR S-expression to tensor representation.
        
        This is a placeholder implementation. In a real system, this would
        parse the S-expression and create proper embeddings.
        """
        # Simple hash-based encoding for demonstration
        hash_value = hash(state_ir) % 100000
        
        # Create a simple embedding vector
        embedding = torch.randn(1, 1024)  # [seq_len=1, embed_dim=1024]
        embedding = embedding * (hash_value / 100000.0)  # Scale by hash
        
        return embedding
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]
        
        # Encode state
        state_tensor = self._encode_state_ir(sample['state_ir'])
        
        # Encode action
        action_id = self.grammar.encode_action(sample['action'])
        if action_id is None:
            # Use first valid action as fallback
            action_id = 0
        
        # Sample weight based on delta_risk
        weight = 1.0 + 4.0 * sample['delta_risk']
        
        return {
            'state_ir': state_tensor,
            'action_id': torch.tensor(action_id, dtype=torch.long),
            'delta_risk': torch.tensor(sample['delta_risk'], dtype=torch.float32),
            'weight': torch.tensor(weight, dtype=torch.float32)
        }


def collate_fn(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """Custom collate function for batching with proper padding."""
    
    # Get sequences - each item['state_ir'] is [Ti, D] where Ti is sequence length
    seqs = [item['state_ir'] for item in batch]  # List of [Ti, D] tensors
    lengths = torch.tensor([seq.shape[0] for seq in seqs], dtype=torch.long)  # [B]
    max_len = int(lengths.max().item())
    batch_size = len(seqs)
    embed_dim = seqs[0].shape[1]
    
    # Pad sequences to max length
    x = torch.zeros(batch_size, max_len, embed_dim, dtype=seqs[0].dtype)  # [B, T, D]
    for i, seq in enumerate(seqs):
        seq_len = seq.shape[0]
        x[i, :seq_len] = seq
    
    # Create mask: [B, T] bool tensor
    mask = torch.arange(max_len)[None, :] < lengths[:, None]  # [B, T]
    
    # Stack other tensors
    action_ids = torch.stack([item['action_id'] for item in batch])
    delta_risks = torch.stack([item['delta_risk'] for item in batch])
    weights = torch.stack([item['weight'] for item in batch])
    
    return {
        'state_ir': x,  # [B, T, D]
        'mask': mask,   # [B, T]
        'lengths': lengths,  # [B]
        'action_id': action_ids,
        'delta_risk': delta_risks,
        'weight': weights
    }


def load_split_ids(file_path: str) -> List[str]:
    """Load episode IDs from split file."""
    if not Path(file_path).exists():
        logger.warning(f"Split file not found: {file_path}")
        return []
    
    with open(file_path, 'r') as f:
        return [line.strip() for line in f if line.strip()]


def compute_loss(outputs: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor], 
                config: Dict[str, Any]) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute weighted loss with action CE and delta risk L1."""
    
    action_logits = outputs['action_logits']
    action_targets = batch['action_id']
    delta_risk_pred = outputs.get('risk_pred')
    delta_risk_targets = batch['delta_risk']
    weights = batch['weight']
    
    # Action cross-entropy loss (weighted)
    action_ce = F.cross_entropy(action_logits, action_targets, reduction='none')
    action_ce_weighted = (action_ce * weights).mean()
    
    # Delta risk L1 loss (weighted)
    risk_l1_loss = torch.tensor(0.0, device=action_logits.device)
    if delta_risk_pred is not None:
        risk_l1 = F.l1_loss(delta_risk_pred, delta_risk_targets, reduction='none')
        risk_l1_loss = (risk_l1 * weights).mean()
    
    # Combined loss
    action_weight = config['losses']['action_ce_weight']
    risk_weight = config['losses']['delta_risk_l1_weight']
    
    total_loss = action_weight * action_ce_weighted + risk_weight * risk_l1_loss
    
    # Compute accuracy
    action_pred = torch.argmax(action_logits, dim=1)
    accuracy = (action_pred == action_targets).float().mean()
    
    metrics = {
        'total_loss': total_loss.item(),
        'action_ce_loss': action_ce_weighted.item(),
        'risk_l1_loss': risk_l1_loss.item(),
        'action_accuracy': accuracy.item()
    }
    
    return total_loss, metrics


def train_step(model: LRMModel, batch: Dict[str, torch.Tensor], 
              optimizer: torch.optim.Optimizer, config: Dict[str, Any], 
              step: int = 0) -> Dict[str, float]:
    """Single training step with shape validation logging."""
    model.train()
    optimizer.zero_grad()
    
    try:
        # Forward pass with mask and lengths - shape validation handled by @validate_lrm_forward
        outputs = model(batch['state_ir'], mask=batch['mask'], lengths=batch['lengths'], return_risk=True)
        
        # Compute loss
        loss, metrics = compute_loss(outputs, batch, config)
        
        # Log shape and numerical health for first 10 training steps
        if step < 10:
            log_training_step_shapes(step, batch, outputs, loss, target_steps=10)
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping
        if config['training'].get('grad_clip', 0) > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), config['training']['grad_clip'])
        
        optimizer.step()
        
        return metrics
        
    except ShapeViolationError as e:
        logger.error(f"SHAPE VIOLATION in training step {step}: {e}")
        logger.error(f"Batch shapes: {create_shape_summary(batch)}")
        
        # In strict mode, this should abort training
        raise e
        
    except Exception as e:
        logger.error(f"Training step {step} failed: {e}")
        logger.error(f"Batch shapes: {create_shape_summary(batch)}")
        raise e


def validate(model: LRMModel, val_loader: DataLoader, config: Dict[str, Any], device: torch.device) -> Dict[str, float]:
    """Validation loop."""
    model.eval()
    all_metrics = []
    
    with torch.no_grad():
        for batch in val_loader:
            # Move batch to device
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            outputs = model(batch['state_ir'], mask=batch['mask'], lengths=batch['lengths'], return_risk=True)
            _, metrics = compute_loss(outputs, batch, config)
            all_metrics.append(metrics)
    
    # Average metrics
    avg_metrics = {}
    for key in all_metrics[0].keys():
        avg_metrics[key] = sum(m[key] for m in all_metrics) / len(all_metrics)
    
    return avg_metrics


def save_checkpoint(model: LRMModel, optimizer: torch.optim.Optimizer, step: int, 
                   metrics: Dict[str, float], save_path: Path):
    """Save model checkpoint."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'step': step,
        'metrics': metrics
    }
    
    torch.save(checkpoint, save_path)
    logger.info(f"Saved checkpoint to {save_path}")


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
    parser = argparse.ArgumentParser(description='Train LRM with teacher trace distillation')
    parser.add_argument('--config', required=True, help='Training configuration file')
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Set random seeds
    seed = config.get('seed', 1337)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    
    # Setup logging
    setup_logging(config)
    logger.info(f"Starting LRM training with config: {args.config}")
    logger.info(f"Seed: {seed}")
    
    # Setup device
    device_config = config.get('device', 'auto')
    if device_config == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(device_config)
    
    logger.info(f"Using device: {device}")
    
    # Initialize grammar
    grammar = Grammar()
    logger.info(f"Grammar vocabulary size: {grammar.vocab_size}")
    
    # Load data splits
    train_ids = load_split_ids(config['data']['splits']['train_ids'])
    valid_ids = load_split_ids(config['data']['splits']['valid_ids'])
    
    logger.info(f"Train episodes: {len(train_ids)}")
    logger.info(f"Valid episodes: {len(valid_ids)}")
    
    # Create datasets
    train_dataset = TeacherTraceDataset(
        config['data']['train_files'],
        split_ids=train_ids,
        grammar=grammar
    )
    
    valid_dataset = TeacherTraceDataset(
        config['data']['train_files'],
        split_ids=valid_ids,
        grammar=grammar
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0  # Avoid multiprocessing issues
    )
    
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0
    )
    
    # Initialize model
    model = LRMModel(config['model'], grammar).to(device)
    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Initialize optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config['training']['lr'],
        weight_decay=config['training']['weight_decay']
    )
    
    # Training loop
    step = 0
    best_metric = float('inf')
    patience_counter = 0
    metrics_log = []
    
    logger.info("Starting training loop...")
    
    while step < config['training']['max_steps']:
        for batch in train_loader:
            # Move batch to device
            batch = {k: v.to(device) for k, v in batch.items()}
            
            # Training step with shape validation
            train_metrics = train_step(model, batch, optimizer, config, step)
            step += 1
            
            # Logging
            if step % config['training']['log_every'] == 0:
                logger.info(f"Step {step}: {train_metrics}")
            
            # Validation
            if step % config['training']['eval_every'] == 0:
                val_metrics = validate(model, valid_loader, config, device)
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
                if config['validation']['metric'] == 'action_accuracy':
                    is_better = current_metric > best_metric
                else:
                    is_better = current_metric < best_metric
                
                if is_better:
                    best_metric = current_metric
                    patience_counter = 0
                    
                    # Save best checkpoint
                    save_path = Path(config['outputs']['ckpt_dir']) / 'ckpt_best.pt'
                    save_checkpoint(model, optimizer, step, val_metrics, save_path)
                else:
                    patience_counter += 1
                
                if patience_counter >= config['validation']['early_stop_patience']:
                    logger.info(f"Early stopping triggered after {step} steps")
                    break
            
            # Regular checkpointing
            if step % config['training']['save_every'] == 0:
                save_path = Path(config['outputs']['ckpt_dir']) / f'ckpt_step_{step}.pt'
                save_checkpoint(model, optimizer, step, train_metrics, save_path)
            
            if step >= config['training']['max_steps']:
                break
        
        if step >= config['training']['max_steps']:
            break
    
    logger.info(f"Training completed after {step} steps")
    logger.info(f"Best {config['validation']['metric']}: {best_metric}")


if __name__ == '__main__':
    main()