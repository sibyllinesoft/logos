#!/usr/bin/env python3
"""
Smoke Test for LRM Training - Shape and Batching Verification

This script verifies that the core training components work correctly:
1. No shape errors during training
2. Loss is finite
3. Proper shape logging as specified in TODO

Usage:
    python scripts/smoke_train.py --steps 5 --batch-size 4
"""

import argparse
import logging
import random
from pathlib import Path
from typing import Dict, Any, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Grammar:
    """Minimal grammar for testing."""
    
    def __init__(self):
        self.action_tokens = [
            "(act hanoi_move from_tower 0 to_tower 1)",
            "(act hanoi_move from_tower 0 to_tower 2)",
            "(act hanoi_move from_tower 1 to_tower 0)",
            "(act hanoi_move from_tower 1 to_tower 2)",
            "(act arith_op x = x + 1)",
        ]
        
        self.token_to_id = {token: i for i, token in enumerate(self.action_tokens)}
        self.vocab_size = len(self.action_tokens)
    
    def encode_action(self, action: str):
        """Encode action string to token ID."""
        action = action.strip()
        return self.token_to_id.get(action, 0)  # Default to first action
    
    def get_valid_token_mask(self) -> torch.Tensor:
        """Get mask for valid tokens."""
        return torch.ones(self.vocab_size, dtype=torch.bool)


class LRMModel(nn.Module):
    """Minimal LRM model for testing."""
    
    def __init__(self, config: Dict[str, Any], grammar: Grammar):
        super().__init__()
        self.config = config
        self.grammar = grammar
        
        self.hidden_dim = 128  # Smaller for testing
        self.num_layers = 2
        self.num_heads = 4
        
        # State encoder
        self.state_encoder = nn.Sequential(
            nn.Linear(1024, self.hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(self.hidden_dim),
        )
        
        # Transformer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.hidden_dim,
            nhead=self.num_heads,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=self.num_layers)
        
        # Output heads
        self.action_head = nn.Linear(self.hidden_dim, grammar.vocab_size)
        self.risk_head = nn.Linear(self.hidden_dim, 1)
    
    def forward(self, state_ir: torch.Tensor, mask: torch.Tensor = None, lengths: torch.Tensor = None, return_risk: bool = True) -> Dict[str, torch.Tensor]:
        """Forward pass with shape assertions."""
        # Shape verification as specified in TODO
        batch_size, seq_len, embed_dim = state_ir.shape
        
        assert mask is not None, "mask is required"
        assert lengths is not None, "lengths is required"
        assert mask.shape == (batch_size, seq_len), f"mask shape {mask.shape} != {(batch_size, seq_len)}"
        assert lengths.shape == (batch_size,), f"lengths shape {lengths.shape} != {(batch_size,)}"
        
        # Process state
        encoded_state = self.state_encoder(state_ir)  # [B, T, hidden_dim]
        reasoning_output = self.transformer(encoded_state)  # [B, T, hidden_dim]
        
        # Masked mean pooling
        x_masked = reasoning_output * mask.unsqueeze(-1)  # [B, T, hidden_dim]
        pooled = x_masked.sum(dim=1) / torch.clamp(lengths, min=1).unsqueeze(-1).float()  # [B, hidden_dim]
        
        assert pooled.shape == (batch_size, self.hidden_dim), f"pooled shape {pooled.shape} != {(batch_size, self.hidden_dim)}"
        
        # Predict actions
        action_logits = self.action_head(pooled)  # [batch_size, vocab_size]
        
        # Apply grammar constraint
        grammar_mask = self.grammar.get_valid_token_mask().to(action_logits.device)
        action_logits = action_logits.masked_fill(~grammar_mask, float('-inf'))
        
        outputs = {'action_logits': action_logits}
        
        if return_risk:
            risk_pred = torch.sigmoid(self.risk_head(pooled))  # [batch_size, 1]
            outputs['risk_pred'] = risk_pred.squeeze(-1)
        
        return outputs


class MockDataset(Dataset):
    """Mock dataset for smoke testing."""
    
    def __init__(self, num_samples: int = 20, grammar: Grammar = None):
        self.grammar = grammar or Grammar()
        self.num_samples = num_samples
    
    def __len__(self) -> int:
        return self.num_samples
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        # Random sequence length between 1-10
        seq_len = random.randint(1, 10)
        
        # Mock state representation
        state_tensor = torch.randn(seq_len, 1024)
        
        # Random action
        action_id = random.randint(0, self.grammar.vocab_size - 1)
        
        # Mock delta risk
        delta_risk = random.uniform(0.0, 1.0)
        weight = 1.0 + 4.0 * delta_risk
        
        return {
            'state_ir': state_tensor,
            'action_id': torch.tensor(action_id, dtype=torch.long),
            'delta_risk': torch.tensor(delta_risk, dtype=torch.float32),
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


def compute_loss(outputs: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor]) -> torch.Tensor:
    """Compute basic loss for testing."""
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
    total_loss = action_ce_weighted + 0.1 * risk_l1_loss
    
    return total_loss


def smoke_test_training(model: LRMModel, data_loader: DataLoader, steps: int, device: torch.device):
    """Run smoke test training loop."""
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    
    logger.info(f"Starting smoke test for {steps} steps...")
    
    step_count = 0
    for batch in data_loader:
        if step_count >= steps:
            break
            
        # Move batch to device
        batch = {k: v.to(device) for k, v in batch.items()}
        
        # TODO logging as specified: print(x.shape, mask.shape, lengths.shape) = ([B,T,D], [B,T], [B])
        x, mask, lengths = batch['state_ir'], batch['mask'], batch['lengths']
        print(f"Step {step_count + 1} shapes: x={list(x.shape)}, mask={list(mask.shape)}, lengths={list(lengths.shape)} = ([B,T,D], [B,T], [B])")
        
        # Forward pass
        optimizer.zero_grad()
        
        try:
            outputs = model(x, mask=mask, lengths=lengths, return_risk=True)
            
            # Compute loss
            loss = compute_loss(outputs, batch)
            
            # Check loss is finite
            if not torch.isfinite(loss):
                raise ValueError(f"Loss is not finite: {loss.item()}")
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            # Compute accuracy for logging
            action_pred = torch.argmax(outputs['action_logits'], dim=1)
            accuracy = (action_pred == batch['action_id']).float().mean()
            
            logger.info(f"Step {step_count + 1}/{steps}: loss={loss.item():.4f}, accuracy={accuracy.item():.4f}")
            
        except Exception as e:
            logger.error(f"Training step {step_count + 1} failed with error: {e}")
            raise
        
        step_count += 1
    
    logger.info("✅ Smoke test completed successfully!")
    logger.info("✅ No shape errors occurred during training")
    logger.info("✅ Loss remained finite")
    logger.info("✅ Proper shape logging verified")


def main():
    """Main smoke test function."""
    parser = argparse.ArgumentParser(description='Smoke test for LRM training')
    parser.add_argument('--steps', type=int, default=5, help='Number of training steps to run')
    parser.add_argument('--batch-size', type=int, default=4, help='Batch size for testing')
    parser.add_argument('--device', type=str, default='auto', help='Device to use (cuda/cpu/auto)')
    args = parser.parse_args()
    
    # Setup device
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    
    logger.info(f"Using device: {device}")
    logger.info(f"Running smoke test with {args.steps} steps, batch size {args.batch_size}")
    
    # Set random seeds for reproducibility
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    
    # Initialize components
    grammar = Grammar()
    logger.info(f"Grammar vocabulary size: {grammar.vocab_size}")
    
    # Create mock dataset and data loader
    dataset = MockDataset(num_samples=20, grammar=grammar)
    data_loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0
    )
    
    # Initialize model
    config = {'model': {'freeze_interfaces': True}}
    model = LRMModel(config['model'], grammar).to(device)
    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Run smoke test
    try:
        smoke_test_training(model, data_loader, args.steps, device)
        print("\n🎉 SMOKE TEST PASSED!")
        print("The training loop works correctly with proper shapes and finite losses.")
    except Exception as e:
        print(f"\n❌ SMOKE TEST FAILED!")
        print(f"Error: {e}")
        raise


if __name__ == '__main__':
    main()