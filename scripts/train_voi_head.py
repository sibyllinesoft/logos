#!/usr/bin/env python3
"""
VOI Head Fine-tuning for Matrix A2 Variants

This script fine-tunes only the VOI head while keeping the backbone frozen.
Used for Factor A2 variants that enable teacher VOI distillation with
beneficial probe classification.
"""

import argparse
import yaml
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from pathlib import Path
from tqdm import tqdm
import logging
from typing import Dict, Any, List, Tuple

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class VOIHeadTrainer:
    """Fine-tunes VOI head with teacher supervision and beneficial probe classification."""
    
    def __init__(self, config: Dict[str, Any], base_model_path: str):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Load base model and freeze backbone
        self.model = self._load_and_freeze_model(base_model_path)
        
        # Setup optimizer for VOI head only
        voi_params = [p for n, p in self.model.named_parameters() if 'voi' in n.lower()]
        self.optimizer = optim.AdamW(voi_params, lr=config['training']['lr'])
        
        # Loss weights from config
        self.voi_l1_weight = config['losses']['voi_l1_weight']
        self.voi_bce_weight = config['losses'].get('voi_bce_weight', 0.3)
        
        logger.info(f"VOI head trainer initialized with {len(voi_params)} trainable parameters")
        logger.info(f"Loss weights: VOI L1={self.voi_l1_weight}, VOI BCE={self.voi_bce_weight}")
    
    def _load_and_freeze_model(self, base_model_path: str):
        """Load base model and freeze everything except VOI head."""
        logger.info(f"Loading base model from {base_model_path}")
        
        # This is a simplified model loading - in practice you'd load your actual LRM model
        # For demonstration, creating a mock model structure
        model = self._create_mock_lrm_model()
        
        # Freeze all parameters
        for param in model.parameters():
            param.requires_grad = False
        
        # Unfreeze VOI head parameters
        for name, param in model.named_parameters():
            if 'voi' in name.lower():
                param.requires_grad = True
                logger.info(f"Unfrozen parameter: {name}")
        
        return model.to(self.device)
    
    def _create_mock_lrm_model(self):
        """Create a mock LRM model structure for demonstration."""
        class MockVOIHead(nn.Module):
            def __init__(self):
                super().__init__()
                self.voi_predictor = nn.Sequential(
                    nn.Linear(512, 256),
                    nn.ReLU(),
                    nn.Linear(256, 1)
                )
                self.beneficial_classifier = nn.Sequential(
                    nn.Linear(512, 128),
                    nn.ReLU(),
                    nn.Linear(128, 1),
                    nn.Sigmoid()
                )
            
            def forward(self, state_embedding):
                voi_prediction = self.voi_predictor(state_embedding)
                beneficial_prob = self.beneficial_classifier(state_embedding)
                return voi_prediction, beneficial_prob
        
        class MockLRMModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone = nn.Sequential(
                    nn.Linear(1024, 512),
                    nn.ReLU(),
                    nn.Linear(512, 512)
                )
                self.voi_head = MockVOIHead()
            
            def forward(self, inputs):
                features = self.backbone(inputs)
                voi_pred, beneficial_prob = self.voi_head(features)
                return {
                    'voi_prediction': voi_pred,
                    'beneficial_probability': beneficial_prob
                }
        
        return MockLRMModel()
    
    def _create_mock_dataset(self, size: int = 10000):
        """Create mock training dataset with teacher VOI labels."""
        logger.info(f"Creating mock dataset with {size} samples")
        
        # Mock state embeddings
        states = torch.randn(size, 1024)
        
        # Mock teacher VOI labels (ground truth VOI from floor counterfactuals)
        voi_true = torch.randn(size, 1) * 0.5 + 0.3  # Mean 0.3, some variation
        
        # Mock beneficial labels (whether probe was actually beneficial)
        beneficial_labels = (voi_true > 0.2).float().squeeze()  # Binary labels
        
        return list(zip(states, voi_true, beneficial_labels))
    
    def train_epoch(self, dataloader: DataLoader, epoch: int) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        voi_l1_loss = 0.0
        beneficial_bce_loss = 0.0
        
        pbar = tqdm(dataloader, desc=f"Epoch {epoch}")
        for batch_idx, (states, voi_true, beneficial_true) in enumerate(pbar):
            states = states.to(self.device)
            voi_true = voi_true.to(self.device)
            beneficial_true = beneficial_true.to(self.device)
            
            self.optimizer.zero_grad()
            
            # Forward pass
            outputs = self.model(states)
            voi_pred = outputs['voi_prediction']
            beneficial_pred = outputs['beneficial_probability'].squeeze()
            
            # Compute losses
            l1_loss = nn.L1Loss()(voi_pred, voi_true)
            bce_loss = nn.BCELoss()(beneficial_pred, beneficial_true)
            
            total_batch_loss = self.voi_l1_weight * l1_loss + self.voi_bce_weight * bce_loss
            
            # Backward pass
            total_batch_loss.backward()
            self.optimizer.step()
            
            # Track losses
            total_loss += total_batch_loss.item()
            voi_l1_loss += l1_loss.item()
            beneficial_bce_loss += bce_loss.item()
            
            # Update progress bar
            if batch_idx % 100 == 0:
                pbar.set_postfix({
                    'Loss': f'{total_batch_loss.item():.4f}',
                    'VOI_L1': f'{l1_loss.item():.4f}',
                    'BCE': f'{bce_loss.item():.4f}'
                })
        
        return {
            'total_loss': total_loss / len(dataloader),
            'voi_l1_loss': voi_l1_loss / len(dataloader),
            'beneficial_bce_loss': beneficial_bce_loss / len(dataloader)
        }
    
    def validate(self, dataloader: DataLoader) -> Dict[str, float]:
        """Validate model performance."""
        self.model.eval()
        total_loss = 0.0
        voi_l1_loss = 0.0
        beneficial_bce_loss = 0.0
        
        with torch.no_grad():
            for states, voi_true, beneficial_true in dataloader:
                states = states.to(self.device)
                voi_true = voi_true.to(self.device)
                beneficial_true = beneficial_true.to(self.device)
                
                outputs = self.model(states)
                voi_pred = outputs['voi_prediction']
                beneficial_pred = outputs['beneficial_probability'].squeeze()
                
                l1_loss = nn.L1Loss()(voi_pred, voi_true)
                bce_loss = nn.BCELoss()(beneficial_pred, beneficial_true)
                
                total_batch_loss = self.voi_l1_weight * l1_loss + self.voi_bce_weight * bce_loss
                
                total_loss += total_batch_loss.item()
                voi_l1_loss += l1_loss.item()
                beneficial_bce_loss += bce_loss.item()
        
        return {
            'total_loss': total_loss / len(dataloader),
            'voi_l1_loss': voi_l1_loss / len(dataloader),
            'beneficial_bce_loss': beneficial_bce_loss / len(dataloader)
        }
    
    def train(self, epochs: int, output_dir: Path) -> Dict[str, Any]:
        """Main training loop."""
        logger.info(f"Starting VOI head training for {epochs} epochs")
        
        # Create mock dataset (in practice, load from actual floor traces)
        full_dataset = self._create_mock_dataset(size=50000)
        
        # Train/validation split
        train_size = int(0.8 * len(full_dataset))
        val_size = len(full_dataset) - train_size
        train_dataset, val_dataset = torch.utils.data.random_split(
            full_dataset, [train_size, val_size]
        )
        
        # Data loaders
        train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=4)
        val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=4)
        
        # Training history
        history = {
            'train_loss': [],
            'val_loss': [],
            'train_voi_l1': [],
            'val_voi_l1': [],
            'train_beneficial_bce': [],
            'val_beneficial_bce': []
        }
        
        best_val_loss = float('inf')
        patience = 5
        patience_counter = 0
        
        for epoch in range(epochs):
            # Training
            train_metrics = self.train_epoch(train_loader, epoch)
            
            # Validation
            val_metrics = self.validate(val_loader)
            
            # Log metrics
            logger.info(f"Epoch {epoch}: Train Loss={train_metrics['total_loss']:.4f}, "
                       f"Val Loss={val_metrics['total_loss']:.4f}")
            
            # Save metrics
            history['train_loss'].append(train_metrics['total_loss'])
            history['val_loss'].append(val_metrics['total_loss'])
            history['train_voi_l1'].append(train_metrics['voi_l1_loss'])
            history['val_voi_l1'].append(val_metrics['voi_l1_loss'])
            history['train_beneficial_bce'].append(train_metrics['beneficial_bce_loss'])
            history['val_beneficial_bce'].append(val_metrics['beneficial_bce_loss'])
            
            # Early stopping
            if val_metrics['total_loss'] < best_val_loss:
                best_val_loss = val_metrics['total_loss']
                patience_counter = 0
                
                # Save best model
                voi_head_path = output_dir / "voi_head.pt"
                torch.save(self.model.voi_head.state_dict(), voi_head_path)
                logger.info(f"Saved best VOI head to {voi_head_path}")
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    logger.info(f"Early stopping at epoch {epoch}")
                    break
        
        # Save training history
        history_path = output_dir / "voi_training_history.json"
        with open(history_path, 'w') as f:
            json.dump(history, f, indent=2)
        
        logger.info("VOI head training complete!")
        
        return {
            'final_train_loss': history['train_loss'][-1],
            'final_val_loss': history['val_loss'][-1],
            'best_val_loss': best_val_loss,
            'epochs_trained': len(history['train_loss'])
        }


def main():
    parser = argparse.ArgumentParser(description="Fine-tune VOI head for LRM V5 matrix A2 variants")
    parser.add_argument("--config", required=True, help="Training configuration file")
    parser.add_argument("--epochs", type=int, default=20000, help="Number of training epochs")
    parser.add_argument("--base-model", required=True, help="Path to base LRM model (backbone)")
    
    args = parser.parse_args()
    
    # Load configuration
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Create output directory
    output_dir = Path(config['outputs']['model_dir'])
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize trainer
    trainer = VOIHeadTrainer(config, args.base_model)
    
    # Train VOI head
    results = trainer.train(args.epochs, output_dir)
    
    # Save training summary
    summary = {
        'variant': config.get('variant', 'unknown'),
        'training_config': {
            'voi_l1_weight': config['losses']['voi_l1_weight'],
            'voi_bce_weight': config['losses'].get('voi_bce_weight', 0.0),
            'epochs': args.epochs,
            'base_model': args.base_model
        },
        'training_results': results,
        'output_dir': str(output_dir)
    }
    
    summary_path = output_dir / "voi_training_summary.json"
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    logger.info(f"Training summary saved to {summary_path}")
    
    print(f"✅ VOI head training complete!")
    print(f"📁 Model saved to: {output_dir}")
    print(f"📊 Final validation loss: {results['best_val_loss']:.4f}")


if __name__ == "__main__":
    main()