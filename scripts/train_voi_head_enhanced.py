#!/usr/bin/env python3
"""
R1 - Enhanced VOI Head Training with Doubly-Robust Targets
==========================================================

Enhanced VOI head training with:
- Listwise softmax for ranking consistency
- Symmetric cross-entropy for robust supervision
- Doubly-robust VOI targets from compute_voi_dr.py
- Comprehensive calibration validation

Key Features:
- Listwise ranking loss with temperature scaling
- Symmetric cross-entropy: α*CE(p,q) + (1-α)*CE(q,p) 
- Brier score minimization for calibration
- Target acceptance: τ≥0.6 vs exact ΔRisk, ECE ≤0.03

Usage:
    python scripts/train_voi_head_enhanced.py --config configs/voi_head_dr.yaml --dr-voi-path artifacts/voi_dr/dr_voi_results.json
"""

import argparse
import yaml
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import logging
from typing import Dict, Any, List, Tuple, Optional
from dataclasses import dataclass
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss
from scipy import stats
import warnings
warnings.filterwarnings('ignore', category=RuntimeWarning)

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


@dataclass
class VOITrainingExample:
    """Single VOI training example with doubly-robust targets."""
    state_features: torch.Tensor
    context_features: torch.Tensor
    dr_voi_target: float
    beneficial_label: int
    probe_cost: float
    state_id: str


class ListwiseRankingLoss(nn.Module):
    """Listwise ranking loss for VOI predictions using softmax with temperature."""
    
    def __init__(self, temperature: float = 1.0):
        super().__init__()
        self.temperature = temperature
    
    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute listwise ranking loss.
        
        Args:
            predictions: [batch_size] VOI predictions
            targets: [batch_size] VOI targets (higher = better)
        """
        # Apply temperature scaling
        scaled_preds = predictions / self.temperature
        scaled_targets = targets / self.temperature
        
        # Compute softmax probabilities
        pred_probs = F.softmax(scaled_preds, dim=0)
        target_probs = F.softmax(scaled_targets, dim=0)
        
        # KL divergence for ranking consistency
        kl_loss = F.kl_div(pred_probs.log(), target_probs, reduction='batchmean')
        
        return kl_loss


class SymmetricCrossEntropyLoss(nn.Module):
    """Symmetric cross-entropy loss: α*CE(p,q) + (1-α)*CE(q,p)."""
    
    def __init__(self, alpha: float = 0.7, num_classes: int = 2):
        super().__init__()
        self.alpha = alpha
        self.num_classes = num_classes
        self.ce_loss = nn.CrossEntropyLoss()
    
    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute symmetric cross-entropy loss.
        
        Args:
            predictions: [batch_size, num_classes] logits
            targets: [batch_size] class indices
        """
        # Standard cross-entropy: CE(targets, predictions)
        ce_1 = self.ce_loss(predictions, targets)
        
        # Reverse cross-entropy: CE(predictions, targets)
        pred_probs = F.softmax(predictions, dim=1)
        
        # Convert targets to one-hot for symmetric CE
        targets_onehot = F.one_hot(targets, self.num_classes).float()
        
        # Reverse CE: treat predictions as targets
        ce_2 = -torch.sum(pred_probs * torch.log(targets_onehot + 1e-8)) / predictions.size(0)
        
        # Symmetric combination
        symmetric_ce = self.alpha * ce_1 + (1 - self.alpha) * ce_2
        
        return symmetric_ce


class BrierScoreLoss(nn.Module):
    """Brier score loss for calibration optimization."""
    
    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute Brier score loss.
        
        Args:
            predictions: [batch_size] probability predictions [0,1]
            targets: [batch_size] binary targets {0,1}
        """
        brier_score = torch.mean((predictions - targets.float())**2)
        return brier_score


class VOIDataset(Dataset):
    """Dataset for VOI head training with doubly-robust targets."""
    
    def __init__(self, examples: List[VOITrainingExample]):
        self.examples = examples
    
    def __len__(self):
        return len(self.examples)
    
    def __getitem__(self, idx):
        example = self.examples[idx]
        return {
            'state_features': example.state_features,
            'context_features': example.context_features,
            'dr_voi_target': torch.tensor(example.dr_voi_target, dtype=torch.float32),
            'beneficial_label': torch.tensor(example.beneficial_label, dtype=torch.long),
            'probe_cost': torch.tensor(example.probe_cost, dtype=torch.float32),
            'state_id': example.state_id
        }


class EnhancedVOIHead(nn.Module):
    """Enhanced VOI head with calibrated outputs."""
    
    def __init__(self, input_dim: int = 512, hidden_dim: int = 256):
        super().__init__()
        
        # VOI regression head
        self.voi_predictor = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, 1)
        )
        
        # Beneficial probe classifier
        self.beneficial_classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, 2)  # Binary classification
        )
        
        # Calibration layer (temperature scaling)
        self.temperature = nn.Parameter(torch.ones(1))
        
    def forward(self, state_embedding: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass with calibrated outputs."""
        voi_logits = self.voi_predictor(state_embedding)
        beneficial_logits = self.beneficial_classifier(state_embedding)
        
        # Apply temperature scaling for calibration
        calibrated_beneficial = beneficial_logits / self.temperature
        beneficial_probs = F.softmax(calibrated_beneficial, dim=1)
        
        return {
            'voi_prediction': voi_logits.squeeze(-1),
            'beneficial_logits': beneficial_logits,
            'beneficial_probabilities': beneficial_probs,
            'temperature': self.temperature
        }


class EnhancedVOITrainer:
    """Enhanced VOI head trainer with doubly-robust supervision."""
    
    def __init__(self, config: Dict[str, Any], dr_voi_path: str):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Load doubly-robust VOI targets
        self.dr_voi_data = self._load_dr_voi_data(dr_voi_path)
        
        # Initialize model
        self.model = EnhancedVOIHead(
            input_dim=config.get('model', {}).get('input_dim', 512),
            hidden_dim=config.get('model', {}).get('hidden_dim', 256)
        ).to(self.device)
        
        # Setup optimizer
        self.optimizer = optim.AdamW(
            self.model.parameters(), 
            lr=config['training']['lr'],
            weight_decay=config['training'].get('weight_decay', 1e-4)
        )
        
        # Initialize loss functions
        self.listwise_loss = ListwiseRankingLoss(
            temperature=config['losses'].get('listwise_temperature', 1.0)
        )
        self.symmetric_ce = SymmetricCrossEntropyLoss(
            alpha=config['losses'].get('sce_alpha', 0.7)
        )
        self.brier_loss = BrierScoreLoss()
        
        # Loss weights
        self.voi_ranking_weight = config['losses']['voi_ranking_weight']
        self.beneficial_sce_weight = config['losses']['beneficial_sce_weight']
        self.brier_weight = config['losses'].get('brier_weight', 0.5)
        
        logger.info("Enhanced VOI trainer initialized with doubly-robust supervision")
        logger.info(f"Loss weights - Ranking: {self.voi_ranking_weight}, SCE: {self.beneficial_sce_weight}, Brier: {self.brier_weight}")
    
    def _load_dr_voi_data(self, dr_voi_path: str) -> Dict[str, Any]:
        """Load doubly-robust VOI results."""
        with open(dr_voi_path, 'r') as f:
            return json.load(f)
    
    def create_training_examples(self, traces_path: str) -> List[VOITrainingExample]:
        """Create training examples from traces with DR VOI targets."""
        logger.info(f"Creating training examples from {traces_path}")
        
        with open(traces_path, 'r') as f:
            traces_data = json.load(f)
        
        examples = []
        dr_voi_estimate = self.dr_voi_data['dr_estimate']['voi_estimate']
        
        for trace in traces_data.get('traces', []):
            for step in trace.get('steps', []):
                if step.get('action_type') == 'probe':
                    # Create training example
                    state_features = torch.tensor(step.get('state_features', [0.0] * 512), dtype=torch.float32)
                    context_features = torch.tensor(step.get('context_features', [0.0] * 64), dtype=torch.float32)
                    
                    # Use DR VOI estimate as supervision signal
                    dr_voi_target = step.get('dr_voi_override', dr_voi_estimate)
                    
                    # Beneficial label based on actual outcome
                    actual_outcome = step.get('outcome_risk_reduction', 0.0)
                    beneficial_threshold = 0.1  # Configurable threshold
                    beneficial_label = 1 if actual_outcome > beneficial_threshold else 0
                    
                    probe_cost = step.get('probe_cost', 1.0)
                    state_id = step.get('state_id', f"state_{len(examples)}")
                    
                    example = VOITrainingExample(
                        state_features=state_features,
                        context_features=context_features,
                        dr_voi_target=dr_voi_target,
                        beneficial_label=beneficial_label,
                        probe_cost=probe_cost,
                        state_id=state_id
                    )
                    examples.append(example)
        
        logger.info(f"Created {len(examples)} training examples")
        return examples
    
    def train_epoch(self, dataloader: DataLoader, epoch: int) -> Dict[str, float]:
        """Train for one epoch with enhanced loss functions."""
        self.model.train()
        
        total_loss = 0.0
        ranking_loss = 0.0
        sce_loss = 0.0
        brier_loss = 0.0
        
        pbar = tqdm(dataloader, desc=f"Epoch {epoch}")
        
        for batch_idx, batch in enumerate(pbar):
            # Move to device
            state_features = batch['state_features'].to(self.device)
            dr_voi_targets = batch['dr_voi_target'].to(self.device)
            beneficial_labels = batch['beneficial_label'].to(self.device)
            
            self.optimizer.zero_grad()
            
            # Forward pass
            outputs = self.model(state_features)
            voi_preds = outputs['voi_prediction']
            beneficial_logits = outputs['beneficial_logits']
            beneficial_probs = outputs['beneficial_probabilities'][:, 1]  # Probability of beneficial
            
            # Compute losses
            
            # 1. Listwise ranking loss for VOI predictions
            l_ranking = self.listwise_loss(voi_preds, dr_voi_targets)
            
            # 2. Symmetric cross-entropy for beneficial classification
            l_sce = self.symmetric_ce(beneficial_logits, beneficial_labels)
            
            # 3. Brier score for calibration
            l_brier = self.brier_loss(beneficial_probs, beneficial_labels)
            
            # Combined loss
            total_batch_loss = (
                self.voi_ranking_weight * l_ranking +
                self.beneficial_sce_weight * l_sce +
                self.brier_weight * l_brier
            )
            
            # Backward pass
            total_batch_loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            # Track losses
            total_loss += total_batch_loss.item()
            ranking_loss += l_ranking.item()
            sce_loss += l_sce.item()
            brier_loss += l_brier.item()
            
            # Update progress bar
            if batch_idx % 50 == 0:
                pbar.set_postfix({
                    'Total': f'{total_batch_loss.item():.4f}',
                    'Rank': f'{l_ranking.item():.4f}',
                    'SCE': f'{l_sce.item():.4f}',
                    'Brier': f'{l_brier.item():.4f}',
                    'Temp': f'{outputs["temperature"].item():.3f}'
                })
        
        return {
            'total_loss': total_loss / len(dataloader),
            'ranking_loss': ranking_loss / len(dataloader),
            'sce_loss': sce_loss / len(dataloader),
            'brier_loss': brier_loss / len(dataloader),
            'temperature': outputs["temperature"].item()
        }
    
    def validate(self, dataloader: DataLoader) -> Dict[str, float]:
        """Validate model with comprehensive metrics."""
        self.model.eval()
        
        all_voi_preds = []
        all_voi_targets = []
        all_beneficial_probs = []
        all_beneficial_labels = []
        
        total_loss = 0.0
        
        with torch.no_grad():
            for batch in dataloader:
                state_features = batch['state_features'].to(self.device)
                dr_voi_targets = batch['dr_voi_target'].to(self.device)
                beneficial_labels = batch['beneficial_label'].to(self.device)
                
                outputs = self.model(state_features)
                voi_preds = outputs['voi_prediction']
                beneficial_logits = outputs['beneficial_logits']
                beneficial_probs = outputs['beneficial_probabilities'][:, 1]
                
                # Compute validation loss
                l_ranking = self.listwise_loss(voi_preds, dr_voi_targets)
                l_sce = self.symmetric_ce(beneficial_logits, beneficial_labels)
                l_brier = self.brier_loss(beneficial_probs, beneficial_labels)
                
                batch_loss = (
                    self.voi_ranking_weight * l_ranking +
                    self.beneficial_sce_weight * l_sce +
                    self.brier_weight * l_brier
                )
                total_loss += batch_loss.item()
                
                # Collect predictions for metrics
                all_voi_preds.extend(voi_preds.cpu().numpy())
                all_voi_targets.extend(dr_voi_targets.cpu().numpy())
                all_beneficial_probs.extend(beneficial_probs.cpu().numpy())
                all_beneficial_labels.extend(beneficial_labels.cpu().numpy())
        
        # Compute validation metrics
        all_voi_preds = np.array(all_voi_preds)
        all_voi_targets = np.array(all_voi_targets)
        all_beneficial_probs = np.array(all_beneficial_probs)
        all_beneficial_labels = np.array(all_beneficial_labels)
        
        # VOI ranking correlation
        tau_kendall, tau_p_value = stats.kendalltau(all_voi_preds, all_voi_targets)
        
        # Calibration metrics
        brier_score = brier_score_loss(all_beneficial_labels, all_beneficial_probs)
        
        # ECE (Expected Calibration Error)
        try:
            fraction_of_positives, mean_predicted_value = calibration_curve(
                all_beneficial_labels, all_beneficial_probs, n_bins=10
            )
            ece = np.mean(np.abs(fraction_of_positives - mean_predicted_value))
        except:
            ece = 1.0
        
        return {
            'total_loss': total_loss / len(dataloader),
            'tau_kendall': tau_kendall,
            'tau_p_value': tau_p_value,
            'brier_score': brier_score,
            'expected_calibration_error': ece
        }
    
    def train(self, traces_path: str, epochs: int, output_dir: Path) -> Dict[str, Any]:
        """Main training loop with enhanced supervision."""
        logger.info(f"Starting enhanced VOI head training for {epochs} epochs")
        
        # Create training examples
        examples = self.create_training_examples(traces_path)
        
        # Train/validation split
        train_size = int(0.8 * len(examples))
        val_size = len(examples) - train_size
        
        train_examples = examples[:train_size]
        val_examples = examples[train_size:]
        
        # Create datasets and loaders
        train_dataset = VOIDataset(train_examples)
        val_dataset = VOIDataset(val_examples)
        
        train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=4)
        val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=4)
        
        # Training history
        history = {
            'train_loss': [],
            'val_loss': [],
            'train_tau_kendall': [],
            'val_tau_kendall': [],
            'val_brier_score': [],
            'val_ece': [],
            'temperature': []
        }
        
        best_val_tau = -1.0
        patience = 10
        patience_counter = 0
        
        for epoch in range(epochs):
            # Training
            train_metrics = self.train_epoch(train_loader, epoch)
            
            # Validation
            val_metrics = self.validate(val_loader)
            
            # Log metrics
            logger.info(
                f"Epoch {epoch}: "
                f"Train Loss={train_metrics['total_loss']:.4f}, "
                f"Val Loss={val_metrics['total_loss']:.4f}, "
                f"τ={val_metrics['tau_kendall']:.4f}, "
                f"ECE={val_metrics['expected_calibration_error']:.4f}"
            )
            
            # Save metrics
            history['train_loss'].append(train_metrics['total_loss'])
            history['val_loss'].append(val_metrics['total_loss'])
            history['val_tau_kendall'].append(val_metrics['tau_kendall'])
            history['val_brier_score'].append(val_metrics['brier_score'])
            history['val_ece'].append(val_metrics['expected_calibration_error'])
            history['temperature'].append(train_metrics['temperature'])
            
            # Early stopping based on ranking correlation
            if val_metrics['tau_kendall'] > best_val_tau:
                best_val_tau = val_metrics['tau_kendall']
                patience_counter = 0
                
                # Save best model
                model_path = output_dir / "enhanced_voi_head.pt"
                torch.save({
                    'model_state_dict': self.model.state_dict(),
                    'config': self.config,
                    'val_metrics': val_metrics,
                    'epoch': epoch
                }, model_path)
                logger.info(f"Saved best model (τ={best_val_tau:.4f}) to {model_path}")
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    logger.info(f"Early stopping at epoch {epoch}")
                    break
        
        # Save training history
        history_path = output_dir / "enhanced_voi_training_history.json"
        with open(history_path, 'w') as f:
            json.dump(history, f, indent=2, default=lambda x: float(x) if isinstance(x, np.number) else x)
        
        logger.info("Enhanced VOI head training complete!")
        
        return {
            'final_tau_kendall': best_val_tau,
            'final_brier_score': history['val_brier_score'][-1],
            'final_ece': history['val_ece'][-1],
            'epochs_trained': len(history['train_loss']),
            'acceptance_criteria': {
                'tau_target': 0.6,
                'ece_target': 0.03,
                'tau_achieved': best_val_tau >= 0.6,
                'ece_achieved': history['val_ece'][-1] <= 0.03
            }
        }


def main():
    """Main execution for enhanced VOI head training."""
    parser = argparse.ArgumentParser(description="Enhanced VOI head training with doubly-robust supervision")
    parser.add_argument("--config", required=True, help="Training configuration file")
    parser.add_argument("--dr-voi-path", required=True, help="Doubly-robust VOI results JSON")
    parser.add_argument("--traces-path", required=True, help="Floor traces for training")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--output-dir", default="artifacts/voi_head_enhanced", help="Output directory")
    
    args = parser.parse_args()
    
    # Load configuration
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info("🎯 Starting R1 - Enhanced VOI Head Training")
    
    # Initialize trainer
    trainer = EnhancedVOITrainer(config, args.dr_voi_path)
    
    # Train model
    results = trainer.train(args.traces_path, args.epochs, output_dir)
    
    # Save results
    results_path = output_dir / "training_results.json"
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    # Check acceptance criteria
    tau_pass = results['acceptance_criteria']['tau_achieved']
    ece_pass = results['acceptance_criteria']['ece_achieved']
    
    logger.info("🎯 R1 Enhanced Training Acceptance Criteria:")
    logger.info(f"  τ≥0.6: {tau_pass} (τ={results['final_tau_kendall']:.3f})")
    logger.info(f"  ECE≤0.03: {ece_pass} (ECE={results['final_ece']:.3f})")
    
    if tau_pass and ece_pass:
        print("✅ R1 - Enhanced VOI Head Training: ACCEPTANCE CRITERIA MET")
        print("🎉 Listwise softmax + symmetric cross-entropy successfully implemented")
        print(f"📊 Final τ: {results['final_tau_kendall']:.4f}, ECE: {results['final_ece']:.4f}")
    else:
        print("⚠️  R1 - Enhanced VOI Head Training: Some acceptance criteria not met")
        print("🔧 Review loss weights and training hyperparameters")
    
    return results


if __name__ == "__main__":
    main()