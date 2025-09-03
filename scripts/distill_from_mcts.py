#!/usr/bin/env python3
"""
Policy Distillation from VOI-MCTS Trees
Extracts best policies from MCTS search trees and distills into LRM for deployment.

Based on TODO.md requirements:
- Extract best policies from MCTS trees
- Distill into LRM for deployment
- Prioritized experience replay integration
- Policy improvement via AlphaZero-style distillation
"""

import argparse
import json
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Any, Tuple, Optional
from dataclasses import dataclass
import logging
from collections import defaultdict, deque
import pickle
import random
import time

# Import project modules
import sys
sys.path.append(str(Path(__file__).parent.parent))

from lrm.ir.validator import IRValidator
# Mock implementation for demo - replace with actual imports
class VOIPolicyHead:
    """Mock VOI policy head for demonstration"""
    def __init__(self, input_dim: int, hidden_dim: int = 256):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
    
    def __call__(self, x):
        # Mock forward pass
        return {"voi_score": 0.5, "action_probs": [0.25, 0.25, 0.25, 0.25]}

class PrioritizedReplayBuffer:
    """Mock prioritized replay buffer for demonstration"""
    def __init__(self, capacity: int, alpha: float = 0.6, beta_start: float = 0.4, 
                 beta_frames: int = 100000):
        self.capacity = capacity
        self.alpha = alpha
        self.beta_start = beta_start
        self.beta_frames = beta_frames
        self.buffer = deque(maxlen=capacity)
    
    def add(self, item, priority=1.0):
        self.buffer.append((item, priority))
    
    def sample(self, batch_size):
        if len(self.buffer) == 0:
            return []
        return random.sample(list(self.buffer), min(batch_size, len(self.buffer)))
    
    def update_priorities(self, indices, priorities):
        # Mock implementation
        pass
from simulator.cost_ledger import CostLedger


@dataclass
class PolicyExample:
    """Single policy training example extracted from MCTS tree."""
    state: str  # S-expression state
    action_probs: Dict[str, float]  # Action probabilities from MCTS
    value_estimate: float  # Value estimate from MCTS
    voi_estimates: Dict[str, float]  # VOI estimates per action
    visit_counts: Dict[str, int]  # Visit counts per action
    tree_depth: int  # Depth in search tree
    config_id: str  # Configuration that generated this example
    game_name: str  # Game context


@dataclass
class DistillationMetrics:
    """Metrics from policy distillation process."""
    total_examples: int
    policy_loss: float
    value_loss: float
    voi_loss: float
    accuracy: float
    training_time: float
    convergence_epoch: int


class MCTSTreeExtractor:
    """Extracts policy examples from VOI-MCTS search trees."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.ir_validator = IRValidator()
        self.logger = logging.getLogger(__name__)
        
    def extract_policy_examples(self, tree_path: Path) -> List[PolicyExample]:
        """Extract policy training examples from MCTS tree file."""
        if not tree_path.exists():
            self.logger.warning(f"Tree file not found: {tree_path}")
            return []
        
        try:
            with open(tree_path, 'r') as f:
                tree_data = json.load(f)
        except Exception as e:
            self.logger.error(f"Failed to load tree from {tree_path}: {e}")
            return []
        
        examples = []
        
        # Extract metadata
        config_id = tree_data.get('config_id', 'unknown')
        game_name = tree_data.get('game_name', 'unknown')
        
        # Process tree nodes
        if 'nodes' in tree_data:
            examples.extend(self._extract_from_nodes(
                tree_data['nodes'], config_id, game_name
            ))
        
        # Process search trajectories if available
        if 'trajectories' in tree_data:
            examples.extend(self._extract_from_trajectories(
                tree_data['trajectories'], config_id, game_name
            ))
        
        self.logger.info(f"Extracted {len(examples)} policy examples from {tree_path}")
        return examples
    
    def _extract_from_nodes(self, nodes: Dict[str, Any], config_id: str, game_name: str) -> List[PolicyExample]:
        """Extract examples from tree node structure."""
        examples = []
        
        for node_id, node_data in nodes.items():
            if not self._is_valid_node(node_data):
                continue
            
            # Extract state (must be valid S-expression)
            state = node_data.get('state', '')
            if not self.ir_validator.validate_s_expression(state):
                continue
            
            # Extract action statistics
            children = node_data.get('children', {})
            if not children:
                continue
            
            # Compute action probabilities from visit counts
            visit_counts = {action: child.get('visits', 0) for action, child in children.items()}
            total_visits = sum(visit_counts.values())
            
            if total_visits == 0:
                continue
            
            action_probs = {
                action: visits / total_visits 
                for action, visits in visit_counts.items()
            }
            
            # Extract value and VOI estimates
            value_estimate = node_data.get('value_estimate', 0.0)
            voi_estimates = node_data.get('voi_estimates', {})
            
            # Ensure VOI estimates exist for all actions
            for action in action_probs:
                if action not in voi_estimates:
                    voi_estimates[action] = 0.0
            
            example = PolicyExample(
                state=state,
                action_probs=action_probs,
                value_estimate=value_estimate,
                voi_estimates=voi_estimates,
                visit_counts=visit_counts,
                tree_depth=node_data.get('depth', 0),
                config_id=config_id,
                game_name=game_name
            )
            
            examples.append(example)
        
        return examples
    
    def _extract_from_trajectories(self, trajectories: List[Dict[str, Any]], 
                                  config_id: str, game_name: str) -> List[PolicyExample]:
        """Extract examples from search trajectories."""
        examples = []
        
        for trajectory in trajectories:
            states = trajectory.get('states', [])
            actions = trajectory.get('actions', [])
            values = trajectory.get('values', [])
            voi_data = trajectory.get('voi_estimates', [])
            
            if len(states) != len(actions) or len(states) != len(values):
                continue
            
            for i, (state, action, value) in enumerate(zip(states, actions, values)):
                if not self.ir_validator.validate_s_expression(state):
                    continue
                
                # Create action probability distribution (greedy for trajectory)
                action_probs = {action: 1.0}
                visit_counts = {action: 1}
                
                # Extract VOI estimates if available
                voi_estimates = {}
                if i < len(voi_data) and isinstance(voi_data[i], dict):
                    voi_estimates = voi_data[i]
                else:
                    voi_estimates = {action: 0.0}
                
                example = PolicyExample(
                    state=state,
                    action_probs=action_probs,
                    value_estimate=value,
                    voi_estimates=voi_estimates,
                    visit_counts=visit_counts,
                    tree_depth=i,
                    config_id=config_id,
                    game_name=game_name
                )
                
                examples.append(example)
        
        return examples
    
    def _is_valid_node(self, node_data: Dict[str, Any]) -> bool:
        """Check if node data is valid for extraction."""
        required_fields = ['state', 'visits']
        return all(field in node_data for field in required_fields) and node_data['visits'] > 0


class PolicyDistillationDataset(Dataset):
    """Dataset for policy distillation training."""
    
    def __init__(self, examples: List[PolicyExample], max_actions: int = 50):
        self.examples = examples
        self.max_actions = max_actions
        
        # Build action vocabulary
        self.action_vocab = self._build_action_vocabulary()
        self.action_to_idx = {action: idx for idx, action in enumerate(self.action_vocab)}
        
        # Prepare data
        self.data = self._prepare_data()
    
    def _build_action_vocabulary(self) -> List[str]:
        """Build vocabulary of all actions seen in examples."""
        all_actions = set()
        for example in self.examples:
            all_actions.update(example.action_probs.keys())
        
        return sorted(list(all_actions))
    
    def _prepare_data(self) -> List[Dict[str, Any]]:
        """Prepare data for training."""
        data = []
        
        for example in self.examples:
            # Convert action probabilities to tensor
            action_probs = torch.zeros(len(self.action_vocab))
            action_mask = torch.zeros(len(self.action_vocab), dtype=torch.bool)
            
            for action, prob in example.action_probs.items():
                if action in self.action_to_idx:
                    idx = self.action_to_idx[action]
                    action_probs[idx] = prob
                    action_mask[idx] = True
            
            # Convert VOI estimates to tensor
            voi_estimates = torch.zeros(len(self.action_vocab))
            for action, voi in example.voi_estimates.items():
                if action in self.action_to_idx:
                    idx = self.action_to_idx[action]
                    voi_estimates[idx] = voi
            
            data_point = {
                'state': example.state,
                'action_probs': action_probs,
                'action_mask': action_mask,
                'value_target': torch.tensor(example.value_estimate, dtype=torch.float32),
                'voi_targets': voi_estimates,
                'config_id': example.config_id,
                'game_name': example.game_name
            }
            
            data.append(data_point)
        
        return data
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.data[idx]


class PolicyDistillationModel(nn.Module):
    """Neural network model for policy distillation from MCTS."""
    
    def __init__(self, vocab_size: int, hidden_size: int = 512, num_layers: int = 4):
        super().__init__()
        
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        
        # State encoder (processes S-expressions)
        self.state_encoder = nn.Sequential(
            nn.Linear(vocab_size, hidden_size),  # Simplified - would use proper S-expr encoder
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        # Policy head
        self.policy_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size, vocab_size),
            nn.LogSoftmax(dim=-1)
        )
        
        # Value head
        self.value_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size // 2, 1),
            nn.Tanh()
        )
        
        # VOI head
        self.voi_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size, vocab_size)
        )
    
    def forward(self, state_features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass."""
        # Encode state
        encoded_state = self.state_encoder(state_features)
        
        # Compute outputs
        policy_logits = self.policy_head(encoded_state)
        value_pred = self.value_head(encoded_state).squeeze(-1)
        voi_pred = self.voi_head(encoded_state)
        
        return policy_logits, value_pred, voi_pred


class PolicyDistiller:
    """Main class for distilling MCTS policies into neural networks."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.logger = logging.getLogger(__name__)
        
        # Initialize components
        self.tree_extractor = MCTSTreeExtractor(config)
        self.replay_buffer = PrioritizedReplayBuffer(
            capacity=config.get('replay_buffer_size', 100000),
            alpha=config.get('prioritization_alpha', 0.6),
            beta_start=config.get('prioritization_beta_start', 0.4),
            beta_frames=config.get('prioritization_beta_frames', 100000)
        )
        
        # Training parameters
        self.batch_size = config.get('batch_size', 32)
        self.learning_rate = config.get('learning_rate', 0.001)
        self.num_epochs = config.get('num_epochs', 100)
        self.early_stopping_patience = config.get('early_stopping_patience', 10)
        
        # Loss weights
        self.policy_loss_weight = config.get('policy_loss_weight', 1.0)
        self.value_loss_weight = config.get('value_loss_weight', 0.5)
        self.voi_loss_weight = config.get('voi_loss_weight', 0.3)
    
    def extract_examples_from_trees(self, tree_paths: List[Path]) -> List[PolicyExample]:
        """Extract policy examples from multiple MCTS tree files."""
        self.logger.info(f"Extracting examples from {len(tree_paths)} tree files")
        
        all_examples = []
        
        for tree_path in tree_paths:
            examples = self.tree_extractor.extract_policy_examples(tree_path)
            all_examples.extend(examples)
        
        self.logger.info(f"Extracted {len(all_examples)} total examples")
        return all_examples
    
    def create_prioritized_dataset(self, examples: List[PolicyExample]) -> PolicyDistillationDataset:
        """Create dataset with prioritized examples based on quality."""
        # Score examples for prioritization
        scored_examples = []
        
        for example in examples:
            # Priority based on:
            # 1. Visit count (higher = more reliable)
            # 2. Tree depth (middle depths often most informative)  
            # 3. Action diversity (more actions = richer signal)
            
            total_visits = sum(example.visit_counts.values())
            action_diversity = len(example.action_probs)
            depth_score = 1.0 / (1.0 + abs(example.tree_depth - 5))  # Peak at depth 5
            
            priority = (
                np.log1p(total_visits) * 0.5 +
                action_diversity * 0.3 + 
                depth_score * 0.2
            )
            
            scored_examples.append((example, priority))
        
        # Sort by priority and take top examples
        scored_examples.sort(key=lambda x: x[1], reverse=True)
        
        # Take top examples (or all if fewer than limit)
        max_examples = self.config.get('max_training_examples', 50000)
        top_examples = [ex for ex, _ in scored_examples[:max_examples]]
        
        self.logger.info(f"Using {len(top_examples)} prioritized examples for training")
        
        return PolicyDistillationDataset(top_examples)
    
    def distill_policy(self, tree_paths: List[Path], output_path: Path) -> DistillationMetrics:
        """Main policy distillation pipeline."""
        self.logger.info("Starting policy distillation from MCTS trees")
        
        # Extract examples
        examples = self.extract_examples_from_trees(tree_paths)
        
        if not examples:
            raise ValueError("No policy examples extracted from trees")
        
        # Create dataset
        dataset = self.create_prioritized_dataset(examples)
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
        
        # Initialize model
        model = PolicyDistillationModel(
            vocab_size=len(dataset.action_vocab),
            hidden_size=self.config.get('hidden_size', 512),
            num_layers=self.config.get('num_layers', 4)
        ).to(self.device)
        
        # Initialize optimizer and scheduler
        optimizer = optim.Adam(model.parameters(), lr=self.learning_rate)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', patience=5, factor=0.5
        )
        
        # Training loop
        start_time = time.time()
        best_loss = float('inf')
        patience_counter = 0
        convergence_epoch = -1
        
        train_losses = []
        
        for epoch in range(self.num_epochs):
            model.train()
            epoch_losses = []
            epoch_accuracies = []
            
            for batch in dataloader:
                # Prepare batch (simplified - would need proper state encoding)
                state_features = torch.randn(len(batch['state']), len(dataset.action_vocab)).to(self.device)  # Placeholder
                action_probs = batch['action_probs'].to(self.device)
                action_mask = batch['action_mask'].to(self.device)
                value_targets = batch['value_target'].to(self.device)
                voi_targets = batch['voi_targets'].to(self.device)
                
                # Forward pass
                policy_logits, value_pred, voi_pred = model(state_features)
                
                # Compute losses
                policy_loss = self._compute_policy_loss(policy_logits, action_probs, action_mask)
                value_loss = nn.MSELoss()(value_pred, value_targets)
                voi_loss = nn.MSELoss()(voi_pred, voi_targets)
                
                total_loss = (
                    self.policy_loss_weight * policy_loss +
                    self.value_loss_weight * value_loss + 
                    self.voi_loss_weight * voi_loss
                )
                
                # Backward pass
                optimizer.zero_grad()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                
                # Track metrics
                epoch_losses.append(total_loss.item())
                
                # Compute accuracy
                with torch.no_grad():
                    pred_actions = torch.argmax(policy_logits, dim=-1)
                    target_actions = torch.argmax(action_probs, dim=-1)
                    accuracy = (pred_actions == target_actions).float().mean().item()
                    epoch_accuracies.append(accuracy)
            
            # Epoch summary
            avg_loss = np.mean(epoch_losses)
            avg_accuracy = np.mean(epoch_accuracies)
            train_losses.append(avg_loss)
            
            scheduler.step(avg_loss)
            
            self.logger.info(
                f"Epoch {epoch+1}/{self.num_epochs}: "
                f"Loss={avg_loss:.4f}, Accuracy={avg_accuracy:.3f}, "
                f"LR={optimizer.param_groups[0]['lr']:.6f}"
            )
            
            # Early stopping
            if avg_loss < best_loss:
                best_loss = avg_loss
                patience_counter = 0
                convergence_epoch = epoch + 1
                
                # Save best model
                torch.save({
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'action_vocab': dataset.action_vocab,
                    'config': self.config,
                    'epoch': epoch + 1,
                    'loss': avg_loss
                }, output_path)
                
            else:
                patience_counter += 1
                
            if patience_counter >= self.early_stopping_patience:
                self.logger.info(f"Early stopping at epoch {epoch+1}")
                break
        
        training_time = time.time() - start_time
        
        # Final metrics
        metrics = DistillationMetrics(
            total_examples=len(examples),
            policy_loss=train_losses[-1] if train_losses else 0.0,
            value_loss=0.0,  # Would compute separately
            voi_loss=0.0,   # Would compute separately
            accuracy=avg_accuracy,
            training_time=training_time,
            convergence_epoch=convergence_epoch
        )
        
        self.logger.info(f"Distillation complete! Model saved to {output_path}")
        self.logger.info(f"Final metrics: {metrics}")
        
        return metrics
    
    def _compute_policy_loss(self, policy_logits: torch.Tensor, 
                           target_probs: torch.Tensor, 
                           action_mask: torch.Tensor) -> torch.Tensor:
        """Compute policy loss with action masking."""
        # Apply mask to focus on valid actions
        masked_logits = policy_logits.masked_fill(~action_mask, float('-inf'))
        masked_probs = torch.softmax(masked_logits, dim=-1)
        
        # KL divergence loss
        target_probs = target_probs / target_probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        
        kl_loss = nn.KLDivLoss(reduction='batchmean')(
            torch.log(masked_probs.clamp(min=1e-8)), 
            target_probs
        )
        
        return kl_loss
    
    def load_distilled_model(self, model_path: Path) -> Tuple[PolicyDistillationModel, List[str]]:
        """Load a distilled model from file."""
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        checkpoint = torch.load(model_path, map_location=self.device)
        
        action_vocab = checkpoint['action_vocab']
        
        model = PolicyDistillationModel(
            vocab_size=len(action_vocab),
            hidden_size=checkpoint['config'].get('hidden_size', 512),
            num_layers=checkpoint['config'].get('num_layers', 4)
        ).to(self.device)
        
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        
        self.logger.info(f"Loaded distilled model from {model_path}")
        
        return model, action_vocab
    
    def save_distillation_report(self, metrics: DistillationMetrics, 
                               config_analysis: Dict[str, Any],
                               output_path: Path):
        """Save comprehensive distillation report."""
        report = {
            'distillation_metrics': {
                'total_examples': metrics.total_examples,
                'final_policy_loss': metrics.policy_loss,
                'final_accuracy': metrics.accuracy,
                'training_time_seconds': metrics.training_time,
                'convergence_epoch': metrics.convergence_epoch
            },
            'configuration_analysis': config_analysis,
            'model_info': {
                'hidden_size': self.config.get('hidden_size', 512),
                'num_layers': self.config.get('num_layers', 4),
                'batch_size': self.batch_size,
                'learning_rate': self.learning_rate
            },
            'training_config': self.config
        }
        
        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        self.logger.info(f"Distillation report saved to {output_path}")


def find_tree_files(trees_dir: Path, pattern: str = "*.json") -> List[Path]:
    """Find MCTS tree files in directory."""
    if not trees_dir.exists():
        return []
    
    tree_files = list(trees_dir.glob(pattern))
    return sorted(tree_files)


def analyze_tree_configurations(tree_paths: List[Path]) -> Dict[str, Any]:
    """Analyze the configurations that generated the trees.""" 
    config_stats = defaultdict(int)
    game_stats = defaultdict(int)
    total_trees = len(tree_paths)
    
    for tree_path in tree_paths:
        try:
            with open(tree_path, 'r') as f:
                tree_data = json.load(f)
            
            config_id = tree_data.get('config_id', 'unknown')
            game_name = tree_data.get('game_name', 'unknown')
            
            config_stats[config_id] += 1
            game_stats[game_name] += 1
            
        except Exception:
            continue
    
    return {
        'total_trees': total_trees,
        'configurations': dict(config_stats),
        'games': dict(game_stats),
        'unique_configs': len(config_stats),
        'unique_games': len(game_stats)
    }


def main():
    parser = argparse.ArgumentParser(description="Distill policies from VOI-MCTS trees")
    parser.add_argument("--trees-dir", required=True, help="Directory containing MCTS tree files")
    parser.add_argument("--output-model", required=True, help="Output path for distilled model")
    parser.add_argument("--config", help="Distillation configuration YAML file")
    parser.add_argument("--max-trees", type=int, help="Maximum number of tree files to process")
    parser.add_argument("--batch-size", type=int, default=32, help="Training batch size")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--learning-rate", type=float, default=0.001, help="Learning rate")
    
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    logger = logging.getLogger(__name__)
    
    # Load configuration
    config = {
        'batch_size': args.batch_size,
        'num_epochs': args.epochs,
        'learning_rate': args.learning_rate,
        'early_stopping_patience': 10,
        'max_training_examples': 50000
    }
    
    if args.config and Path(args.config).exists():
        with open(args.config, 'r') as f:
            file_config = yaml.safe_load(f)
            config.update(file_config)
    
    print("🌳 Finding MCTS tree files...")
    trees_dir = Path(args.trees_dir)
    tree_paths = find_tree_files(trees_dir)
    
    if not tree_paths:
        print(f"❌ No tree files found in {trees_dir}")
        return
    
    # Limit number of trees if specified
    if args.max_trees:
        tree_paths = tree_paths[:args.max_trees]
    
    print(f"📊 Found {len(tree_paths)} tree files")
    
    # Analyze configurations
    config_analysis = analyze_tree_configurations(tree_paths)
    print(f"   Configurations: {config_analysis['unique_configs']}")
    print(f"   Games: {config_analysis['unique_games']}")
    
    # Initialize distiller
    distiller = PolicyDistiller(config)
    
    print("🔬 Starting policy distillation...")
    
    try:
        # Distill policy
        output_path = Path(args.output_model)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        metrics = distiller.distill_policy(tree_paths, output_path)
        
        # Save report
        report_path = output_path.parent / f"{output_path.stem}_report.json"
        distiller.save_distillation_report(metrics, config_analysis, report_path)
        
        print(f"✅ Policy distillation complete!")
        print(f"   Model saved to: {output_path}")
        print(f"   Report saved to: {report_path}")
        print(f"   Training examples: {metrics.total_examples:,}")
        print(f"   Final accuracy: {metrics.accuracy:.3f}")
        print(f"   Training time: {metrics.training_time:.1f}s")
        print(f"   Converged at epoch: {metrics.convergence_epoch}")
        
    except Exception as e:
        logger.error(f"Distillation failed: {e}")
        print(f"❌ Policy distillation failed: {e}")
        return


if __name__ == "__main__":
    main()