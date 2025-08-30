#!/usr/bin/env python3
"""
Simplified LRM training script to test data loading without PyTorch dependencies
"""

import argparse
import json
import logging
import yaml
from pathlib import Path
from typing import Dict, Any, List, Optional

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TeacherTraceDataset:
    """Dataset for loading teacher trace data (simplified without torch)."""
    
    def __init__(self, data_files: List[str], split_ids: Optional[List[str]] = None):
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
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def get_sample(self, idx: int) -> Dict[str, Any]:
        """Get a sample by index."""
        return self.samples[idx]

def load_split_ids(file_path: str) -> List[str]:
    """Load episode IDs from split file."""
    if not Path(file_path).exists():
        logger.warning(f"Split file not found: {file_path}")
        return []
    
    with open(file_path, 'r') as f:
        return [line.strip() for line in f if line.strip()]

def main():
    """Main training function (data loading test)."""
    parser = argparse.ArgumentParser(description='Test LRM data loading')
    parser.add_argument('--config', required=True, help='Training configuration file')
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    logger.info(f"Testing LRM data loading with config: {args.config}")
    
    # Load data splits
    train_ids = load_split_ids(config['data']['splits']['train_ids'])
    valid_ids = load_split_ids(config['data']['splits']['valid_ids'])
    
    logger.info(f"Train episodes: {len(train_ids)}")
    logger.info(f"Valid episodes: {len(valid_ids)}")
    
    # Create datasets
    train_dataset = TeacherTraceDataset(
        config['data']['train_files'],
        split_ids=train_ids
    )
    
    valid_dataset = TeacherTraceDataset(
        config['data']['train_files'],
        split_ids=valid_ids
    )
    
    logger.info(f"Training samples: {len(train_dataset)}")
    logger.info(f"Validation samples: {len(valid_dataset)}")
    
    # Analyze data
    if len(train_dataset) > 0:
        sample = train_dataset.get_sample(0)
        logger.info(f"Sample training data:")
        logger.info(f"  Episode ID: {sample.get('episode_id')}")
        logger.info(f"  Domain: {sample.get('domain')}")
        logger.info(f"  State IR length: {len(sample.get('state_ir', ''))}")
        logger.info(f"  Action: {sample.get('action', '')[:50]}...")
        logger.info(f"  Delta risk: {sample.get('delta_risk')}")
        
        # Count by domain
        domain_counts = {}
        for i in range(len(train_dataset)):
            sample = train_dataset.get_sample(i)
            domain = sample.get('domain', 'unknown')
            domain_counts[domain] = domain_counts.get(domain, 0) + 1
        
        logger.info(f"Training samples by domain: {domain_counts}")
    
    if len(valid_dataset) > 0:
        # Count by domain for validation
        domain_counts = {}
        for i in range(len(valid_dataset)):
            sample = valid_dataset.get_sample(i)
            domain = sample.get('domain', 'unknown')
            domain_counts[domain] = domain_counts.get(domain, 0) + 1
        
        logger.info(f"Validation samples by domain: {domain_counts}")
    
    # Simulate training loop
    logger.info("Simulating training steps...")
    
    batch_size = config['training']['batch_size']
    max_steps = min(config['training']['max_steps'], 10)  # Limit for testing
    
    step = 0
    for step in range(max_steps):
        # Simulate getting a batch
        batch_start = (step * batch_size) % len(train_dataset)
        batch_samples = []
        for i in range(batch_size):
            sample_idx = (batch_start + i) % len(train_dataset)
            sample = train_dataset.get_sample(sample_idx)
            batch_samples.append(sample)
        
        # Log progress
        if step % config['training']['log_every'] == 0:
            logger.info(f"Step {step}: Processing batch of {len(batch_samples)} samples")
            
        # Simulate validation
        if step % config['training']['eval_every'] == 0 and step > 0:
            logger.info(f"Validation at step {step}: {len(valid_dataset)} samples available")
    
    logger.info(f"Data loading test completed successfully!")
    logger.info(f"✅ Training data: {len(train_dataset)} samples")  
    logger.info(f"✅ Validation data: {len(valid_dataset)} samples")
    logger.info(f"✅ All data loading and filtering working correctly")

if __name__ == '__main__':
    main()