#!/usr/bin/env python3
"""
Test data loading without PyTorch dependencies
"""

import json
import yaml
from pathlib import Path

def load_split_ids(file_path: str):
    """Load episode IDs from split file."""
    if not Path(file_path).exists():
        print(f"Split file not found: {file_path}")
        return []
    
    with open(file_path, 'r') as f:
        return [line.strip() for line in f if line.strip()]

def load_samples_from_files(data_files, split_ids=None):
    """Load samples from JSONL files with optional filtering."""
    all_samples = []
    
    for file_path in data_files:
        if not Path(file_path).exists():
            print(f"Data file not found: {file_path}")
            continue
            
        print(f"Loading from {file_path}...")
        file_samples = 0
        with open(file_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    sample = json.loads(line)
                    all_samples.append(sample)
                    file_samples += 1
                except json.JSONDecodeError as e:
                    print(f"Invalid JSON in {file_path}: {e}")
                    continue
        print(f"  Loaded {file_samples} samples from {file_path}")
    
    print(f"Total samples loaded: {len(all_samples)}")
    
    # Filter by split if provided
    if split_ids:
        split_set = set(split_ids)
        print(f"Filtering by split IDs ({len(split_set)} IDs)...")
        
        # Check some episode IDs for debugging
        sample_episode_ids = [s.get('episode_id', 'NO_ID') for s in all_samples[:10]]
        print(f"Sample episode IDs from data: {sample_episode_ids[:5]}")
        print(f"Sample split IDs: {list(split_set)[:5]}")
        
        filtered_samples = [s for s in all_samples if s.get('episode_id') in split_set]
        print(f"Samples after filtering: {len(filtered_samples)}")
        
        return filtered_samples
    
    return all_samples

def validate_sample(sample):
    """Validate that sample has required fields."""
    required_fields = ['state_ir', 'action', 'risk_before', 'risk_after', 'delta_risk']
    for field in required_fields:
        if field not in sample:
            return False, f"Missing field: {field}"
    
    # Validate delta_risk consistency
    expected_delta = sample['risk_before'] - sample['risk_after']
    if abs(sample['delta_risk'] - expected_delta) > 1e-6:
        return False, f"Inconsistent delta_risk: {sample['delta_risk']} != {expected_delta}"
    
    if sample['delta_risk'] < 0:
        return False, f"Negative delta_risk: {sample['delta_risk']}"
    
    return True, "Valid"

def main():
    """Test the data loading logic"""
    print("Testing data loading logic...")
    
    # Load config
    with open('configs/lrm_train.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Load splits
    train_ids = load_split_ids(config['data']['splits']['train_ids'])
    valid_ids = load_split_ids(config['data']['splits']['valid_ids'])
    
    print(f"Train episode IDs: {len(train_ids)}")
    print(f"Valid episode IDs: {len(valid_ids)}")
    
    # Load training data
    train_files = config['data']['train_files']
    print(f"Train files: {train_files}")
    
    train_samples = load_samples_from_files(train_files, train_ids)
    valid_samples = load_samples_from_files(train_files, valid_ids)
    
    print(f"\nAfter filtering:")
    print(f"Train samples: {len(train_samples)}")
    print(f"Valid samples: {len(valid_samples)}")
    
    # Validate samples
    valid_train = 0
    invalid_train = 0
    for i, sample in enumerate(train_samples):
        is_valid, reason = validate_sample(sample)
        if is_valid:
            valid_train += 1
        else:
            invalid_train += 1
            if invalid_train <= 5:  # Show first 5 invalid samples
                print(f"Invalid train sample {i}: {reason}")
    
    valid_valid = 0
    invalid_valid = 0
    for i, sample in enumerate(valid_samples):
        is_valid, reason = validate_sample(sample)
        if is_valid:
            valid_valid += 1
        else:
            invalid_valid += 1
            if invalid_valid <= 5:  # Show first 5 invalid samples
                print(f"Invalid valid sample {i}: {reason}")
    
    print(f"\nValidation results:")
    print(f"Valid train samples: {valid_train}/{len(train_samples)}")
    print(f"Valid validation samples: {valid_valid}/{len(valid_samples)}")
    
    if len(train_samples) == 0:
        print("ERROR: No training samples loaded!")
        
        # Debug: Check if any episode IDs match
        all_samples_no_filter = load_samples_from_files(train_files, split_ids=None)
        if all_samples_no_filter:
            print("\nDebugging episode ID mismatch:")
            data_episode_ids = set(s.get('episode_id') for s in all_samples_no_filter[:100])
            train_id_set = set(train_ids[:20])
            
            print(f"Sample data episode IDs: {list(data_episode_ids)[:5]}")
            print(f"Sample train split IDs: {list(train_id_set)[:5]}")
            
            intersection = data_episode_ids & train_id_set
            print(f"Intersection: {list(intersection)[:5]}")
    
    print(f"\nData loading test complete!")

if __name__ == '__main__':
    main()