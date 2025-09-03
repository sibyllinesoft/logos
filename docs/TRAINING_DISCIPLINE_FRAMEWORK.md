# Training Discipline Framework

A comprehensive system for enforcing training discipline in multi-stage LRM training with freeze maps, gradient monitoring, and fail-fast behavior.

## Overview

The Training Discipline Framework ensures proper parameter isolation across training stages while providing comprehensive monitoring and fail-fast behavior for training anomalies. It consists of four main components:

1. **Freeze Map System** - Stage-specific parameter isolation
2. **Gradient Monitor** - Real-time gradient flow analysis  
3. **Learning Rate Discipline** - Per-parameter-group LR validation
4. **Training Integration** - Seamless integration with existing LRM pipeline

## Key Features

### 🔒 Parameter Freeze Maps
- **Stage 1**: Freeze `encoder`, `decoder`, `backbone` - Only VOI head trains
- **Stage 2**: Freeze `encoder`, `decoder` - Train `voi_head` + `lora_*` adapters
- **Runtime Verification**: Ensure no forbidden parameters get non-zero gradients
- **Fail-Fast**: Automatic failure if freeze constraints are violated

### 📊 Gradient Monitoring
- **Per-Layer Norms**: Track gradient magnitude for every model layer
- **Anomaly Detection**: Detect gradient explosion (>100.0) and vanishing (<1e-6)
- **Persistent Storage**: Save to `artifacts/metrics/gradnorms_stage{1,2}.json`
- **Real-Time Analysis**: Monitor gradient flow during training

### 📈 Learning Rate Discipline  
- **Per-Parameter-Group**: Track learning rates for different parameter groups
- **Warmup Validation**: Ensure proper learning rate warmup schedules
- **Schedule Verification**: Validate cosine annealing with 1e-4 tolerance
- **Update Monitoring**: Assert non-zero parameter updates during training

### ⚡ Fail-Fast Behavior
- **Immediate Failure**: Stop training on freeze constraint violations
- **Gradient Anomalies**: Alert on extreme gradient values
- **Learning Rate Issues**: Detect zero or inconsistent learning rates
- **Parameter Stagnation**: Identify parameters that aren't updating

## Quick Start

### Stage 1 Training (VOI Head Only)

```python
from simulator.training_discipline import create_stage1_discipline_framework

# Create discipline framework
framework = create_stage1_discipline_framework(
    model=your_model,
    optimizer=your_optimizer,
    scheduler=your_scheduler,
    artifacts_dir="artifacts/metrics"
)

# Training loop
for batch in dataloader:
    optimizer.zero_grad()
    
    # Forward pass
    outputs = model(batch)
    loss = compute_loss(outputs, batch)
    loss.backward()
    
    # CRITICAL: Discipline check before optimizer step
    discipline_results = framework.step_discipline_check()
    
    # Will raise RuntimeError if freeze constraints violated
    optimizer.step()
    scheduler.step()
```

### Stage 2 Training (VOI Head + LoRA Adapters)

```python
from simulator.training_discipline import create_stage2_discipline_framework

# Create discipline framework for stage 2
framework = create_stage2_discipline_framework(
    model=your_model_with_lora,
    optimizer=your_optimizer,
    scheduler=your_scheduler,
    artifacts_dir="artifacts/metrics"
)

# Training loop (same pattern)
for batch in dataloader:
    optimizer.zero_grad()
    outputs = model(batch)
    loss = compute_loss(outputs, batch)
    loss.backward()
    
    discipline_results = framework.step_discipline_check()
    optimizer.step()
    scheduler.step()
```

## Architecture

### Core Components

```
TrainingDisciplineFramework
├── ParameterFreezeMap      # Enforce parameter isolation
├── GradientMonitor         # Track gradient statistics  
├── LearningRateDiscipline  # Validate learning rates
└── Integration Layer       # Coordinate all components
```

### Data Flow

```
Training Step
     │
     ▼
Forward Pass → Backward Pass → Gradient Computed
     │                              │
     ▼                              ▼
Discipline Check              ParameterFreezeMap
     │                       ├── Verify no forbidden gradients
     ▼                       └── Fail if violations found
GradientMonitor                     │
├── Record per-layer norms          ▼
├── Detect anomalies          LearningRateDiscipline
├── Save to artifacts         ├── Validate current learning rates
└── Alert on issues          ├── Check scheduler consistency
     │                       └── Monitor parameter updates
     ▼                              │
Optimizer Step ◄───────────────────┘
```

## Configuration

### Freeze Map Configuration

```python
from simulator.training_discipline import FreezeMapConfig

freeze_config = FreezeMapConfig(
    # Stage 1 settings
    stage_1_frozen=["encoder", "decoder", "backbone"],
    stage_1_trainable=["voi_head"],
    
    # Stage 2 settings  
    stage_2_frozen=["encoder", "decoder"],
    stage_2_trainable=["voi_head", "lora_"],
    
    # Verification settings
    gradient_check_interval=10,  # Check every N steps
    fail_on_forbidden_gradients=True,
    tolerance=1e-8
)
```

### Gradient Monitor Configuration

```python
from simulator.training_discipline import GradientMonitorConfig

gradient_config = GradientMonitorConfig(
    log_interval=10,      # Log every N steps
    save_interval=100,    # Save to disk every N steps
    
    # Anomaly detection thresholds
    grad_norm_explosion_threshold=100.0,
    grad_norm_vanishing_threshold=1e-6,
    
    # Storage settings
    artifacts_dir="artifacts/metrics",
    stage_1_filename="gradnorms_stage1.json",
    stage_2_filename="gradnorms_stage2.json",
    
    # Monitoring options
    monitor_layer_norms=True,
    monitor_parameter_groups=True,
    monitor_individual_params=False  # Can be expensive
)
```

### Learning Rate Configuration

```python
from simulator.training_discipline import LearningRateConfig

lr_config = LearningRateConfig(
    warmup_steps=100,
    cosine_schedule_tolerance=1e-4,
    
    # Validation settings
    check_interval=10,
    require_nonzero_updates=True,
    min_update_magnitude=1e-10,
    
    # Logging
    log_per_group_rates=True
)
```

## Integration with Existing Training

### Using the Integration Script

```bash
# Stage 1 training with discipline
python scripts/train_lrm_with_discipline.py \
    --config configs/lrm_v5_stage1_with_discipline.yaml \
    --stage 1 \
    --epochs 10

# Stage 2 training with discipline  
python scripts/train_lrm_with_discipline.py \
    --config configs/lrm_v5_stage2_with_discipline.yaml \
    --stage 2 \
    --epochs 15
```

### Modifying Existing Training Scripts

```python
# Add to your existing training script

from simulator.training_discipline import TrainingDisciplineFramework

# Initialize framework
framework = TrainingDisciplineFramework(
    model=model,
    optimizer=optimizer,
    scheduler=scheduler
)

# Begin training stage
framework.begin_stage(stage=1)  # or 2

# In your training loop, add ONE line:
for batch in dataloader:
    # ... existing training code ...
    loss.backward()
    
    # ADD THIS LINE - will fail fast on violations
    discipline_results = framework.step_discipline_check()
    
    optimizer.step()
    # ... rest of existing code ...
```

## Monitoring and Artifacts

### Generated Files

The framework automatically generates monitoring files:

```
artifacts/metrics/
├── gradnorms_stage1.json       # Stage 1 gradient statistics
├── gradnorms_stage2.json       # Stage 2 gradient statistics  
├── discipline_state_stage1.json # Complete framework state
├── discipline_state_stage2.json 
└── freeze_violations_stage*.jsonl # Any violations (should be empty!)
```

### Gradient Statistics Format

```json
{
  "step": 150,
  "stage": 1,
  "timestamp": 1672531200.0,
  "layer_norms": {
    "voi_head.0.weight": 0.0234,
    "voi_head.0.bias": 0.0012,
    "backbone.transformer.layers.0.attention.query.weight": 0.0
  },
  "parameter_group_norms": {
    "group_0": {
      "norm": 0.0234,
      "param_count": 1250,
      "lr": 0.0005
    }
  },
  "anomalies": [
    {
      "type": "gradient_vanishing",
      "parameter": "backbone.transformer.layers.0.attention.query.weight", 
      "grad_norm": 1e-8,
      "threshold": 1e-6
    }
  ]
}
```

### Discipline Summary

```python
# Get real-time discipline summary
summary = framework.get_discipline_summary()

print(f"Current stage: {summary['current_stage']}")
print(f"Total steps: {summary['total_steps']}")
print(f"Trainable params: {summary['freeze_map_status']['trainable_params']}")
print(f"Recent anomalies: {len(summary['recent_gradient_anomalies'])}")
```

## Best Practices

### 1. Always Use Discipline Checks

```python
# ✅ CORRECT - Discipline check before optimizer step
loss.backward()
discipline_results = framework.step_discipline_check()  # REQUIRED
optimizer.step()

# ❌ INCORRECT - No discipline check
loss.backward()
optimizer.step()  # May violate freeze constraints!
```

### 2. Handle Discipline Results

```python
discipline_results = framework.step_discipline_check()

# Log issues
if discipline_results['gradient_stats']['anomalies']:
    logger.warning(f"Gradient anomalies detected: {len(discipline_results['gradient_stats']['anomalies'])}")

# Handle freeze violations (will raise exception by default)
if discipline_results.get('freeze_verification'):
    if not discipline_results['freeze_verification']['constraint_satisfied']:
        logger.error("Freeze constraints violated - training will stop")
```

### 3. Monitor Artifacts Regularly

```python
# Check for gradient anomalies in artifacts
with open('artifacts/metrics/gradnorms_stage1.json', 'r') as f:
    gradient_history = json.load(f)

# Count recent anomalies
recent_steps = gradient_history[-100:]  # Last 100 steps
anomaly_count = sum(len(step['anomalies']) for step in recent_steps)

if anomaly_count > 10:
    logger.warning(f"High anomaly count: {anomaly_count} in last 100 steps")
```

### 4. Stage Transition Checklist

When transitioning from Stage 1 to Stage 2:

```python
# ✅ Proper stage transition
# 1. Complete stage 1 training
framework.save_discipline_state('artifacts/stage1_final_discipline.json')

# 2. Load stage 1 checkpoint and add LoRA adapters
model = load_checkpoint_and_add_lora(stage1_ckpt_path)

# 3. Create new optimizer for stage 2 parameters
stage2_params = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.AdamW(stage2_params, lr=2e-4)

# 4. Create new discipline framework for stage 2
framework = create_stage2_discipline_framework(model, optimizer, scheduler)

# 5. Begin stage 2 training
framework.begin_stage(2)
```

## Troubleshooting

### Common Issues

#### Freeze Constraint Violations

```python
RuntimeError: Freeze constraint violation: 3 parameters with forbidden gradients (max norm: 1.23e-02)
```

**Solution**: Check that your freeze patterns are correct:
```python
# Verify freeze map settings
print(f"Frozen patterns: {framework.freeze_map.config.stage_1_frozen}")
print(f"Trainable patterns: {framework.freeze_map.config.stage_1_trainable}")

# Check actual parameter status
for name, param in model.named_parameters():
    if param.requires_grad and any(pattern in name for pattern in ["encoder", "decoder"]):
        print(f"WARNING: {name} should be frozen but requires_grad=True")
```

#### Gradient Explosion

```
WARNING: Gradient anomalies detected: 5 gradient_explosion anomalies
```

**Solution**: Reduce learning rate or increase gradient clipping:
```python
# Reduce learning rate
for param_group in optimizer.param_groups:
    param_group['lr'] *= 0.5

# Increase gradient clipping
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
```

#### Parameter Not Updating

```
WARNING: 15 parameters not updating (magnitude < 1e-10)
```

**Solution**: Check learning rates and ensure gradients are flowing:
```python
# Check learning rates
for i, param_group in enumerate(optimizer.param_groups):
    print(f"Group {i} LR: {param_group['lr']}")

# Check gradient flow
for name, param in model.named_parameters():
    if param.requires_grad and param.grad is not None:
        print(f"{name}: grad_norm={param.grad.norm().item():.2e}")
```

### Debug Mode

Enable detailed debugging:

```python
import logging
logging.getLogger('simulator.training_discipline').setLevel(logging.DEBUG)

# This will log:
# - Every parameter freeze/unfreeze operation
# - Detailed gradient statistics  
# - Learning rate changes
# - Parameter update magnitudes
```

## Testing

Run the comprehensive test suite:

```bash
# Run all discipline tests
python -m pytest tests/test_training_discipline.py -v

# Run specific test categories
python -m pytest tests/test_training_discipline.py::TestParameterFreezeMap -v
python -m pytest tests/test_training_discipline.py::TestGradientMonitor -v
python -m pytest tests/test_training_discipline.py::TestLearningRateDiscipline -v
python -m pytest tests/test_training_discipline.py::TestTrainingDisciplineFramework -v

# Run integration scenarios
python -m pytest tests/test_training_discipline.py::TestIntegrationScenarios -v
```

## Performance Considerations

### Memory Usage

The gradient monitor stores gradient statistics in memory. For long training runs:

```python
# Reduce memory usage
gradient_config = GradientMonitorConfig(
    monitor_individual_params=False,  # Saves significant memory
    save_interval=50,  # Save more frequently, keep less in memory
    log_interval=20    # Log less frequently
)
```

### Computational Overhead

The discipline framework adds ~1-2% computational overhead:

- **Freeze verification**: O(num_parameters) per check
- **Gradient monitoring**: O(num_layers) per step  
- **LR validation**: O(num_parameter_groups) per check

To minimize overhead:

```python
# Reduce check frequency
freeze_config = FreezeMapConfig(gradient_check_interval=50)  # Check every 50 steps
gradient_config = GradientMonitorConfig(log_interval=20)     # Log every 20 steps
lr_config = LearningRateConfig(check_interval=20)           # Check every 20 steps
```

### Disk Usage

Gradient statistics are saved as JSON files. For long training:

```python
# Rotate log files to prevent unlimited growth
gradient_config = GradientMonitorConfig(
    save_interval=100,
    max_history_length=1000  # Keep only last 1000 steps in memory
)
```

## API Reference

See the docstrings in `simulator/training_discipline.py` for complete API documentation.

### Key Classes

- `TrainingDisciplineFramework` - Main coordination class
- `ParameterFreezeMap` - Parameter isolation management  
- `GradientMonitor` - Gradient flow monitoring
- `LearningRateDiscipline` - Learning rate validation

### Convenience Functions

- `create_stage1_discipline_framework()` - Pre-configured for Stage 1
- `create_stage2_discipline_framework()` - Pre-configured for Stage 2

## Examples

See the `scripts/train_lrm_with_discipline.py` and configuration files in `configs/` for complete examples.