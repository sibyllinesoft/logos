"""
Comprehensive Test Suite for Training Discipline Framework

This test suite validates all components of the training discipline framework:
1. Freeze map system with stage-specific parameter isolation
2. Gradient monitoring with per-layer norm tracking
3. Learning rate discipline with per-parameter-group validation
4. Fail-fast mechanisms for training anomaly detection
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR

import sys
sys.path.append(str(Path(__file__).parent.parent))

from simulator.training_discipline import (
    ParameterFreezeMap,
    GradientMonitor,
    LearningRateDiscipline,
    TrainingDisciplineFramework,
    FreezeMapConfig,
    GradientMonitorConfig,
    LearningRateConfig,
    create_stage1_discipline_framework,
    create_stage2_discipline_framework
)


class MockLRMModel(nn.Module):
    """Mock LRM model for testing."""
    
    def __init__(self):
        super().__init__()
        # Encoder/Decoder components (should be frozen in both stages)
        self.encoder = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 128)
        )
        
        self.decoder = nn.Sequential(
            nn.Linear(128, 256),
            nn.ReLU(), 
            nn.Linear(256, 512)
        )
        
        # Backbone components (frozen in stage 1, trainable with LoRA in stage 2)
        self.backbone = nn.Sequential(
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, 128)
        )
        
        # VOI head (trainable in both stages)
        self.voi_head = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
        
        # LoRA adapters (trainable only in stage 2)
        self.lora_A_backbone = nn.Parameter(torch.randn(8, 128) * 0.01)
        self.lora_B_backbone = nn.Parameter(torch.zeros(128, 8))
    
    def forward(self, x):
        # Simple forward pass for testing
        encoded = self.encoder(x)
        backbone_out = self.backbone(encoded)
        
        # Add LoRA adaptation
        lora_adaptation = torch.mm(torch.mm(backbone_out, self.lora_A_backbone.T), self.lora_B_backbone.T)
        backbone_out = backbone_out + lora_adaptation
        
        voi_output = self.voi_head(backbone_out)
        decoded = self.decoder(backbone_out)
        
        return {
            'voi_prediction': voi_output,
            'reconstruction': decoded
        }


class TestParameterFreezeMap(unittest.TestCase):
    """Test parameter freeze map functionality."""
    
    def setUp(self):
        self.model = MockLRMModel()
        self.config = FreezeMapConfig()
        self.freeze_map = ParameterFreezeMap(self.model, self.config)
    
    def test_stage1_freeze_map(self):
        """Test stage 1 parameter freezing."""
        stats = self.freeze_map.apply_stage_freeze_map(1)
        
        # Check that correct parameters are frozen/trainable
        self.assertEqual(stats['stage'], 1)
        self.assertGreater(stats['trainable_count'], 0)
        self.assertGreater(stats['frozen_count'], 0)
        
        # Verify VOI head is trainable
        voi_trainable = any('voi_head' in name for name in stats['trainable_params'])
        self.assertTrue(voi_trainable, "VOI head should be trainable in stage 1")
        
        # Verify encoder/decoder are frozen
        encoder_frozen = any('encoder' in name for name in stats['frozen_params'])
        decoder_frozen = any('decoder' in name for name in stats['frozen_params'])
        self.assertTrue(encoder_frozen, "Encoder should be frozen in stage 1")
        self.assertTrue(decoder_frozen, "Decoder should be frozen in stage 1")
        
        # Verify actual parameter requires_grad flags
        for name, param in self.model.named_parameters():
            if 'voi_head' in name:
                self.assertTrue(param.requires_grad, f"VOI parameter {name} should require gradients")
            elif 'encoder' in name or 'decoder' in name or 'backbone' in name:
                self.assertFalse(param.requires_grad, f"Frozen parameter {name} should not require gradients")
    
    def test_stage2_freeze_map(self):
        """Test stage 2 parameter freezing."""
        stats = self.freeze_map.apply_stage_freeze_map(2)
        
        self.assertEqual(stats['stage'], 2)
        
        # Verify VOI head and LoRA parameters are trainable
        voi_trainable = any('voi_head' in name for name in stats['trainable_params'])
        lora_trainable = any('lora_' in name for name in stats['trainable_params'])
        self.assertTrue(voi_trainable, "VOI head should be trainable in stage 2")
        self.assertTrue(lora_trainable, "LoRA parameters should be trainable in stage 2")
        
        # Verify encoder/decoder are still frozen
        encoder_frozen = any('encoder' in name for name in stats['frozen_params'])
        decoder_frozen = any('decoder' in name for name in stats['frozen_params'])
        self.assertTrue(encoder_frozen, "Encoder should be frozen in stage 2")
        self.assertTrue(decoder_frozen, "Decoder should be frozen in stage 2")
    
    def test_freeze_constraint_verification(self):
        """Test verification of freeze constraints."""
        # Apply stage 1 freeze map
        self.freeze_map.apply_stage_freeze_map(1)
        
        # Simulate forward pass and backward to generate gradients
        x = torch.randn(4, 512)
        outputs = self.model(x)
        loss = outputs['voi_prediction'].sum()
        loss.backward()
        
        # Verify constraints are satisfied
        results = self.freeze_map.verify_freeze_constraints(step=1)
        self.assertTrue(results['constraint_satisfied'], "Freeze constraints should be satisfied")
        self.assertEqual(len(results['violations']), 0)
        
        # Manually violate constraints by adding gradients to frozen parameters
        for name, param in self.model.named_parameters():
            if 'encoder' in name and param.grad is None:
                param.grad = torch.randn_like(param) * 0.1
                break
        
        # Now constraints should be violated
        results = self.freeze_map.verify_freeze_constraints(step=2)
        self.assertFalse(results['constraint_satisfied'], "Constraints should be violated after manual gradient injection")
        self.assertGreater(len(results['violations']), 0)
    
    def test_fail_fast_on_violations(self):
        """Test fail-fast behavior on constraint violations."""
        config = FreezeMapConfig(fail_on_forbidden_gradients=True)
        freeze_map = ParameterFreezeMap(self.model, config)
        freeze_map.apply_stage_freeze_map(1)
        
        # Manually add gradient to frozen parameter
        for name, param in self.model.named_parameters():
            if 'encoder' in name:
                param.grad = torch.randn_like(param) * 0.1
                break
        
        # Should raise RuntimeError due to fail-fast
        with self.assertRaises(RuntimeError):
            freeze_map.verify_freeze_constraints(step=1)


class TestGradientMonitor(unittest.TestCase):
    """Test gradient monitoring functionality."""
    
    def setUp(self):
        self.model = MockLRMModel()
        with tempfile.TemporaryDirectory() as temp_dir:
            self.config = GradientMonitorConfig(artifacts_dir=temp_dir)
            self.gradient_monitor = GradientMonitor(self.model, self.config)
            self.optimizer = optim.AdamW(self.model.parameters(), lr=1e-4)
    
    def test_gradient_recording(self):
        """Test basic gradient recording."""
        # Generate gradients
        x = torch.randn(4, 512)
        outputs = self.model(x)
        loss = outputs['voi_prediction'].sum()
        loss.backward()
        
        self.gradient_monitor.set_stage(1)
        stats = self.gradient_monitor.record_gradients(step=1, optimizer=self.optimizer)
        
        # Verify statistics structure
        self.assertEqual(stats['step'], 1)
        self.assertEqual(stats['stage'], 1)
        self.assertIn('layer_norms', stats)
        self.assertIn('parameter_group_norms', stats)
        self.assertIn('anomalies', stats)
        
        # Verify layer norms are recorded
        self.assertGreater(len(stats['layer_norms']), 0)
        
        # Verify parameter group norms
        self.assertGreater(len(stats['parameter_group_norms']), 0)
    
    def test_gradient_anomaly_detection(self):
        """Test detection of gradient anomalies."""
        config = GradientMonitorConfig(
            grad_norm_explosion_threshold=1.0,
            grad_norm_vanishing_threshold=1e-3
        )
        gradient_monitor = GradientMonitor(self.model, config)
        gradient_monitor.set_stage(1)
        
        # Create exploding gradients
        for param in self.model.parameters():
            param.grad = torch.randn_like(param) * 10.0  # Large gradients
        
        stats = gradient_monitor.record_gradients(step=1, optimizer=self.optimizer)
        
        # Should detect gradient explosion
        explosion_anomalies = [a for a in stats['anomalies'] if a['type'] == 'gradient_explosion']
        self.assertGreater(len(explosion_anomalies), 0, "Should detect gradient explosion")
        
        # Create vanishing gradients
        for param in self.model.parameters():
            if param.requires_grad:
                param.grad = torch.randn_like(param) * 1e-8  # Tiny gradients
        
        stats = gradient_monitor.record_gradients(step=2, optimizer=self.optimizer)
        
        # Should detect vanishing gradients
        vanishing_anomalies = [a for a in stats['anomalies'] if a['type'] == 'gradient_vanishing']
        self.assertGreater(len(vanishing_anomalies), 0, "Should detect vanishing gradients")
    
    def test_gradient_history_storage(self):
        """Test gradient history storage and retrieval."""
        self.gradient_monitor.set_stage(1)
        
        # Record multiple steps
        for step in range(5):
            x = torch.randn(4, 512)
            outputs = self.model(x)
            loss = outputs['voi_prediction'].sum()
            loss.backward()
            
            self.gradient_monitor.record_gradients(step=step+1, optimizer=self.optimizer)
            self.optimizer.zero_grad()
        
        # Check history is stored
        self.assertIn('stage_1', self.gradient_monitor.gradient_history)
        self.assertEqual(len(self.gradient_monitor.gradient_history['stage_1']), 5)
        
        # Test recent anomalies retrieval
        recent_anomalies = self.gradient_monitor.get_recent_anomalies(last_n_steps=3)
        self.assertIsInstance(recent_anomalies, list)


class TestLearningRateDiscipline(unittest.TestCase):
    """Test learning rate discipline functionality."""
    
    def setUp(self):
        self.model = MockLRMModel()
        self.optimizer = optim.AdamW(self.model.parameters(), lr=1e-3)
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=100)
        self.config = LearningRateConfig()
        self.lr_discipline = LearningRateDiscipline(self.optimizer, self.scheduler, self.config)
    
    def test_learning_rate_validation(self):
        """Test learning rate validation."""
        validation = self.lr_discipline.validate_learning_rates(step=1)
        
        self.assertEqual(validation['step'], 1)
        self.assertIn('learning_rates', validation)
        self.assertIn('issues', validation)
        self.assertIsInstance(validation['learning_rates'], list)
        
        # Should have no issues initially
        self.assertEqual(len(validation['issues']), 0)
    
    def test_zero_learning_rate_detection(self):
        """Test detection of zero learning rates."""
        # Manually set learning rate to zero
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = 0.0
        
        validation = self.lr_discipline.validate_learning_rates(step=200)  # After warmup
        
        # Should detect zero learning rate
        self.assertGreater(len(validation['issues']), 0)
        self.assertTrue(any('zero' in issue.lower() for issue in validation['issues']))
    
    def test_scheduler_consistency_check(self):
        """Test scheduler consistency checking."""
        # Manually step scheduler
        self.scheduler.step()
        expected_lrs = self.scheduler.get_last_lr()
        
        # Manually modify optimizer learning rates to create mismatch
        for param_group in self.optimizer.param_groups:
            param_group['lr'] *= 2.0  # Double the learning rate
        
        validation = self.lr_discipline.validate_learning_rates(step=50)
        
        # Should detect mismatch
        self.assertGreater(len(validation['issues']), 0)
        self.assertTrue(any('mismatch' in issue.lower() for issue in validation['issues']))
    
    def test_parameter_update_checking(self):
        """Test parameter update checking."""
        # Store initial parameters
        prev_params = {name: param.data.clone() for name, param in self.model.named_parameters()}
        
        # Perform training step
        x = torch.randn(4, 512)
        outputs = self.model(x)
        loss = outputs['voi_prediction'].sum()
        loss.backward()
        self.optimizer.step()
        
        # Check updates
        results = self.lr_discipline.check_parameter_updates(step=1, prev_params=prev_params)
        
        self.assertEqual(results['step'], 1)
        self.assertGreater(results['total_params'], 0)
        self.assertGreaterEqual(results['updated_params'], 0)
        self.assertIn('update_magnitudes', results)
        
        # Most parameters should have updated
        update_rate = results['updated_params'] / results['total_params']
        self.assertGreater(update_rate, 0.5, "More than half of parameters should be updating")


class TestTrainingDisciplineFramework(unittest.TestCase):
    """Test integrated training discipline framework."""
    
    def setUp(self):
        self.model = MockLRMModel()
        self.optimizer = optim.AdamW(self.model.parameters(), lr=1e-3)
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=100)
        
        with tempfile.TemporaryDirectory() as temp_dir:
            freeze_config = FreezeMapConfig()
            gradient_config = GradientMonitorConfig(artifacts_dir=temp_dir)
            lr_config = LearningRateConfig()
            
            self.framework = TrainingDisciplineFramework(
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                freeze_config=freeze_config,
                gradient_config=gradient_config,
                lr_config=lr_config
            )
    
    def test_stage_initialization(self):
        """Test training stage initialization."""
        results = self.framework.begin_stage(1)
        
        self.assertEqual(results['stage'], 1)
        self.assertIn('freeze_stats', results)
        self.assertGreater(results['freeze_stats']['trainable_count'], 0)
        self.assertEqual(self.framework.current_stage, 1)
    
    def test_integrated_discipline_checks(self):
        """Test integrated discipline checking."""
        self.framework.begin_stage(1)
        
        # Simulate training step
        x = torch.randn(4, 512)
        outputs = self.model(x)
        loss = outputs['voi_prediction'].sum()
        loss.backward()
        
        # Perform discipline check
        results = self.framework.step_discipline_check()
        
        self.assertEqual(results['step'], 1)
        self.assertEqual(results['stage'], 1)
        self.assertIn('gradient_stats', results)
        self.assertIn('lr_validation', results)
        
        # Should have gradient statistics
        self.assertIsNotNone(results['gradient_stats'])
        self.assertIn('layer_norms', results['gradient_stats'])
        
        # Should have learning rate validation
        self.assertIsNotNone(results['lr_validation'])
        self.assertIn('learning_rates', results['lr_validation'])
    
    def test_stage_transition(self):
        """Test transition between training stages."""
        # Start with stage 1
        self.framework.begin_stage(1)
        self.assertEqual(self.framework.current_stage, 1)
        
        # Transition to stage 2
        self.framework.begin_stage(2)
        self.assertEqual(self.framework.current_stage, 2)
        
        # Verify freeze map updated
        voi_trainable = any('voi_head' in name for name in self.framework.freeze_map.trainable_params)
        lora_trainable = any('lora_' in name for name in self.framework.freeze_map.trainable_params)
        
        self.assertTrue(voi_trainable, "VOI head should remain trainable in stage 2")
        self.assertTrue(lora_trainable, "LoRA parameters should be trainable in stage 2")
    
    def test_discipline_summary(self):
        """Test discipline summary generation."""
        self.framework.begin_stage(1)
        
        # Run a few discipline checks
        for _ in range(3):
            x = torch.randn(4, 512)
            outputs = self.model(x)
            loss = outputs['voi_prediction'].sum()
            loss.backward()
            self.framework.step_discipline_check()
            self.optimizer.step()
            self.optimizer.zero_grad()
        
        summary = self.framework.get_discipline_summary()
        
        self.assertEqual(summary['current_stage'], 1)
        self.assertEqual(summary['total_steps'], 3)
        self.assertIn('freeze_map_status', summary)
        self.assertIn('recent_gradient_anomalies', summary)
        self.assertIn('lr_history_length', summary)
    
    def test_state_persistence(self):
        """Test saving and loading discipline state."""
        self.framework.begin_stage(1)
        
        # Run some steps
        for _ in range(2):
            x = torch.randn(4, 512)
            outputs = self.model(x)
            loss = outputs['voi_prediction'].sum()
            loss.backward()
            self.framework.step_discipline_check()
            self.optimizer.step()
            self.optimizer.zero_grad()
        
        # Save state
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            state_path = f.name
        
        self.framework.save_discipline_state(state_path)
        
        # Verify file exists and contains expected data
        self.assertTrue(Path(state_path).exists())
        
        with open(state_path, 'r') as f:
            state = json.load(f)
        
        self.assertIn('framework_config', state)
        self.assertIn('freeze_map', state)
        self.assertIn('gradient_history', state)
        self.assertIn('lr_history', state)
        
        # Clean up
        Path(state_path).unlink()


class TestConvenienceFunctions(unittest.TestCase):
    """Test convenience functions for common usage patterns."""
    
    def setUp(self):
        self.model = MockLRMModel()
        self.optimizer = optim.AdamW(self.model.parameters(), lr=1e-3)
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=100)
    
    def test_stage1_framework_creation(self):
        """Test stage 1 framework creation."""
        with tempfile.TemporaryDirectory() as temp_dir:
            framework = create_stage1_discipline_framework(
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                artifacts_dir=temp_dir
            )
            
            self.assertEqual(framework.current_stage, 1)
            self.assertIsInstance(framework, TrainingDisciplineFramework)
            
            # Verify VOI head is trainable
            voi_trainable = any('voi_head' in name for name in framework.freeze_map.trainable_params)
            self.assertTrue(voi_trainable)
    
    def test_stage2_framework_creation(self):
        """Test stage 2 framework creation."""
        with tempfile.TemporaryDirectory() as temp_dir:
            framework = create_stage2_discipline_framework(
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                artifacts_dir=temp_dir
            )
            
            self.assertEqual(framework.current_stage, 2)
            self.assertIsInstance(framework, TrainingDisciplineFramework)
            
            # Verify VOI head and LoRA are trainable
            voi_trainable = any('voi_head' in name for name in framework.freeze_map.trainable_params)
            lora_trainable = any('lora_' in name for name in framework.freeze_map.trainable_params)
            
            self.assertTrue(voi_trainable)
            self.assertTrue(lora_trainable)


class TestIntegrationScenarios(unittest.TestCase):
    """Test realistic training scenarios."""
    
    def setUp(self):
        self.model = MockLRMModel()
        self.optimizer = optim.AdamW(self.model.parameters(), lr=1e-3)
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=100)
    
    def test_full_stage1_training_simulation(self):
        """Test full stage 1 training simulation with discipline checks."""
        with tempfile.TemporaryDirectory() as temp_dir:
            framework = create_stage1_discipline_framework(
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                artifacts_dir=temp_dir
            )
            
            # Simulate training for 20 steps
            for step in range(20):
                x = torch.randn(4, 512)
                outputs = self.model(x)
                loss = outputs['voi_prediction'].sum() + outputs['reconstruction'].sum()
                
                loss.backward()
                
                # Discipline check before optimizer step
                discipline_results = framework.step_discipline_check()
                
                # Should not have constraint violations
                if discipline_results.get('freeze_verification'):
                    self.assertTrue(discipline_results['freeze_verification']['constraint_satisfied'])
                
                # Should not have critical anomalies (allow some minor ones)
                anomalies = discipline_results['gradient_stats']['anomalies']
                critical_anomalies = [a for a in anomalies if a.get('grad_norm', 0) > 1000]
                self.assertEqual(len(critical_anomalies), 0, "Should not have critical gradient anomalies")
                
                self.optimizer.step()
                if self.scheduler:
                    self.scheduler.step()
                self.optimizer.zero_grad()
            
            # Verify discipline summary
            summary = framework.get_discipline_summary()
            self.assertEqual(summary['total_steps'], 20)
            self.assertEqual(summary['current_stage'], 1)
    
    def test_stage1_to_stage2_transition(self):
        """Test transition from stage 1 to stage 2."""
        with tempfile.TemporaryDirectory() as temp_dir:
            # Start with stage 1
            framework = create_stage1_discipline_framework(
                model=self.model,
                optimizer=self.optimizer,
                artifacts_dir=temp_dir
            )
            
            # Train for a few steps in stage 1
            for step in range(5):
                x = torch.randn(4, 512)
                outputs = self.model(x)
                loss = outputs['voi_prediction'].sum()
                loss.backward()
                framework.step_discipline_check()
                self.optimizer.step()
                self.optimizer.zero_grad()
            
            # Transition to stage 2
            framework.begin_stage(2)
            
            # Create new optimizer for stage 2 (would typically include LoRA params)
            stage2_params = [p for p in self.model.parameters() if p.requires_grad]
            stage2_optimizer = optim.AdamW(stage2_params, lr=1e-4)
            framework.optimizer = stage2_optimizer
            
            # Train for a few more steps in stage 2
            for step in range(5):
                x = torch.randn(4, 512)
                outputs = self.model(x)
                loss = outputs['voi_prediction'].sum()
                loss.backward()
                discipline_results = framework.step_discipline_check()
                
                # Verify stage 2 constraints
                self.assertEqual(discipline_results['stage'], 2)
                
                stage2_optimizer.step()
                stage2_optimizer.zero_grad()
            
            # Verify final state
            summary = framework.get_discipline_summary()
            self.assertEqual(summary['current_stage'], 2)
            self.assertEqual(summary['total_steps'], 10)  # 5 from stage 1 + 5 from stage 2


if __name__ == '__main__':
    # Set up logging for tests
    logging.basicConfig(level=logging.WARNING)  # Reduce noise during testing
    
    # Run tests
    unittest.main(verbosity=2)