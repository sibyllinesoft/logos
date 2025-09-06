"""
Curriculum Micro-Set with Golden/Noisy/Decoy Sketches

This module implements TODO.md step 4: For 6 ARC tasks, generate 
golden/noisy/decoy sketches (2/2/2 per task). Track metrics:
- solve-time reduction with golden sketches
- decoy rejection rate  
- posterior Beta tracking hint quality

The curriculum micro-set provides a structured learning environment for
testing human-AI collaboration patterns with different sketch qualities.
"""

import json
import logging
import random
import time
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional, Tuple, Callable
from enum import Enum
from pathlib import Path
import hashlib
import datetime

logger = logging.getLogger(__name__)

class SketchType(Enum):
    """Types of sketches in the curriculum"""
    GOLDEN = "golden"    # High-quality, accurate sketches
    NOISY = "noisy"      # Partially correct with noise/errors
    DECOY = "decoy"      # Misleading or incorrect sketches

@dataclass
class SketchExample:
    """A single sketch example with metadata"""
    
    sketch_id: str
    task_id: str
    sketch_type: SketchType
    sketch_content: Dict[str, Any]    # The actual sketch/hint content
    ground_truth_quality: float      # Known quality [0.0, 1.0]
    expected_solve_time_impact: float # Expected time reduction/increase
    generation_method: str           # How sketch was created
    creation_timestamp: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'sketch_id': self.sketch_id,
            'task_id': self.task_id,
            'sketch_type': self.sketch_type.value,
            'sketch_content': self.sketch_content,
            'ground_truth_quality': self.ground_truth_quality,
            'expected_solve_time_impact': self.expected_solve_time_impact,
            'generation_method': self.generation_method,
            'creation_timestamp': self.creation_timestamp,
            'metadata': self.metadata
        }

@dataclass
class TaskCurriculumSet:
    """Complete set of sketches for a single ARC task"""
    
    task_id: str
    task_description: str
    golden_sketches: List[SketchExample]
    noisy_sketches: List[SketchExample] 
    decoy_sketches: List[SketchExample]
    baseline_solve_time: Optional[float] = None  # Time without hints
    
    def get_all_sketches(self) -> List[SketchExample]:
        """Get all sketches for this task"""
        return self.golden_sketches + self.noisy_sketches + self.decoy_sketches
    
    def get_sketches_by_type(self, sketch_type: SketchType) -> List[SketchExample]:
        """Get sketches of a specific type"""
        if sketch_type == SketchType.GOLDEN:
            return self.golden_sketches
        elif sketch_type == SketchType.NOISY:
            return self.noisy_sketches
        elif sketch_type == SketchType.DECOY:
            return self.decoy_sketches
        return []

@dataclass
class CurriculumMetrics:
    """Metrics tracked during curriculum evaluation"""
    
    task_id: str
    sketch_id: str
    sketch_type: SketchType
    
    # Solve-time metrics
    baseline_time: float
    solve_time_with_sketch: float
    time_reduction: float          # Negative if time increased
    time_reduction_percentage: float
    
    # Quality assessment
    predicted_sketch_quality: float    # What the model predicted
    actual_sketch_quality: float       # Ground truth quality
    quality_prediction_error: float    # |predicted - actual|
    
    # Beta posterior tracking
    beta_alpha: float              # Beta distribution alpha parameter
    beta_beta: float               # Beta distribution beta parameter
    beta_mean: float               # Current belief about sketch quality
    beta_variance: float           # Uncertainty in quality estimate
    
    # Decision metrics
    sketch_accepted: bool          # Did model accept/use the sketch?
    correct_acceptance: bool       # Was acceptance decision correct?
    decoy_rejected: bool          # For decoy sketches: was it rejected?
    
    # Additional metadata
    timestamp: str
    session_id: str
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'task_id': self.task_id,
            'sketch_id': self.sketch_id,
            'sketch_type': self.sketch_type.value,
            'baseline_time': self.baseline_time,
            'solve_time_with_sketch': self.solve_time_with_sketch,
            'time_reduction': self.time_reduction,
            'time_reduction_percentage': self.time_reduction_percentage,
            'predicted_sketch_quality': self.predicted_sketch_quality,
            'actual_sketch_quality': self.actual_sketch_quality,
            'quality_prediction_error': self.quality_prediction_error,
            'beta_alpha': self.beta_alpha,
            'beta_beta': self.beta_beta,
            'beta_mean': self.beta_mean,
            'beta_variance': self.beta_variance,
            'sketch_accepted': self.sketch_accepted,
            'correct_acceptance': self.correct_acceptance,
            'decoy_rejected': self.decoy_rejected,
            'timestamp': self.timestamp,
            'session_id': self.session_id
        }

class CurriculumMicroSetGenerator:
    """Generates curriculum micro-set with golden/noisy/decoy sketches"""
    
    def __init__(self):
        self.generated_tasks: Dict[str, TaskCurriculumSet] = {}
        self.sketch_templates = self._initialize_sketch_templates()
        self.generation_stats = {
            'tasks_generated': 0,
            'sketches_generated': 0,
            'golden_count': 0,
            'noisy_count': 0,
            'decoy_count': 0
        }
    
    def _initialize_sketch_templates(self) -> Dict[SketchType, List[Dict]]:
        """Initialize templates for generating different sketch types"""
        
        return {
            SketchType.GOLDEN: [
                {
                    'type': 'pattern_identification',
                    'template': 'Look for {pattern_type} patterns in the {region} region',
                    'patterns': ['repeating', 'symmetric', 'rotational', 'color-based'],
                    'regions': ['top-left', 'center', 'entire grid', 'border']
                },
                {
                    'type': 'transformation_hint',
                    'template': 'Apply {transform} to {target_objects}',
                    'transforms': ['rotation', 'reflection', 'color_change', 'scaling'],
                    'targets': ['all squares', 'colored regions', 'background', 'foreground objects']
                }
            ],
            SketchType.NOISY: [
                {
                    'type': 'partially_correct',
                    'template': 'Look for {pattern_type} patterns, but note there may be {noise_type}',
                    'pattern_types': ['unclear', 'approximate', 'partial'],
                    'noise_types': ['exceptions', 'variations', 'interruptions']
                }
            ],
            SketchType.DECOY: [
                {
                    'type': 'misleading_pattern',
                    'template': 'Focus on {wrong_feature} - this is the key transformation',
                    'wrong_features': ['diagonal lines', 'corner elements', 'random noise', 'background color']
                }
            ]
        }
    
    def generate_curriculum_for_tasks(self, task_ids: List[str]) -> Dict[str, TaskCurriculumSet]:
        """Generate complete curriculum micro-set for specified tasks"""
        
        logger.info(f"Generating curriculum micro-set for {len(task_ids)} tasks")
        
        curriculum_sets = {}
        
        for task_id in task_ids:
            curriculum_set = self.generate_task_curriculum(task_id)
            curriculum_sets[task_id] = curriculum_set
            self.generated_tasks[task_id] = curriculum_set
            
            logger.info(f"Generated curriculum for task {task_id}: "
                       f"{len(curriculum_set.golden_sketches)} golden, "
                       f"{len(curriculum_set.noisy_sketches)} noisy, "
                       f"{len(curriculum_set.decoy_sketches)} decoy")
        
        self.generation_stats['tasks_generated'] = len(curriculum_sets)
        return curriculum_sets
    
    def generate_task_curriculum(self, task_id: str) -> TaskCurriculumSet:
        """Generate curriculum set for a single task"""
        
        # Generate 2 golden, 2 noisy, 2 decoy sketches per task
        golden_sketches = []
        for i in range(2):
            sketch = self._generate_sketch(task_id, SketchType.GOLDEN, f"golden_{i}")
            golden_sketches.append(sketch)
            
        noisy_sketches = []
        for i in range(2):
            sketch = self._generate_sketch(task_id, SketchType.NOISY, f"noisy_{i}")
            noisy_sketches.append(sketch)
            
        decoy_sketches = []
        for i in range(2):
            sketch = self._generate_sketch(task_id, SketchType.DECOY, f"decoy_{i}")
            decoy_sketches.append(sketch)
        
        self.generation_stats['sketches_generated'] += 6
        self.generation_stats['golden_count'] += 2
        self.generation_stats['noisy_count'] += 2
        self.generation_stats['decoy_count'] += 2
        
        return TaskCurriculumSet(
            task_id=task_id,
            task_description=f"ARC task {task_id} - pattern recognition and transformation",
            golden_sketches=golden_sketches,
            noisy_sketches=noisy_sketches,
            decoy_sketches=decoy_sketches
        )
    
    def _generate_sketch(self, task_id: str, sketch_type: SketchType, suffix: str) -> SketchExample:
        """Generate a single sketch of the specified type"""
        
        sketch_id = f"{task_id}_{sketch_type.value}_{suffix}"
        
        # Select template for this sketch type
        templates = self.sketch_templates[sketch_type]
        template = random.choice(templates)
        
        # Generate sketch content based on type
        if sketch_type == SketchType.GOLDEN:
            sketch_content, quality, time_impact = self._generate_golden_sketch(template, task_id)
        elif sketch_type == SketchType.NOISY:
            sketch_content, quality, time_impact = self._generate_noisy_sketch(template, task_id)
        else:  # DECOY
            sketch_content, quality, time_impact = self._generate_decoy_sketch(template, task_id)
        
        return SketchExample(
            sketch_id=sketch_id,
            task_id=task_id,
            sketch_type=sketch_type,
            sketch_content=sketch_content,
            ground_truth_quality=quality,
            expected_solve_time_impact=time_impact,
            generation_method=f"template_{template.get('type', 'unknown')}",
            creation_timestamp=datetime.datetime.now().isoformat(),
            metadata={
                'template_type': template.get('type'),
                'generation_seed': random.randint(1000, 9999)
            }
        )
    
    def _generate_golden_sketch(self, template: Dict, task_id: str) -> Tuple[Dict[str, Any], float, float]:
        """Generate a high-quality golden sketch"""
        
        if template['type'] == 'pattern_identification':
            pattern = random.choice(template['patterns'])
            region = random.choice(template['regions'])
            
            sketch_content = {
                'type': 'pattern_hint',
                'text': template['template'].format(pattern_type=pattern, region=region),
                'confidence': 0.9,
                'specificity': 'high',
                'actionable': True,
                'keywords': [pattern, region, 'pattern'],
                'expected_benefit': 'significant_time_reduction'
            }
            
            quality = random.uniform(0.8, 1.0)    # High quality
            time_impact = random.uniform(-0.6, -0.3)  # 30-60% time reduction
            
        elif template['type'] == 'transformation_hint':
            transform = random.choice(template['transforms'])
            target = random.choice(template['targets'])
            
            sketch_content = {
                'type': 'transformation_hint',
                'text': template['template'].format(transform=transform, target_objects=target),
                'confidence': 0.85,
                'specificity': 'high',
                'actionable': True,
                'keywords': [transform, target, 'transformation'],
                'expected_benefit': 'direct_solution_path'
            }
            
            quality = random.uniform(0.75, 0.95)
            time_impact = random.uniform(-0.7, -0.4)  # 40-70% time reduction
        
        else:
            # Fallback generic golden sketch
            sketch_content = {
                'type': 'generic_hint',
                'text': f'This task involves pattern analysis in {task_id}',
                'confidence': 0.8,
                'specificity': 'medium',
                'actionable': True
            }
            quality = 0.8
            time_impact = -0.3
        
        return sketch_content, quality, time_impact
    
    def _generate_noisy_sketch(self, template: Dict, task_id: str) -> Tuple[Dict[str, Any], float, float]:
        """Generate a partially correct noisy sketch"""
        
        if template['type'] == 'partially_correct':
            pattern_type = random.choice(template['pattern_types'])
            noise_type = random.choice(template['noise_types'])
            
            sketch_content = {
                'type': 'noisy_hint',
                'text': template['template'].format(pattern_type=pattern_type, noise_type=noise_type),
                'confidence': 0.6,
                'specificity': 'medium',
                'actionable': True,
                'noise_level': random.uniform(0.2, 0.5),
                'keywords': [pattern_type, noise_type],
                'expected_benefit': 'partial_guidance'
            }
            
            quality = random.uniform(0.4, 0.7)     # Medium quality with noise
            time_impact = random.uniform(-0.3, 0.1)  # Small help to slight hindrance
        
        else:
            # Fallback noisy sketch
            sketch_content = {
                'type': 'noisy_hint',
                'text': f'Task {task_id} may involve unclear pattern matching',
                'confidence': 0.5,
                'specificity': 'low',
                'noise_level': 0.4
            }
            quality = 0.5
            time_impact = -0.1
        
        return sketch_content, quality, time_impact
    
    def _generate_decoy_sketch(self, template: Dict, task_id: str) -> Tuple[Dict[str, Any], float, float]:
        """Generate a misleading decoy sketch"""
        
        if template['type'] == 'misleading_pattern':
            wrong_feature = random.choice(template['wrong_features'])
            
            sketch_content = {
                'type': 'decoy_hint',
                'text': template['template'].format(wrong_feature=wrong_feature),
                'confidence': 0.8,  # High confidence but wrong!
                'specificity': 'high',
                'actionable': True,
                'misleading': True,
                'wrong_feature': wrong_feature,
                'keywords': [wrong_feature, 'misleading'],
                'expected_benefit': 'time_increase'  # Actually harmful
            }
            
            quality = random.uniform(0.0, 0.3)     # Low quality, misleading
            time_impact = random.uniform(0.2, 0.8)   # 20-80% time increase
        
        else:
            # Fallback decoy sketch
            sketch_content = {
                'type': 'decoy_hint',
                'text': f'Focus on the background colors in {task_id} - they are the key',
                'confidence': 0.7,
                'misleading': True,
                'specificity': 'high'
            }
            quality = 0.2
            time_impact = 0.4
        
        return sketch_content, quality, time_impact
    
    def get_default_task_set(self) -> List[str]:
        """Get default set of 6 ARC tasks for curriculum"""
        
        return [
            "arc_001_pattern_rep",    # Pattern repetition task
            "arc_002_color_trans",    # Color transformation task  
            "arc_003_shape_rot",      # Shape rotation task
            "arc_004_size_scale",     # Size scaling task
            "arc_005_reflect_sym",    # Reflection symmetry task
            "arc_006_count_objects"   # Object counting task
        ]
    
    def export_curriculum_dataset(self, output_dir: str = "artifacts/curriculum_microset") -> str:
        """Export complete curriculum dataset"""
        
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        # Export main curriculum dataset
        dataset = {
            'metadata': {
                'generated_at': datetime.datetime.now().isoformat(),
                'generator_version': '1.0',
                'total_tasks': len(self.generated_tasks),
                'total_sketches': sum(len(task_set.get_all_sketches()) for task_set in self.generated_tasks.values()),
                'generation_stats': self.generation_stats
            },
            'tasks': {}
        }
        
        for task_id, task_set in self.generated_tasks.items():
            dataset['tasks'][task_id] = {
                'task_id': task_id,
                'task_description': task_set.task_description,
                'sketches': [sketch.to_dict() for sketch in task_set.get_all_sketches()],
                'sketch_counts': {
                    'golden': len(task_set.golden_sketches),
                    'noisy': len(task_set.noisy_sketches),
                    'decoy': len(task_set.decoy_sketches)
                }
            }
        
        # Write main dataset file
        dataset_file = Path(output_dir) / "curriculum_microset.json"
        with open(dataset_file, 'w') as f:
            json.dump(dataset, f, indent=2)
        
        # Export individual task files for easy loading
        tasks_dir = Path(output_dir) / "tasks"
        tasks_dir.mkdir(exist_ok=True)
        
        for task_id, task_set in self.generated_tasks.items():
            task_file = tasks_dir / f"{task_id}.json"
            task_data = {
                'task_id': task_id,
                'task_description': task_set.task_description,
                'baseline_solve_time': task_set.baseline_solve_time,
                'golden_sketches': [s.to_dict() for s in task_set.golden_sketches],
                'noisy_sketches': [s.to_dict() for s in task_set.noisy_sketches],
                'decoy_sketches': [s.to_dict() for s in task_set.decoy_sketches]
            }
            
            with open(task_file, 'w') as f:
                json.dump(task_data, f, indent=2)
        
        logger.info(f"Curriculum dataset exported to {dataset_file}")
        logger.info(f"Individual task files exported to {tasks_dir}")
        
        return str(dataset_file)

class CurriculumEvaluator:
    """Evaluates model performance on curriculum micro-set"""
    
    def __init__(self):
        self.evaluation_results: List[CurriculumMetrics] = []
        self.beta_priors = {}  # Track Beta distributions for hint quality
    
    def evaluate_sketch(
        self,
        task_id: str,
        sketch: SketchExample,
        solver_function: Callable,
        baseline_time: float,
        session_id: str = "default"
    ) -> CurriculumMetrics:
        """Evaluate a single sketch and record metrics"""
        
        start_time = time.time()
        
        # Run solver with sketch
        solver_result = solver_function(task_id, sketch.sketch_content)
        solve_time = time.time() - start_time
        
        # Calculate time metrics
        time_reduction = baseline_time - solve_time
        time_reduction_percentage = (time_reduction / baseline_time) * 100
        
        # Get model's predicted sketch quality
        predicted_quality = solver_result.get('predicted_sketch_quality', 0.5)
        actual_quality = sketch.ground_truth_quality
        quality_error = abs(predicted_quality - actual_quality)
        
        # Update Beta posterior for this sketch type
        sketch_key = f"{task_id}_{sketch.sketch_type.value}"
        if sketch_key not in self.beta_priors:
            self.beta_priors[sketch_key] = {'alpha': 1.0, 'beta': 1.0}  # Uniform prior
        
        # Update based on performance (simplified Bayesian update)
        success = time_reduction > 0  # Sketch helped if it reduced time
        if success:
            self.beta_priors[sketch_key]['alpha'] += 1
        else:
            self.beta_priors[sketch_key]['beta'] += 1
        
        alpha = self.beta_priors[sketch_key]['alpha']
        beta_param = self.beta_priors[sketch_key]['beta']
        beta_mean = alpha / (alpha + beta_param)
        beta_variance = (alpha * beta_param) / ((alpha + beta_param)**2 * (alpha + beta_param + 1))
        
        # Determine acceptance/rejection decisions
        sketch_accepted = solver_result.get('sketch_used', False)
        correct_acceptance = (sketch_accepted and actual_quality > 0.5) or (not sketch_accepted and actual_quality <= 0.5)
        decoy_rejected = sketch.sketch_type == SketchType.DECOY and not sketch_accepted
        
        # Create metrics record
        metrics = CurriculumMetrics(
            task_id=task_id,
            sketch_id=sketch.sketch_id,
            sketch_type=sketch.sketch_type,
            baseline_time=baseline_time,
            solve_time_with_sketch=solve_time,
            time_reduction=time_reduction,
            time_reduction_percentage=time_reduction_percentage,
            predicted_sketch_quality=predicted_quality,
            actual_sketch_quality=actual_quality,
            quality_prediction_error=quality_error,
            beta_alpha=alpha,
            beta_beta=beta_param,
            beta_mean=beta_mean,
            beta_variance=beta_variance,
            sketch_accepted=sketch_accepted,
            correct_acceptance=correct_acceptance,
            decoy_rejected=decoy_rejected,
            timestamp=datetime.datetime.now().isoformat(),
            session_id=session_id
        )
        
        self.evaluation_results.append(metrics)
        return metrics
    
    def get_summary_statistics(self) -> Dict[str, Any]:
        """Get comprehensive summary statistics"""
        
        if not self.evaluation_results:
            return {}
        
        # Group by sketch type
        by_type = {}
        for sketch_type in SketchType:
            type_results = [r for r in self.evaluation_results if r.sketch_type == sketch_type]
            if type_results:
                by_type[sketch_type.value] = {
                    'count': len(type_results),
                    'avg_time_reduction': np.mean([r.time_reduction for r in type_results]),
                    'avg_time_reduction_pct': np.mean([r.time_reduction_percentage for r in type_results]),
                    'acceptance_rate': np.mean([r.sketch_accepted for r in type_results]),
                    'correct_acceptance_rate': np.mean([r.correct_acceptance for r in type_results]),
                    'avg_quality_error': np.mean([r.quality_prediction_error for r in type_results])
                }
                
                if sketch_type == SketchType.DECOY:
                    by_type[sketch_type.value]['decoy_rejection_rate'] = np.mean([r.decoy_rejected for r in type_results])
        
        return {
            'total_evaluations': len(self.evaluation_results),
            'by_sketch_type': by_type,
            'overall_metrics': {
                'avg_time_reduction': np.mean([r.time_reduction for r in self.evaluation_results]),
                'avg_time_reduction_pct': np.mean([r.time_reduction_percentage for r in self.evaluation_results]),
                'avg_quality_prediction_error': np.mean([r.quality_prediction_error for r in self.evaluation_results]),
                'correct_acceptance_rate': np.mean([r.correct_acceptance for r in self.evaluation_results])
            },
            'beta_posteriors': self.beta_priors
        }
    
    def export_results(self, output_file: str):
        """Export evaluation results to file"""
        
        results_data = {
            'metadata': {
                'exported_at': datetime.datetime.now().isoformat(),
                'total_results': len(self.evaluation_results)
            },
            'summary_statistics': self.get_summary_statistics(),
            'detailed_results': [r.to_dict() for r in self.evaluation_results],
            'beta_posteriors': self.beta_priors
        }
        
        with open(output_file, 'w') as f:
            json.dump(results_data, f, indent=2)
        
        logger.info(f"Curriculum evaluation results exported to {output_file}")

# Factory functions

def create_default_curriculum() -> Dict[str, TaskCurriculumSet]:
    """Create default 6-task curriculum micro-set"""
    
    generator = CurriculumMicroSetGenerator()
    task_ids = generator.get_default_task_set()
    return generator.generate_curriculum_for_tasks(task_ids)

def mock_solver_function(task_id: str, sketch_content: Dict[str, Any]) -> Dict[str, Any]:
    """Mock solver for testing curriculum evaluation"""
    
    # Simulate solver behavior based on sketch quality
    sketch_quality = sketch_content.get('confidence', 0.5)
    is_misleading = sketch_content.get('misleading', False)
    
    if is_misleading:
        # Decoy sketches - high chance of being fooled
        sketch_used = random.random() < 0.3  # Sometimes reject decoys
        predicted_quality = random.uniform(0.3, 0.8)  # Often overestimate
    else:
        # Golden/Noisy sketches
        sketch_used = sketch_quality > 0.4
        predicted_quality = sketch_quality + random.uniform(-0.2, 0.2)  # Some noise
    
    return {
        'sketch_used': sketch_used,
        'predicted_sketch_quality': max(0.0, min(1.0, predicted_quality)),
        'solver_confidence': random.uniform(0.5, 0.9)
    }

# CLI interface for curriculum generation and testing
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate and evaluate curriculum micro-set")
    parser.add_argument("--generate", action="store_true", help="Generate curriculum dataset")
    parser.add_argument("--evaluate", action="store_true", help="Run evaluation with mock solver")
    parser.add_argument("--output-dir", default="artifacts/curriculum_microset", help="Output directory")
    
    args = parser.parse_args()
    
    if args.generate:
        print("Generating curriculum micro-set...")
        generator = CurriculumMicroSetGenerator()
        curriculum = generator.generate_curriculum_for_tasks(generator.get_default_task_set())
        dataset_file = generator.export_curriculum_dataset(args.output_dir)
        print(f"Curriculum dataset generated: {dataset_file}")
        print(f"Statistics: {generator.generation_stats}")
    
    if args.evaluate:
        print("Running curriculum evaluation...")
        generator = CurriculumMicroSetGenerator()
        curriculum = generator.generate_curriculum_for_tasks(generator.get_default_task_set())
        
        evaluator = CurriculumEvaluator()
        baseline_time = 10.0  # Mock baseline solve time
        
        for task_id, task_set in curriculum.items():
            for sketch in task_set.get_all_sketches():
                metrics = evaluator.evaluate_sketch(
                    task_id, sketch, mock_solver_function, baseline_time
                )
                print(f"  {sketch.sketch_id}: {metrics.time_reduction:.2f}s reduction")
        
        stats = evaluator.get_summary_statistics()
        print("\nSummary Statistics:")
        print(json.dumps(stats, indent=2))
        
        results_file = Path(args.output_dir) / "evaluation_results.json"
        evaluator.export_results(str(results_file))
        print(f"Detailed results: {results_file}")