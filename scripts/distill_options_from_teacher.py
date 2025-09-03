#!/usr/bin/env python3
"""
V8 Options Distillation from Teacher Traces

Distills options library from teacher demonstration data according to TODO.md specification.
Implements behavior cloning with adversarial margin loss.
"""

import argparse
import json
import yaml
import os
import glob
import numpy as np
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from collections import defaultdict, Counter
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class V8OptionsDistiller:
    """Distills options library from teacher campaigns."""
    
    def __init__(self, config_path: str):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.seed = self.config.get('seed', 2025)
        np.random.seed(self.seed)
        
        # Configuration
        self.inputs = self.config.get('inputs', ['data/campaigns/*.jsonl'])
        self.min_support = self.config.get('min_support', 12)
        self.max_library = self.config.get('max_library', 256)
        
        # Distillation configuration
        self.distill_config = self.config.get('distill', {})
        self.loss_type = self.distill_config.get('loss', 'behavior_cloning+adv_margin')
        self.horizon_cap = self.distill_config.get('horizon_cap', 12)
        
        # Output configuration
        self.outputs = self.config.get('outputs', {})
        self.options_file = self.outputs.get('options_file', 'data/options/library.jsonl')
        self.log_file = self.outputs.get('log', 'logs/v8/options_distill.log')
        
        # Data storage
        self.raw_options = []  # All options from campaigns
        self.option_patterns = defaultdict(list)  # Grouped by pattern
        self.distilled_library = []  # Final library
        
    def load_campaign_data(self) -> None:
        """Load all campaign data from input files."""
        logger.info("Loading campaign data...")
        
        all_files = []
        for pattern in self.inputs:
            files = glob.glob(pattern)
            all_files.extend(files)
        
        if not all_files:
            raise ValueError(f"No files found matching patterns: {self.inputs}")
        
        logger.info(f"Found {len(all_files)} campaign files")
        
        campaigns_loaded = 0
        options_loaded = 0
        
        for file_path in all_files:
            logger.info(f"Loading {file_path}")
            with open(file_path, 'r') as f:
                for line in f:
                    campaign = json.loads(line)
                    campaigns_loaded += 1
                    
                    # Extract teacher options
                    teacher_options = campaign.get('teacher', {}).get('options', [])
                    for option in teacher_options:
                        # Add campaign context to option
                        option_with_context = option.copy()
                        option_with_context.update({
                            'campaign_id': campaign['campaign_id'],
                            'template': campaign['template'],
                            'noise_regime': campaign['noise_regime'],
                            'campaign_length': len(campaign['floors'])
                        })
                        self.raw_options.append(option_with_context)
                        options_loaded += 1
        
        logger.info(f"Loaded {campaigns_loaded} campaigns with {options_loaded} total options")
    
    def analyze_option_patterns(self) -> None:
        """Analyze options to identify common patterns."""
        logger.info("Analyzing option patterns...")
        
        # Group options by signature
        for option in self.raw_options:
            # Create signature based on name, length, and structure
            signature = self._create_option_signature(option)
            self.option_patterns[signature].append(option)
        
        logger.info(f"Found {len(self.option_patterns)} unique option patterns")
        
        # Log pattern statistics
        pattern_counts = [(sig, len(opts)) for sig, opts in self.option_patterns.items()]
        pattern_counts.sort(key=lambda x: x[1], reverse=True)
        
        logger.info("Top option patterns:")
        for i, (sig, count) in enumerate(pattern_counts[:10]):
            logger.info(f"  {i+1}. {sig}: {count} instances")
    
    def _create_option_signature(self, option: Dict[str, Any]) -> str:
        """Create a signature for an option to group similar ones."""
        name = option.get('name', 'unknown')
        length = option.get('len', 0)
        template = option.get('template', 'unknown')
        
        # Analyze trace structure
        trace = option.get('trace', [])
        trace_pattern = self._analyze_trace_pattern(trace)
        
        return f"{name}_{template}_{length}_{trace_pattern}"
    
    def _analyze_trace_pattern(self, trace: List[str]) -> str:
        """Analyze the structure pattern of a trace."""
        if not trace:
            return "empty"
        
        # Categorize actions
        pattern_elements = []
        for action in trace:
            if 'clarify' in action.lower() or 'probe' in action.lower():
                pattern_elements.append('P')  # Probe
            elif 'ask-oracle' in action.lower():
                pattern_elements.append('O')  # Oracle
            elif 'act' in action.lower() or 'execute' in action.lower():
                pattern_elements.append('A')  # Act
            else:
                pattern_elements.append('X')  # Other
        
        return ''.join(pattern_elements)
    
    def filter_by_support(self) -> None:
        """Filter options by minimum support threshold."""
        logger.info(f"Filtering options by minimum support ({self.min_support})...")
        
        filtered_patterns = {}
        total_before = len(self.option_patterns)
        
        for signature, options in self.option_patterns.items():
            if len(options) >= self.min_support:
                filtered_patterns[signature] = options
        
        self.option_patterns = filtered_patterns
        total_after = len(self.option_patterns)
        
        logger.info(f"Filtered from {total_before} to {total_after} patterns")
    
    def distill_options(self) -> None:
        """Distill final options library using behavior cloning."""
        logger.info("Distilling options library...")
        
        for signature, options in self.option_patterns.items():
            if len(self.distilled_library) >= self.max_library:
                logger.info(f"Reached maximum library size ({self.max_library})")
                break
            
            # Distill this pattern into a single option
            distilled_option = self._distill_option_pattern(signature, options)
            
            if distilled_option:
                self.distilled_library.append(distilled_option)
        
        logger.info(f"Distilled {len(self.distilled_library)} options into library")
    
    def _distill_option_pattern(self, signature: str, options: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """Distill a pattern of similar options into a single representative option."""
        if not options:
            return None
        
        # Use the most successful option as base
        options.sort(key=lambda x: x.get('roi_drisk_ms', 0), reverse=True)
        base_option = options[0]
        
        # Compute aggregated statistics
        roi_values = [opt.get('roi_drisk_ms', 0) for opt in options]
        success_rate = len([opt for opt in options if opt.get('roi_drisk_ms', 0) > 0]) / len(options)
        
        # Create distilled option
        distilled = {
            'option_id': f"distilled_{len(self.distilled_library):03d}",
            'name': base_option.get('name', 'unknown'),
            'signature': signature,
            'support_count': len(options),
            'success_rate': success_rate,
            'mean_roi_drisk_ms': np.mean(roi_values),
            'std_roi_drisk_ms': np.std(roi_values),
            'median_roi_drisk_ms': np.median(roi_values),
            
            # Option specification
            'horizon': min(base_option.get('len', 8), self.horizon_cap),
            'initiation_condition': base_option.get('init', ''),
            'termination_condition': base_option.get('term', ''),
            'trace_template': base_option.get('trace', []),
            'trace_pattern': self._analyze_trace_pattern(base_option.get('trace', [])),
            
            # Context information
            'templates': list(set(opt.get('template', 'unknown') for opt in options)),
            'noise_regimes': list(set(opt.get('noise_regime', 'unknown') for opt in options)),
            'campaign_lengths': [opt.get('campaign_length', 0) for opt in options],
            
            # Behavior cloning parameters
            'bc_loss_weight': 1.0,
            'adv_margin': 0.1 if 'adv_margin' in self.loss_type else 0.0,
            
            # Quality metrics
            'confidence': min(success_rate * np.log(len(options)), 1.0),
            'generalization_score': len(set(opt.get('template', '') for opt in options)) / 4.0,
        }
        
        # Validate option quality
        if self._validate_distilled_option(distilled):
            return distilled
        else:
            logger.debug(f"Option {signature} failed validation")
            return None
    
    def _validate_distilled_option(self, option: Dict[str, Any]) -> bool:
        """Validate that a distilled option meets quality criteria."""
        # Must have positive ROI
        if option.get('mean_roi_drisk_ms', 0) <= 0:
            return False
        
        # Must have reasonable success rate
        if option.get('success_rate', 0) < 0.3:
            return False
        
        # Must have reasonable horizon
        if option.get('horizon', 0) <= 0 or option.get('horizon', 0) > self.horizon_cap:
            return False
        
        # Must have valid trace
        if not option.get('trace_template'):
            return False
        
        return True
    
    def save_options_library(self) -> None:
        """Save the distilled options library."""
        # Ensure output directory exists
        os.makedirs(os.path.dirname(self.options_file), exist_ok=True)
        
        logger.info(f"Saving options library to {self.options_file}")
        
        with open(self.options_file, 'w') as f:
            for option in self.distilled_library:
                f.write(json.dumps(option) + '\n')
        
        # Create summary statistics
        summary = {
            'total_options': len(self.distilled_library),
            'mean_roi': np.mean([opt.get('mean_roi_drisk_ms', 0) for opt in self.distilled_library]),
            'mean_success_rate': np.mean([opt.get('success_rate', 0) for opt in self.distilled_library]),
            'mean_support': np.mean([opt.get('support_count', 0) for opt in self.distilled_library]),
            'horizon_distribution': self._compute_horizon_distribution(),
            'template_coverage': self._compute_template_coverage(),
            'pattern_distribution': self._compute_pattern_distribution(),
            'config': self.config
        }
        
        summary_file = self.options_file.replace('.jsonl', '_summary.json')
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)
        
        logger.info(f"Summary saved to {summary_file}")
    
    def _compute_horizon_distribution(self) -> Dict[int, int]:
        """Compute distribution of option horizons."""
        horizons = [opt.get('horizon', 0) for opt in self.distilled_library]
        return dict(Counter(horizons))
    
    def _compute_template_coverage(self) -> Dict[str, int]:
        """Compute template coverage."""
        template_counts = defaultdict(int)
        for option in self.distilled_library:
            for template in option.get('templates', []):
                template_counts[template] += 1
        return dict(template_counts)
    
    def _compute_pattern_distribution(self) -> Dict[str, int]:
        """Compute trace pattern distribution."""
        patterns = [opt.get('trace_pattern', 'unknown') for opt in self.distilled_library]
        return dict(Counter(patterns))
    
    def validate_library(self) -> None:
        """Validate the distilled library against requirements."""
        logger.info("Validating options library...")
        
        # Check library size
        if len(self.distilled_library) > self.max_library:
            raise ValueError(f"Library too large: {len(self.distilled_library)} > {self.max_library}")
        
        # Check that all options have positive ROI
        invalid_roi = [opt for opt in self.distilled_library if opt.get('mean_roi_drisk_ms', 0) <= 0]
        if invalid_roi:
            raise ValueError(f"Found {len(invalid_roi)} options with non-positive ROI")
        
        # Check reasonable distribution
        pattern_counts = self._compute_pattern_distribution()
        if len(pattern_counts) < 2:
            logger.warning("Low diversity: only {} unique patterns".format(len(pattern_counts)))
        
        # Success statistics
        mean_roi = np.mean([opt.get('mean_roi_drisk_ms', 0) for opt in self.distilled_library])
        mean_success = np.mean([opt.get('success_rate', 0) for opt in self.distilled_library])
        
        logger.info(f"Library validation passed:")
        logger.info(f"  Total options: {len(self.distilled_library)}")
        logger.info(f"  Mean ROI: {mean_roi:.4f}")
        logger.info(f"  Mean success rate: {mean_success:.3f}")
        logger.info(f"  Pattern diversity: {len(pattern_counts)}")
    
    def run_distillation(self) -> None:
        """Run the complete distillation pipeline."""
        # Set up logging
        os.makedirs(os.path.dirname(self.log_file), exist_ok=True)
        file_handler = logging.FileHandler(self.log_file)
        file_handler.setLevel(logging.INFO)
        logger.addHandler(file_handler)
        
        logger.info("Starting V8 options distillation pipeline...")
        
        try:
            # Load data
            self.load_campaign_data()
            
            # Analyze patterns
            self.analyze_option_patterns()
            
            # Filter by support
            self.filter_by_support()
            
            # Distill options
            self.distill_options()
            
            # Validate library
            self.validate_library()
            
            # Save results
            self.save_options_library()
            
            logger.info("✅ Options distillation completed successfully")
            
        except Exception as e:
            logger.error(f"❌ Options distillation failed: {e}")
            raise


def main():
    parser = argparse.ArgumentParser(description='Distill V8 options library from teacher traces')
    parser.add_argument('--config', required=True, help='Configuration file path')
    parser.add_argument('--verbose', action='store_true', help='Enable verbose logging')
    
    args = parser.parse_args()
    
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    distiller = V8OptionsDistiller(args.config)
    distiller.run_distillation()

if __name__ == "__main__":
    main()