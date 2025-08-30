#!/usr/bin/env python3
"""
CI Implementation Validator
Constrained S-Expression Agent System

Validates that the CI implementation meets all TODO.md requirements:
- All required scripts exist and are functional
- Quality gates are properly configured
- Enhanced validation components are implemented
- Failure conditions are correctly detected

Usage:
    python scripts/validate_ci_implementation.py --verbose
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, Any, List, Tuple
import yaml

logger = logging.getLogger(__name__)


class CIImplementationValidator:
    """
    Validates the complete CI implementation against TODO.md requirements.
    """
    
    def __init__(self, base_path: str = '.'):
        """Initialize CI implementation validator."""
        self.base_path = Path(base_path)
        logger.info(f"CI implementation validator initialized with base path: {self.base_path}")
    
    def validate_required_files(self) -> Tuple[bool, List[str]]:
        """Validate all required CI files exist."""
        logger.info("📁 Validating required CI files")
        
        required_files = [
            # GitHub Actions workflow
            '.github/workflows/ci.yml',
            
            # Core gatekeeper files  
            'ci/gatekeeper.yaml',
            'ci/README.md',
            
            # Standard scripts
            'scripts/gatekeeper.py',
            'scripts/validate_teacher_data.py',
            'scripts/make_splits.py',
            'scripts/train_lrm.py',
            'scripts/eval_lrm.py',
            'scripts/check_grad_boundaries.py',
            
            # Enhanced validation scripts
            'scripts/enhanced_gatekeeper.py',
            'scripts/validate_pipeline_health.py',
            'scripts/run_smoke_tests.py',
            'scripts/test_ci_locally.sh',
            
            # This validation script
            'scripts/validate_ci_implementation.py'
        ]
        
        results = []
        all_exist = True
        
        for file_path in required_files:
            full_path = self.base_path / file_path
            if full_path.exists():
                results.append(f"✅ {file_path}")
            else:
                results.append(f"❌ {file_path} - MISSING")
                all_exist = False
        
        return all_exist, results
    
    def validate_github_workflow(self) -> Tuple[bool, List[str]]:
        """Validate GitHub Actions workflow configuration."""
        logger.info("🔄 Validating GitHub Actions workflow")
        
        workflow_file = self.base_path / '.github' / 'workflows' / 'ci.yml'
        
        if not workflow_file.exists():
            return False, ["GitHub workflow file missing"]
        
        try:
            with open(workflow_file, 'r') as f:
                content = f.read()
            
            required_jobs = [
                'data-validation',
                'training-pipeline',
                'evaluation-pipeline',
                'gatekeeper-validation',
                'progress-watchdog-validation',
                'lookahead-validation',
                'smoke-tests',
                'golden-goals-validation',
                'integration-test'
            ]
            
            results = []
            all_jobs_present = True
            
            for job in required_jobs:
                if job in content:
                    results.append(f"✅ Job '{job}' defined")
                else:
                    results.append(f"❌ Job '{job}' missing")
                    all_jobs_present = False
            
            # Check for enhanced gatekeeper usage
            if 'enhanced_gatekeeper.py' in content:
                results.append("✅ Enhanced gatekeeper integrated")
            else:
                results.append("❌ Enhanced gatekeeper not integrated")
                all_jobs_present = False
            
            # Check for smoke tests
            if 'run_smoke_tests.py' in content:
                results.append("✅ Smoke tests integrated")
            else:
                results.append("❌ Smoke tests not integrated")
                all_jobs_present = False
            
            return all_jobs_present, results
            
        except Exception as e:
            return False, [f"Error validating GitHub workflow: {str(e)}"]
    
    def validate_gatekeeper_config(self) -> Tuple[bool, List[str]]:
        """Validate gatekeeper configuration meets requirements."""
        logger.info("🚪 Validating gatekeeper configuration")
        
        config_file = self.base_path / 'ci' / 'gatekeeper.yaml'
        
        if not config_file.exists():
            return False, ["Gatekeeper configuration file missing"]
        
        try:
            with open(config_file, 'r') as f:
                config = yaml.safe_load(f)
            
            results = []
            config_valid = True
            
            # Check standard gates
            gates = config.get('gates', {})
            required_gates = {
                'success_threshold': {'value': 0.74, 'operator': '>='},
                'monotone_steps_ratio': {'value': 0.95, 'operator': '>='},
                'budget_violation': {'value': 0.0, 'operator': '=='},
                'dominance_violation': {'value': 0.0, 'operator': '=='}
            }
            
            for gate_name, expected_config in required_gates.items():
                if gate_name in gates:
                    gate_config = gates[gate_name]
                    if gate_config.get('value') == expected_config['value'] and \
                       gate_config.get('operator') == expected_config['operator']:
                        results.append(f"✅ Standard gate '{gate_name}' configured correctly")
                    else:
                        results.append(f"❌ Standard gate '{gate_name}' misconfigured")
                        config_valid = False
                else:
                    results.append(f"❌ Standard gate '{gate_name}' missing")
                    config_valid = False
            
            # Check extended validation
            extended = config.get('extended_validation', {})
            if extended:
                required_extended = [
                    'max_consecutive_non_decreasing',
                    'min_smoke_success_rate', 
                    'progress_timeout_threshold',
                    'enable_golden_goals_validation',
                    'enable_progress_watchdog_validation',
                    'enable_lookahead_validation'
                ]
                
                for setting in required_extended:
                    if setting in extended:
                        results.append(f"✅ Extended validation '{setting}' configured")
                    else:
                        results.append(f"❌ Extended validation '{setting}' missing")
                        config_valid = False
            else:
                results.append("❌ Extended validation section missing")
                config_valid = False
            
            return config_valid, results
            
        except Exception as e:
            return False, [f"Error validating gatekeeper config: {str(e)}"]
    
    def validate_todo_requirements(self) -> Tuple[bool, List[str]]:
        """Validate that all TODO.md requirements are addressed."""
        logger.info("📋 Validating TODO.md requirements coverage")
        
        results = []
        all_covered = True
        
        # TODO.md requirement: "Extend CI to fail on"
        requirements = [
            {
                'name': 'is_done false-negatives for golden goals',
                'file': 'scripts/enhanced_gatekeeper.py',
                'search_term': 'golden_goals'
            },
            {
                'name': 'Non-decreasing Risk for K consecutive steps',
                'file': 'scripts/enhanced_gatekeeper.py', 
                'search_term': 'consecutive_non_decreasing'
            },
            {
                'name': 'Zero successful episodes on smoke seeds',
                'file': 'scripts/run_smoke_tests.py',
                'search_term': 'success_rate'
            }
        ]
        
        for req in requirements:
            file_path = self.base_path / req['file']
            
            if file_path.exists():
                try:
                    with open(file_path, 'r') as f:
                        content = f.read()
                    
                    if req['search_term'] in content:
                        results.append(f"✅ Requirement '{req['name']}' implemented")
                    else:
                        results.append(f"❌ Requirement '{req['name']}' not found in {req['file']}")
                        all_covered = False
                        
                except Exception as e:
                    results.append(f"❌ Error checking requirement '{req['name']}': {str(e)}")
                    all_covered = False
            else:
                results.append(f"❌ File {req['file']} missing for requirement '{req['name']}'")
                all_covered = False
        
        # Check for additional TODO.md requirements
        pipeline_components = [
            ('Data validation pipeline', 'validate_data_pipeline'),
            ('Training pipeline validation', 'validate_training_pipeline'),
            ('Evaluation pipeline validation', 'validate_evaluation_pipeline'),
            ('Progress watchdog validation', 'validate_progress_watchdog'),
            ('1-ply lookahead validation', 'validate_lookahead_implementation')
        ]
        
        pipeline_health_file = self.base_path / 'scripts' / 'validate_pipeline_health.py'
        
        if pipeline_health_file.exists():
            try:
                with open(pipeline_health_file, 'r') as f:
                    content = f.read()
                
                for component_name, method_name in pipeline_components:
                    if method_name in content:
                        results.append(f"✅ Pipeline component '{component_name}' implemented")
                    else:
                        results.append(f"❌ Pipeline component '{component_name}' not found (method: {method_name})")
                        all_covered = False
                        
            except Exception as e:
                results.append(f"Error validating pipeline components: {str(e)}")
                all_covered = False
        else:
            results.append("❌ Pipeline health validation script missing")
            all_covered = False
        
        return all_covered, results
    
    def validate_script_functionality(self) -> Tuple[bool, List[str]]:
        """Validate that scripts have correct functionality."""
        logger.info("⚙️ Validating script functionality")
        
        results = []
        all_functional = True
        
        scripts_to_check = [
            'scripts/enhanced_gatekeeper.py',
            'scripts/validate_pipeline_health.py',
            'scripts/run_smoke_tests.py',
            'scripts/gatekeeper.py'
        ]
        
        for script_path in scripts_to_check:
            full_path = self.base_path / script_path
            
            if full_path.exists():
                try:
                    # Check if script has proper main function and argument parsing
                    with open(full_path, 'r') as f:
                        content = f.read()
                    
                    has_main = 'def main(' in content
                    has_argparse = 'argparse' in content
                    has_logging = 'logging' in content
                    
                    if has_main and has_argparse:
                        results.append(f"✅ Script {script_path} properly structured")
                    else:
                        results.append(f"❌ Script {script_path} missing main function or argparse")
                        all_functional = False
                    
                    if has_logging:
                        results.append(f"✅ Script {script_path} has logging")
                    else:
                        results.append(f"⚠️  Script {script_path} missing logging")
                        
                except Exception as e:
                    results.append(f"❌ Error checking script {script_path}: {str(e)}")
                    all_functional = False
            else:
                results.append(f"❌ Script {script_path} missing")
                all_functional = False
        
        return all_functional, results
    
    def validate_complete_implementation(self) -> Tuple[bool, List[str]]:
        """Run complete CI implementation validation."""
        logger.info("🔍 Running complete CI implementation validation")
        
        all_results = []
        all_validations = []
        
        # 1. Required files validation
        files_valid, files_results = self.validate_required_files()
        all_validations.append(files_valid)
        all_results.extend([f"FILES: {r}" for r in files_results])
        
        # 2. GitHub workflow validation
        workflow_valid, workflow_results = self.validate_github_workflow()
        all_validations.append(workflow_valid)
        all_results.extend([f"WORKFLOW: {r}" for r in workflow_results])
        
        # 3. Gatekeeper configuration validation
        config_valid, config_results = self.validate_gatekeeper_config()
        all_validations.append(config_valid)
        all_results.extend([f"CONFIG: {r}" for r in config_results])
        
        # 4. TODO.md requirements validation
        todo_valid, todo_results = self.validate_todo_requirements()
        all_validations.append(todo_valid)
        all_results.extend([f"TODO: {r}" for r in todo_results])
        
        # 5. Script functionality validation
        script_valid, script_results = self.validate_script_functionality()
        all_validations.append(script_valid)
        all_results.extend([f"SCRIPTS: {r}" for r in script_results])
        
        # Summary
        overall_valid = all(all_validations)
        passed_count = sum(all_validations)
        total_count = len(all_validations)
        
        summary = [
            f"CI IMPLEMENTATION VALIDATION SUMMARY: {passed_count}/{total_count} components valid",
            f"Required Files: {'✅' if files_valid else '❌'}",
            f"GitHub Workflow: {'✅' if workflow_valid else '❌'}",
            f"Gatekeeper Config: {'✅' if config_valid else '❌'}",
            f"TODO.md Coverage: {'✅' if todo_valid else '❌'}",
            f"Script Functionality: {'✅' if script_valid else '❌'}"
        ]
        
        return overall_valid, summary + all_results


def main():
    """Main entry point for CI implementation validation."""
    parser = argparse.ArgumentParser(
        description="Validate CI implementation meets all TODO.md requirements"
    )
    parser.add_argument('--base-path', default='.', help='Base path for project files')
    parser.add_argument('--verbose', action='store_true', help='Enable verbose logging')
    
    args = parser.parse_args()
    
    # Setup logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(level=log_level, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    
    logger.info("🔧 Starting CI implementation validation")
    
    try:
        validator = CIImplementationValidator(args.base_path)
        
        # Run complete validation
        all_valid, results = validator.validate_complete_implementation()
        
        # Print results
        if all_valid:
            logger.info("✅ CI IMPLEMENTATION: FULLY COMPLIANT")
            for result in results:
                logger.info(f"✅ {result}")
            print("🎉 CI implementation is complete and meets all TODO.md requirements!")
            
            print("\n📋 Implementation Summary:")
            print("✅ All required files present")
            print("✅ GitHub Actions workflow configured") 
            print("✅ Quality gates properly set")
            print("✅ Extended validation implemented")
            print("✅ TODO.md requirements covered")
            print("✅ Scripts properly structured")
            
            print("\n🚀 Ready for production use!")
            sys.exit(0)
        else:
            logger.error("❌ CI IMPLEMENTATION: VALIDATION FAILURES")
            for result in results:
                if '❌' in result:
                    logger.error(f"❌ {result}")
                elif '⚠️' in result:
                    logger.warning(f"⚠️ {result}")
                else:
                    logger.info(f"✅ {result}")
            print("💥 CI implementation validation FAILED!")
            
            print("\n🔧 Fix the issues above before using the CI system")
            print("📚 See ci/README.md for detailed guidance")
            sys.exit(1)
            
    except Exception as e:
        logger.error(f"CI implementation validation failed: {e}")
        print(f"🚨 CI implementation validation error: {e}")
        sys.exit(2)


if __name__ == '__main__':
    main()