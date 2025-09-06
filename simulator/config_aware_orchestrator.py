#!/usr/bin/env python3
"""
Config-Aware Orchestrator with Dynamic Implementation Binding
=============================================================

Implements dynamic binding to route Stage A execution to clean implementation
based on config and environment variable overrides.

Created: 2025-09-06
Purpose: Provide indirection layer that resolves implementation at runtime
"""

import os
import importlib
import logging
import yaml
from typing import Any, Dict
from pathlib import Path
from .binding_witness import BindingWitness, generate_binding_witness
from .bypass_audit_protections import (
    install_bypass_audit_protections, 
    uninstall_bypass_audit_protections,
    run_bypass_audit
)

logger = logging.getLogger(__name__)


class ConfigAwareOrchestrator:
    """
    Orchestrator that dynamically binds to implementation based on configuration.
    """
    
    def __init__(self, config_path: str):
        """Initialize with configuration-driven implementation binding."""
        
        self.config_path = config_path
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Initialize binding witness collector
        self.witness_collector = BindingWitness()
        
        # Resolve implementation with env override capability
        impl = os.getenv(
            "LRM_STAGE_A_IMPL",
            self.config["experimental_protocol"].get(
                "stage_a_impl", 
                "simulator.clean_automated_staging_system:StageACollector"
            )
        )
        
        # Parse module:class format
        if ":" not in impl:
            raise ValueError(f"Implementation must be in format 'module:class', got: {impl}")
        
        mod_name, cls_name = impl.split(":", 1)
        
        # Load the implementation
        try:
            module = importlib.import_module(mod_name)
            self.CollectorClass = getattr(module, cls_name)
            self.impl_resolved = impl
            logger.info(f"Resolved Stage A implementation: {impl}")
            
            # Log import for witness validation
            self._log_imports(mod_name)
            
        except ImportError as e:
            if "quarantined" in str(e).lower():
                raise ImportError(
                    f"Quarantined module access blocked: {mod_name}. "
                    f"Set LRM_STAGE_A_IMPL or update configs/epsilon_020_experimental_protocol.yaml"
                ) from e
            else:
                raise ImportError(f"Failed to import {mod_name}: {e}") from e
        except AttributeError as e:
            raise AttributeError(f"Class {cls_name} not found in {mod_name}: {e}") from e
    
    def _log_imports(self, module_name: str):
        """Log imports for witness validation."""
        
        import_log_path = Path("artifacts/imports_loaded.json")
        import_log_path.parent.mkdir(parents=True, exist_ok=True)
        
        import json
        
        # Read existing imports
        imports = []
        if import_log_path.exists():
            try:
                with open(import_log_path, 'r') as f:
                    data = json.load(f)
                    imports = data.get('imports_loaded', [])
            except (json.JSONDecodeError, KeyError):
                imports = []
        
        # Add this import
        module_path = f"{module_name.replace('.', '/')}.py"
        if module_path not in imports:
            imports.append(module_path)
        
        # Write updated imports
        with open(import_log_path, 'w') as f:
            import time
            json.dump({
                'imports_loaded': imports,
                'imports_blocked': [],
                'stage_a_impl': self.impl_resolved,
                'timestamp': time.time()
            }, f, indent=2)
    
    def create_collector(self):
        """Create a collector instance using the resolved implementation."""
        return self.CollectorClass(self.config_path)
    
    def run_protocol(self):
        """Run the experimental protocol using the resolved implementation."""
        
        try:
            # Install bypass audit protections
            logger.info("Installing bypass audit protections...")
            install_bypass_audit_protections()
            
            # Run comprehensive bypass audit
            audit_results = run_bypass_audit()
            if not audit_results["audit_passed"]:
                raise RuntimeError(f"Bypass audit failed: {audit_results}")
            
            logger.info("✓ Bypass audit protections active and validated")
            
            # Generate binding witness before execution
            witness = self.witness_collector.generate_witness(
                self.impl_resolved, 
                self.config_path
            )
            
            # Save witness for CI validation
            witness_path = self.witness_collector.save_witness(witness)
            logger.info(f"Binding witness saved: {witness_path}")
            
            # Validate no quarantine access
            if not witness["modules"]["quarantine_validation"]["validation_passed"]:
                violations = witness["modules"]["quarantine_validation"]["quarantine_violations"]
                raise RuntimeError(f"Quarantined modules detected: {violations}")
            
            logger.info(f"✓ Runtime binding validated: {witness['witness_hash'][:12]}...")
            
            # Execute protocol
            collector = self.create_collector()
            result = collector.run_protocol()
            
            # Add witness information to result
            if hasattr(result, 'details'):
                result.details['binding_witness'] = {
                    'witness_hash': witness['witness_hash'],
                    'witness_path': witness_path,
                    'impl_resolved': witness['binding']['impl_resolved'],
                    'config_sha': witness['binding']['config_sha']
                }
                result.details['bypass_audit'] = {
                    'audit_passed': audit_results['audit_passed'],
                    'protections_installed': True,
                    'audit_timestamp': audit_results['timestamp']
                }
            
            return result
            
        finally:
            # Always uninstall protections on exit
            logger.info("Uninstalling bypass audit protections...")
            uninstall_bypass_audit_protections()
    
    def get_protocol_summary(self):
        """Get protocol summary from the resolved implementation."""
        collector = self.create_collector()
        if hasattr(collector, 'get_protocol_summary'):
            return collector.get_protocol_summary()
        else:
            return {"error": "Protocol summary not available"}


def main():
    """Main execution function that uses config binding."""
    
    import argparse
    
    parser = argparse.ArgumentParser(description="Config-Aware Experimental Protocol")
    parser.add_argument(
        "--config",
        default="/media/nathan/Seagate Hub/Projects/logos/configs/epsilon_020_experimental_protocol.yaml",
        help="Path to experimental protocol configuration"
    )
    
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    try:
        orchestrator = ConfigAwareOrchestrator(args.config)
        result = orchestrator.run_protocol()
        
        print("\n📊 EXPERIMENTAL PROTOCOL SUMMARY")
        print("=" * 60)
        print(f"Implementation: {orchestrator.impl_resolved}")
        print(f"Success: {result.success}")
        print(f"Stage: {result.stage}")
        print(f"Episodes: {result.episodes_collected}")
        print(f"Recommendation: {result.recommendation}")
        
    except Exception as e:
        logger.error(f"Protocol execution failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()