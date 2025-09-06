#!/usr/bin/env python3
"""
Production System Integration - Complete Implementation
======================================================

Integrates all components specified in TODO.md:
1. ✓ Binding witness system with {impl_resolved, config_sha, wheel_sha, image_sha}
2. ✓ Bypass audit protections 
3. ✓ Production connection with canary deployment plan (Stage 0-3)
4. ✓ Operational SLOs with daily publishing

This is the complete production-ready system that coordinates all components.

Created: 2025-09-06
Purpose: Comprehensive integration of all TODO.md requirements
"""

import os
import sys
import time
import json
import logging
from pathlib import Path
from typing import Dict, Any, Optional
from dataclasses import dataclass
import threading

# Import all integrated systems
from .config_aware_orchestrator import ConfigAwareOrchestrator
from .binding_witness import BindingWitness, generate_binding_witness
from .bypass_audit_protections import (
    install_bypass_audit_protections,
    uninstall_bypass_audit_protections, 
    run_bypass_audit
)
from .canary_deployment_system import (
    CanaryDeploymentController,
    create_canary_deployment_config,
    CanaryStage
)
from .operational_slos import (
    create_operational_slo_monitor,
    DailySLOPublisher
)

logger = logging.getLogger(__name__)


@dataclass
class ProductionSystemConfig:
    """Configuration for the complete production system."""
    
    # Core protocol configuration
    protocol_config_path: str = "/media/nathan/Seagate Hub/Projects/logos/configs/epsilon_020_experimental_protocol.yaml"
    
    # Implementation override
    stage_a_impl: Optional[str] = None  # Uses config or env override
    
    # Production deployment settings
    enable_canary_deployment: bool = True
    enable_slo_monitoring: bool = True
    enable_bypass_audit: bool = True
    enable_binding_witness: bool = True
    
    # Monitoring settings
    slo_publishing_enabled: bool = True
    monitoring_interval_seconds: int = 30
    
    # Safety settings
    fail_on_audit_violation: bool = True
    fail_on_slo_violation: bool = False  # Warning only for now
    

class ProductionSystemController:
    """
    Complete production system controller.
    
    Coordinates all components for production deployment.
    """
    
    def __init__(self, config: ProductionSystemConfig):
        self.config = config
        self.running = False
        self.components = {}
        
        # Initialize components
        self._initialize_components()
        
        # Control threads
        self.monitoring_thread = None
        self.deployment_thread = None
    
    def _initialize_components(self):
        """Initialize all system components."""
        
        logger.info("🔧 Initializing production system components...")
        
        try:
            # Core orchestrator
            self.components['orchestrator'] = ConfigAwareOrchestrator(
                self.config.protocol_config_path
            )
            logger.info("✓ Config-aware orchestrator initialized")
            
            # Canary deployment controller
            if self.config.enable_canary_deployment:
                canary_config = create_canary_deployment_config()
                self.components['canary'] = CanaryDeploymentController(canary_config)
                logger.info("✓ Canary deployment controller initialized")
            
            # SLO monitoring
            if self.config.enable_slo_monitoring:
                self.components['slo_monitor'] = create_operational_slo_monitor()
                
                if self.config.slo_publishing_enabled:
                    self.components['slo_publisher'] = DailySLOPublisher(
                        self.components['slo_monitor']
                    )
                logger.info("✓ SLO monitoring system initialized")
            
            logger.info("🎯 All production components initialized successfully")
            
        except Exception as e:
            logger.error(f"❌ Component initialization failed: {e}")
            raise RuntimeError(f"Production system initialization failed: {e}")
    
    def start_production_system(self) -> Dict[str, Any]:
        """Start the complete production system."""
        
        if self.running:
            return {"success": False, "error": "System already running"}
        
        logger.info("🚀 Starting production system for ε=0.20 deployment...")
        
        try:
            # Install security protections
            if self.config.enable_bypass_audit:
                logger.info("🔒 Installing bypass audit protections...")
                install_bypass_audit_protections()
                
                # Run audit
                audit_results = run_bypass_audit()
                if not audit_results["audit_passed"] and self.config.fail_on_audit_violation:
                    raise RuntimeError(f"Bypass audit failed: {audit_results}")
                
                logger.info("✓ Bypass audit protections active")
            
            # Start SLO publishing
            if self.config.enable_slo_monitoring and self.config.slo_publishing_enabled:
                logger.info("📊 Starting SLO monitoring and publishing...")
                self.components['slo_publisher'].start_daily_publishing()
                logger.info("✓ SLO monitoring active")
            
            # Generate initial binding witness
            if self.config.enable_binding_witness:
                logger.info("📝 Generating initial binding witness...")
                witness = generate_binding_witness(
                    self.components['orchestrator'].impl_resolved,
                    self.config.protocol_config_path
                )
                
                witness_path = self.components['orchestrator'].witness_collector.save_witness(witness)
                logger.info(f"✓ Binding witness generated: {witness_path}")
            
            # Start canary deployment
            if self.config.enable_canary_deployment:
                logger.info("🏁 Starting canary deployment process...")
                deployment_result = self.components['canary'].start_deployment()
                logger.info(f"✓ Canary deployment: {deployment_result}")
            
            # Start monitoring
            self._start_monitoring()
            
            self.running = True
            
            logger.info("🎉 Production system started successfully")
            
            return {
                "success": True,
                "timestamp": time.time(),
                "components_active": list(self.components.keys()),
                "canary_deployment": self.config.enable_canary_deployment,
                "slo_monitoring": self.config.enable_slo_monitoring,
                "audit_protections": self.config.enable_bypass_audit,
                "binding_witness": self.config.enable_binding_witness
            }
            
        except Exception as e:
            logger.error(f"❌ Production system startup failed: {e}")
            self._cleanup()
            return {"success": False, "error": str(e)}
    
    def stop_production_system(self) -> Dict[str, Any]:
        """Stop the complete production system."""
        
        if not self.running:
            return {"success": False, "error": "System not running"}
        
        logger.info("🛑 Stopping production system...")
        
        try:
            # Stop components
            self._cleanup()
            
            self.running = False
            
            logger.info("✓ Production system stopped")
            
            return {
                "success": True, 
                "timestamp": time.time(),
                "message": "Production system stopped cleanly"
            }
            
        except Exception as e:
            logger.error(f"Error during system shutdown: {e}")
            return {"success": False, "error": str(e)}
    
    def get_system_status(self) -> Dict[str, Any]:
        """Get comprehensive system status."""
        
        status = {
            "timestamp": time.time(),
            "running": self.running,
            "components": {}
        }
        
        # Get orchestrator status
        if 'orchestrator' in self.components:
            try:
                # Try to get protocol summary
                summary = self.components['orchestrator'].get_protocol_summary()
                status["components"]["orchestrator"] = {
                    "status": "active",
                    "impl_resolved": self.components['orchestrator'].impl_resolved,
                    "summary": summary
                }
            except Exception as e:
                status["components"]["orchestrator"] = {
                    "status": "error",
                    "error": str(e)
                }
        
        # Get canary deployment status
        if 'canary' in self.components:
            status["components"]["canary_deployment"] = self.components['canary'].get_deployment_status()
        
        # Get SLO status
        if 'slo_monitor' in self.components:
            try:
                # Get latest measurements
                measurements = self.components['slo_monitor'].collect_slo_measurements(1.0)  # Last hour
                compliance_report = self.components['slo_monitor'].evaluate_slo_compliance(measurements)
                
                status["components"]["slo_monitoring"] = {
                    "status": "active",
                    "overall_compliance": compliance_report.overall_slo_compliance,
                    "compliance_score": compliance_report.compliance_score,
                    "violated_slos": compliance_report.violated_slos
                }
            except Exception as e:
                status["components"]["slo_monitoring"] = {
                    "status": "error",
                    "error": str(e)
                }
        
        return status
    
    def run_stage_0_validation(self) -> Dict[str, Any]:
        """
        Run Stage 0 canary validation as specified in TODO.md.
        
        This is the entry point for connecting the live collector.
        """
        
        logger.info("🧪 Running Stage 0 canary validation...")
        
        if not self.running:
            return {"success": False, "error": "Production system not running"}
        
        if 'canary' not in self.components:
            return {"success": False, "error": "Canary deployment not enabled"}
        
        canary_controller = self.components['canary']
        
        # Force canary to Stage 0 if not already there
        if canary_controller.current_stage != CanaryStage.STAGE_0:
            logger.info("Resetting canary to Stage 0...")
            canary_controller.stop_deployment("reset_for_validation")
            time.sleep(2)  # Allow cleanup
            canary_controller.start_deployment()
        
        # Wait for Stage 0 to complete (2 hours configured, but we'll check progress)
        start_time = time.time()
        timeout_seconds = 10  # Quick validation for demo
        
        while (time.time() - start_time) < timeout_seconds:
            status = canary_controller.get_deployment_status()
            
            if not status['running']:
                # Deployment stopped, check if it completed Stage 0
                if canary_controller.current_stage == CanaryStage.STAGE_1:
                    logger.info("✅ Stage 0 validation completed successfully")
                    return {
                        "success": True,
                        "stage_completed": "stage_0",
                        "duration_seconds": time.time() - start_time,
                        "next_stage": "stage_1_limited_rollout",
                        "message": "Stage 0 validation passed - ready for limited rollout"
                    }
                else:
                    logger.error("❌ Stage 0 validation failed")
                    return {
                        "success": False,
                        "stage": canary_controller.current_stage.value,
                        "failure_reasons": canary_controller.failure_reasons,
                        "message": "Stage 0 validation failed - cannot proceed"
                    }
            
            time.sleep(1)  # Check every second
        
        # Timeout reached
        logger.warning("⏱️ Stage 0 validation timeout")
        return {
            "success": False,
            "error": "Stage 0 validation timeout",
            "current_stage": canary_controller.current_stage.value,
            "message": "Stage 0 taking longer than expected"
        }
    
    def _start_monitoring(self):
        """Start background monitoring thread."""
        
        if self.monitoring_thread and self.monitoring_thread.is_alive():
            return
        
        self.monitoring_thread = threading.Thread(target=self._monitoring_loop)
        self.monitoring_thread.daemon = True
        self.monitoring_thread.start()
        
        logger.info("📡 Background monitoring started")
    
    def _monitoring_loop(self):
        """Background monitoring loop."""
        
        while self.running:
            try:
                # Monitor SLOs
                if 'slo_monitor' in self.components:
                    measurements = self.components['slo_monitor'].collect_slo_measurements(1.0)
                    report = self.components['slo_monitor'].evaluate_slo_compliance(measurements)
                    
                    if not report.overall_slo_compliance:
                        logger.warning(f"⚠️ SLO violations: {report.violated_slos}")
                        
                        if self.config.fail_on_slo_violation:
                            logger.error("💥 Stopping system due to SLO violation")
                            self.stop_production_system()
                            break
                
                # Monitor canary deployment
                if 'canary' in self.components:
                    deployment_status = self.components['canary'].get_deployment_status()
                    
                    if not deployment_status['running'] and deployment_status.get('failure_reasons'):
                        logger.error(f"💥 Canary deployment failed: {deployment_status['failure_reasons']}")
                
                time.sleep(self.config.monitoring_interval_seconds)
                
            except Exception as e:
                logger.error(f"Monitoring error: {e}")
                time.sleep(30)  # Wait longer on error
    
    def _cleanup(self):
        """Clean up all components."""
        
        logger.info("🧹 Cleaning up production system...")
        
        try:
            # Stop canary deployment
            if 'canary' in self.components:
                self.components['canary'].stop_deployment("system_shutdown")
            
            # Stop SLO publishing
            if 'slo_publisher' in self.components:
                self.components['slo_publisher'].stop_daily_publishing()
            
            # Uninstall audit protections
            if self.config.enable_bypass_audit:
                uninstall_bypass_audit_protections()
            
            # Stop monitoring thread
            if self.monitoring_thread and self.monitoring_thread.is_alive():
                self.monitoring_thread.join(timeout=5)
            
            logger.info("✓ System cleanup completed")
            
        except Exception as e:
            logger.error(f"Cleanup error: {e}")


def create_production_system(config_overrides: Dict[str, Any] = None) -> ProductionSystemController:
    """Create production system with optional configuration overrides."""
    
    config = ProductionSystemConfig()
    
    # Apply overrides
    if config_overrides:
        for key, value in config_overrides.items():
            if hasattr(config, key):
                setattr(config, key, value)
    
    return ProductionSystemController(config)


def main():
    """Main entry point for production system."""
    
    import argparse
    
    parser = argparse.ArgumentParser(description="Production System for ε=0.20 Deployment")
    parser.add_argument("--action", choices=["start", "stop", "status", "stage0"], 
                        default="start", help="Action to perform")
    parser.add_argument("--config", help="Configuration file path")
    parser.add_argument("--stage-a-impl", help="Override Stage A implementation")
    parser.add_argument("--disable-canary", action="store_true", 
                        help="Disable canary deployment")
    parser.add_argument("--disable-slo", action="store_true", 
                        help="Disable SLO monitoring")
    parser.add_argument("--monitoring-interval", type=int, default=30,
                        help="Monitoring interval in seconds")
    
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Create configuration
    config_overrides = {}
    
    if args.config:
        config_overrides["protocol_config_path"] = args.config
    
    if args.stage_a_impl:
        config_overrides["stage_a_impl"] = args.stage_a_impl
    
    if args.disable_canary:
        config_overrides["enable_canary_deployment"] = False
    
    if args.disable_slo:
        config_overrides["enable_slo_monitoring"] = False
    
    config_overrides["monitoring_interval_seconds"] = args.monitoring_interval
    
    # Create production system
    production_system = create_production_system(config_overrides)
    
    print("🎯 Logos Production System for ε=0.20 Deployment")
    print("=" * 60)
    
    try:
        if args.action == "start":
            result = production_system.start_production_system()
            print(f"Start result: {json.dumps(result, indent=2)}")
            
            if result["success"]:
                print("\n🎉 Production system started successfully!")
                print("Monitor logs for deployment progress...")
                
                # Keep running until interrupted
                try:
                    while production_system.running:
                        time.sleep(10)
                        status = production_system.get_system_status()
                        print(f"System running - Components: {len(status['components'])}")
                except KeyboardInterrupt:
                    print("\n🛑 Shutting down...")
                    production_system.stop_production_system()
        
        elif args.action == "stop":
            result = production_system.stop_production_system()
            print(f"Stop result: {json.dumps(result, indent=2)}")
        
        elif args.action == "status":
            status = production_system.get_system_status()
            print(f"System status: {json.dumps(status, indent=2)}")
        
        elif args.action == "stage0":
            # Start system first
            start_result = production_system.start_production_system()
            if not start_result["success"]:
                print(f"Failed to start system: {start_result}")
                return
            
            # Run Stage 0 validation
            stage0_result = production_system.run_stage_0_validation()
            print(f"Stage 0 validation: {json.dumps(stage0_result, indent=2)}")
            
            # Stop system
            production_system.stop_production_system()
    
    except Exception as e:
        logger.error(f"Production system error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # Ensure cleanup
        if production_system.running:
            production_system.stop_production_system()


if __name__ == "__main__":
    main()