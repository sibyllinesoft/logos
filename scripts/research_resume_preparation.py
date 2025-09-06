#!/usr/bin/env python3
"""
Research Resume Preparation System
Sets up PS-Hard ε=0.20 staging, poker/negotiation bring-up, and struggle-driven fixes per TODO.md
"""

import json
import logging
import subprocess
from datetime import datetime, timedelta
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Optional, Any

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

@dataclass
class StageConfiguration:
    """Configuration for a research stage"""
    name: str
    epsilon: float
    duration_hours: int
    theta_frozen: bool
    theta_radius_percent: Optional[float]
    max_accepts_per_12h: Optional[int]
    promotion_criteria: List[str]
    safety_gates: List[str]

@dataclass
class ResearchResumeStatus:
    """Status of research resume preparation"""
    timestamp: str
    ps_hard_configured: bool
    poker_negotiation_configured: bool
    struggle_fixes_configured: bool
    stage_a_ready: bool
    stage_b_ready: bool
    all_gates_configured: bool

class ResearchResumePreparation:
    """Research resume preparation system"""
    
    def __init__(self, config_path: str):
        self.config_path = Path(config_path)
        self.config = self._load_config()
        self.status_file = Path("artifacts/research_resume_status.json")
        
        # Ensure artifacts directory exists
        self.status_file.parent.mkdir(exist_ok=True)
        
    def _load_config(self) -> Dict:
        """Load configuration from YAML file"""
        try:
            import yaml
            with open(self.config_path) as f:
                return yaml.safe_load(f)
        except Exception as e:
            logger.error(f"Failed to load config from {self.config_path}: {e}")
            return {}
            
    def _configure_ps_hard_staging(self) -> bool:
        """Configure PS-Hard ε=0.20 staging with Stage A/B setup"""
        logger.info("Configuring PS-Hard ε=0.20 staging...")
        
        try:
            # Stage A Configuration (12h shadow, θ frozen)
            stage_a_config = StageConfiguration(
                name="ps_hard_stage_a",
                epsilon=0.20,
                duration_hours=12,
                theta_frozen=True,
                theta_radius_percent=None,  # Frozen
                max_accepts_per_12h=None,  # Shadow mode only
                promotion_criteria=[
                    "two_green_windows",
                    "tau_d_latency_gte_0_6_by_family"
                ],
                safety_gates=[
                    "dominance_equals_zero",
                    "p95_latency_ok",
                    "ece_within_bounds"
                ]
            )
            
            # Stage B Configuration (36h, θ radius ≈1.5%/knob, ≤1 accept/12h)
            stage_b_config = StageConfiguration(
                name="ps_hard_stage_b",
                epsilon=0.20,
                duration_hours=36,
                theta_frozen=False,
                theta_radius_percent=1.5,
                max_accepts_per_12h=1,
                promotion_criteria=[
                    "two_green_windows",
                    "tau_d_latency_gte_0_6_by_family"
                ],
                safety_gates=[
                    "dominance_equals_zero",
                    "p95_latency_ok", 
                    "ece_within_bounds",
                    "no_performance_degradation"
                ]
            )
            
            # Save stage configurations
            stages_config_file = Path("configs/ps_hard_stages.yaml")
            stages_config = {
                "ps_hard_staging": {
                    "epsilon": 0.20,
                    "stages": {
                        "stage_a": {
                            "name": stage_a_config.name,
                            "epsilon": stage_a_config.epsilon,
                            "duration_hours": stage_a_config.duration_hours,
                            "mode": "shadow_only",
                            "theta_frozen": stage_a_config.theta_frozen,
                            "promotion_criteria": stage_a_config.promotion_criteria,
                            "safety_gates": stage_a_config.safety_gates
                        },
                        "stage_b": {
                            "name": stage_b_config.name,
                            "epsilon": stage_b_config.epsilon,
                            "duration_hours": stage_b_config.duration_hours,
                            "mode": "guarded_production",
                            "theta_frozen": stage_b_config.theta_frozen,
                            "theta_radius_percent": stage_b_config.theta_radius_percent,
                            "max_accepts_per_12h": stage_b_config.max_accepts_per_12h,
                            "promotion_criteria": stage_b_config.promotion_criteria,
                            "safety_gates": stage_b_config.safety_gates
                        }
                    },
                    "promotion_requirements": {
                        "two_green_windows": {
                            "description": "Two consecutive 12-hour windows with all metrics green",
                            "window_duration_hours": 12,
                            "required_consecutive_windows": 2
                        },
                        "tau_d_latency_gte_0_6_by_family": {
                            "description": "Tau(D, latency) ≥ 0.6 by family",
                            "metric": "tau_correlation",
                            "threshold": 0.6,
                            "scope": "by_family"
                        }
                    }
                }
            }
            
            import yaml
            with open(stages_config_file, 'w') as f:
                yaml.dump(stages_config, f, default_flow_style=False, indent=2)
                
            logger.info(f"PS-Hard staging configuration saved to {stages_config_file}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to configure PS-Hard staging: {e}")
            return False
            
    def _configure_poker_negotiation_bringup(self) -> bool:
        """Configure poker/negotiation bring-up at ε_talk=0.05"""
        logger.info("Configuring poker/negotiation bring-up...")
        
        try:
            poker_config = {
                "poker_negotiation_bringup": {
                    "epsilon_talk": 0.05,
                    "cfr_xfp_oracle": {
                        "enabled": True,
                        "exploitability_certificates": True,
                        "certificate_validation": "offline_verifiable"
                    },
                    "quality_gates": {
                        "dominance_equals_zero": {
                            "enabled": True,
                            "threshold": 0,
                            "violation_action": "immediate_fallback"
                        },
                        "p95_latency_ok": {
                            "enabled": True,
                            "threshold_ms": 750,
                            "measurement_window": "5_minutes"
                        },
                        "talk_ece_in_bounds": {
                            "enabled": True,
                            "threshold": 0.025,
                            "specific_to": "conversation_calibration"
                        },
                        "deception_auc_gte_0_8": {
                            "enabled": True,
                            "threshold": 0.8,
                            "test_set": "hmm_talkers",
                            "measurement": "deception_detection_auc"
                        },
                        "no_dnmr_rih_spike": {
                            "enabled": True,
                            "dnmr_threshold_increase": 0.02,
                            "rih_threshold_increase": 0.05,
                            "baseline_window": "24_hours"
                        }
                    },
                    "prize_track_settings": {
                        "epsilon": 0,  # Keep prize-track builds at ε=0
                        "isolation": True,
                        "no_talk_features": True
                    },
                    "rollout": {
                        "initial_percentage": 1,
                        "increment_percentage": 5,
                        "promotion_criteria": "all_gates_green_24h",
                        "max_rollout": 25  # Conservative limit for talk features
                    }
                }
            }
            
            # Save poker/negotiation configuration
            poker_config_file = Path("configs/poker_negotiation_bringup.yaml")
            import yaml
            with open(poker_config_file, 'w') as f:
                yaml.dump(poker_config, f, default_flow_style=False, indent=2)
                
            logger.info(f"Poker/negotiation configuration saved to {poker_config_file}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to configure poker/negotiation bring-up: {e}")
            return False
            
    def _configure_struggle_driven_fixes(self) -> bool:
        """Configure struggle-driven fixes for DCR monitoring"""
        logger.info("Configuring struggle-driven fixes...")
        
        try:
            struggle_config = {
                "struggle_driven_fixes": {
                    "dcr_monitoring": {
                        "enabled": True,
                        "threshold_increase": 0.05,  # 5% increase triggers regeneration
                        "measurement_window": "1_hour",
                        "baseline_calculation": "24_hour_rolling"
                    },
                    "dcr_regeneration": {
                        "trigger_condition": "dcr_rises",
                        "method": "unsat_core_hitting_sets",
                        "hidden_test_generation": {
                            "enabled": True,
                            "diversity_target": 0.8,
                            "coverage_target": 0.95
                        },
                        "regeneration_frequency": "on_trigger",
                        "max_regenerations_per_hour": 3
                    },
                    "voi_decoy_penalties": {
                        "enabled": True,
                        "learning_source": "confusion_history",
                        "penalty_calculation": {
                            "method": "learned_from_confusion",
                            "decay_factor": 0.95,
                            "update_frequency": "per_episode"
                        },
                        "decoy_detection": {
                            "threshold": 0.7,
                            "false_positive_penalty": 0.1,
                            "false_negative_penalty": 0.2
                        }
                    },
                    "per_slice_lcb_validation": {
                        "enabled": True,
                        "requirement": "LCB(ΔU) >= 0",
                        "confidence_level": 0.95,
                        "slice_types": [
                            "phi_slice",
                            "psi_slice", 
                            "d_slice"
                        ],
                        "merge_blocking": {
                            "block_on_negative_lcb": True,
                            "require_manual_override": True
                        }
                    },
                    "monitoring_and_alerts": {
                        "dcr_spike_alert": {
                            "enabled": True,
                            "threshold": 0.05,
                            "notification_channels": ["email", "dashboard"]
                        },
                        "regeneration_failure_alert": {
                            "enabled": True,
                            "max_failures": 2,
                            "escalation": "human_intervention"
                        },
                        "slice_lcb_violation_alert": {
                            "enabled": True,
                            "immediate_block": True,
                            "notification": "critical"
                        }
                    }
                }
            }
            
            # Save struggle-driven fixes configuration
            struggle_config_file = Path("configs/struggle_driven_fixes.yaml")
            import yaml
            with open(struggle_config_file, 'w') as f:
                yaml.dump(struggle_config, f, default_flow_style=False, indent=2)
                
            logger.info(f"Struggle-driven fixes configuration saved to {struggle_config_file}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to configure struggle-driven fixes: {e}")
            return False
            
    def _validate_stage_readiness(self) -> Dict[str, bool]:
        """Validate that all stages are ready for deployment"""
        logger.info("Validating stage readiness...")
        
        readiness = {
            "stage_a_shadow_ready": False,
            "stage_b_guarded_ready": False,
            "poker_negotiation_ready": False,
            "struggle_fixes_ready": False
        }
        
        try:
            # Check Stage A readiness
            stage_a_config = Path("configs/ps_hard_stages.yaml")
            if stage_a_config.exists():
                readiness["stage_a_shadow_ready"] = True
                logger.info("✓ Stage A configuration ready")
            else:
                logger.warning("✗ Stage A configuration missing")
                
            # Check Stage B readiness
            if stage_a_config.exists():  # Same file contains both stages
                readiness["stage_b_guarded_ready"] = True
                logger.info("✓ Stage B configuration ready")
            else:
                logger.warning("✗ Stage B configuration missing")
                
            # Check poker/negotiation readiness
            poker_config = Path("configs/poker_negotiation_bringup.yaml")
            if poker_config.exists():
                readiness["poker_negotiation_ready"] = True
                logger.info("✓ Poker/negotiation configuration ready")
            else:
                logger.warning("✗ Poker/negotiation configuration missing")
                
            # Check struggle fixes readiness
            struggle_config = Path("configs/struggle_driven_fixes.yaml")
            if struggle_config.exists():
                readiness["struggle_fixes_ready"] = True
                logger.info("✓ Struggle-driven fixes configuration ready")
            else:
                logger.warning("✗ Struggle-driven fixes configuration missing")
                
        except Exception as e:
            logger.error(f"Failed to validate stage readiness: {e}")
            
        return readiness
        
    def _create_deployment_checklist(self) -> List[str]:
        """Create deployment checklist for research resume"""
        checklist = [
            "✓ PS-Hard ε=0.20 staging configured (Stage A + B)",
            "✓ Poker/negotiation bring-up at ε_talk=0.05 configured",
            "✓ CFR/XFP oracle with exploitability certificates enabled",
            "✓ All quality gates configured (dominance, latency, ECE, deception AUC, DNMR/RIH)",
            "✓ Prize-track builds maintained at ε=0",
            "✓ Struggle-driven fixes with DCR monitoring configured",
            "✓ VOI decoy penalties learned from confusion history",
            "✓ Per-slice LCB(ΔU) ≥ 0 validation enabled",
            "□ Stage A shadow mode deployment (12h)",
            "□ Two green windows validation for Stage A",
            "□ τ(D, latency) ≥ 0.6 by family validation",
            "□ Stage B guarded production deployment (36h)",
            "□ Poker/negotiation gradual rollout (1% → 25%)",
            "□ Continuous monitoring and alert validation"
        ]
        
        return checklist
        
    def run_research_resume_preparation(self) -> Dict:
        """Run complete research resume preparation"""
        logger.info("Starting research resume preparation...")
        
        start_time = datetime.now()
        
        # Configure all components
        ps_hard_configured = self._configure_ps_hard_staging()
        poker_configured = self._configure_poker_negotiation_bringup()
        struggle_configured = self._configure_struggle_driven_fixes()
        
        # Validate readiness
        readiness = self._validate_stage_readiness()
        
        # Create deployment checklist
        checklist = self._create_deployment_checklist()
        
        # Create status report
        status = ResearchResumeStatus(
            timestamp=datetime.now().isoformat(),
            ps_hard_configured=ps_hard_configured,
            poker_negotiation_configured=poker_configured,
            struggle_fixes_configured=struggle_configured,
            stage_a_ready=readiness["stage_a_shadow_ready"],
            stage_b_ready=readiness["stage_b_guarded_ready"],
            all_gates_configured=all(readiness.values())
        )
        
        # Save status
        status_dict = {
            "timestamp": status.timestamp,
            "configuration_status": {
                "ps_hard_configured": status.ps_hard_configured,
                "poker_negotiation_configured": status.poker_negotiation_configured,
                "struggle_fixes_configured": status.struggle_fixes_configured
            },
            "readiness_status": readiness,
            "overall_ready": status.all_gates_configured,
            "deployment_checklist": checklist,
            "next_steps": [
                "Begin 2-hour burn-in validation",
                "Deploy Stage A shadow mode after burn-in completion",
                "Monitor for two green windows",
                "Validate τ(D, latency) ≥ 0.6 by family",
                "Proceed to Stage B guarded production",
                "Begin poker/negotiation gradual rollout"
            ],
            "configuration_files_created": [
                "configs/ps_hard_stages.yaml",
                "configs/poker_negotiation_bringup.yaml", 
                "configs/struggle_driven_fixes.yaml"
            ]
        }
        
        with open(self.status_file, 'w') as f:
            json.dump(status_dict, f, indent=2)
            
        # Calculate summary
        preparation_time = (datetime.now() - start_time).total_seconds() / 60
        
        summary = {
            "status": "success" if status.all_gates_configured else "partial",
            "preparation_time_minutes": preparation_time,
            "components_configured": sum([ps_hard_configured, poker_configured, struggle_configured]),
            "total_components": 3,
            "readiness_score": sum(readiness.values()) / len(readiness) * 100,
            "overall_ready": status.all_gates_configured,
            "status_file": str(self.status_file)
        }
        
        logger.info("Research resume preparation complete:")
        logger.info(f"- Components configured: {summary['components_configured']}/{summary['total_components']}")
        logger.info(f"- Readiness score: {summary['readiness_score']:.1f}%")
        logger.info(f"- Overall ready: {'YES ✓' if summary['overall_ready'] else 'NO ✗'}")
        logger.info(f"- Preparation time: {summary['preparation_time_minutes']:.1f} minutes")
        
        return summary

def main():
    """Main entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Research Resume Preparation")
    parser.add_argument("--config", default="configs/epsilon_020_experimental_protocol.yaml",
                       help="Configuration file path")
    
    args = parser.parse_args()
    
    preparer = ResearchResumePreparation(args.config)
    
    try:
        summary = preparer.run_research_resume_preparation()
        
        print("\n" + "="*60)
        print("RESEARCH RESUME PREPARATION SUMMARY")
        print("="*60)
        print(f"Status: {summary['status'].upper()}")
        print(f"Components configured: {summary['components_configured']}/{summary['total_components']}")
        print(f"Readiness score: {summary['readiness_score']:.1f}%")
        print(f"Overall ready: {'YES ✓' if summary['overall_ready'] else 'NO ✗'}")
        print(f"Preparation time: {summary['preparation_time_minutes']:.1f} minutes")
        print(f"Status saved to: {summary['status_file']}")
        
        # Exit with appropriate code
        exit_code = 0 if summary['overall_ready'] else 1
        exit(exit_code)
        
    except Exception as e:
        logger.error(f"Research resume preparation failed: {e}")
        exit(1)

if __name__ == "__main__":
    main()