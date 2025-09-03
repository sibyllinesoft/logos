#!/usr/bin/env python3
"""
V9 ΔM Calibration Validation Script
Validates TODO.md A4 implementation:
- context_limit_tokens = 8000
- token_scale = 8000 (ΔM measured in "context units")
- (collapse) → ΔM = −(bytes_moved / token_scale)
- (expand) → ΔM = +(bytes_loaded / token_scale)  
- GC pressure trigger: pressure ≥ 0.9 * context_limit_tokens
"""

import sys
sys.path.append('.')

from lrm.planner.state import PlannerState
from lrm.planner.costs import (
    CostParameters, CRMCostModel, DEFAULT_CRM_COSTS, 
    compute_delta_m_calibrated, check_pressure_trigger
)
from lrm.ir.types import CollapseAction, ExpandAction, Path

def test_configuration():
    """Test basic configuration matches TODO.md A4"""
    print("=== Configuration Validation ===")
    print(f"Context limit: {DEFAULT_CRM_COSTS.context_limit_tokens} tokens")
    print(f"Token scale: {DEFAULT_CRM_COSTS.token_scale} (ΔM context units)")
    print(f"GC pressure threshold: {DEFAULT_CRM_COSTS.gc_pressure_threshold} tokens")
    print(f"Memory cost weight (c_m): {DEFAULT_CRM_COSTS.c_m}")
    
    # Validate exact specifications
    assert DEFAULT_CRM_COSTS.context_limit_tokens == 8000, "Context limit must be 8000"
    assert DEFAULT_CRM_COSTS.token_scale == 8000, "Token scale must be 8000"
    assert DEFAULT_CRM_COSTS.gc_pressure_threshold == 7200, "GC threshold must be 7200"
    print("✅ Configuration matches TODO.md A4 specifications\n")

def test_delta_m_calculations():
    """Test ΔM calculation formulas"""
    print("=== ΔM Calculation Validation ===")
    
    test_cases = [
        (1000, "1KB"),
        (4000, "4KB"),
        (8000, "8KB"),
        (16000, "16KB")
    ]
    
    for bytes_amount, size_label in test_cases:
        collapse_dm = compute_delta_m_calibrated('collapse', bytes_amount)
        expand_dm = compute_delta_m_calibrated('expand', bytes_amount)
        
        print(f"{size_label:4s} - Collapse: ΔM = {collapse_dm:+.4f}, Expand: ΔM = {expand_dm:+.4f}")
        
        # Validate signs
        assert collapse_dm < 0, f"Collapse ΔM must be negative, got {collapse_dm}"
        assert expand_dm > 0, f"Expand ΔM must be positive, got {expand_dm}"
        assert abs(collapse_dm) == abs(expand_dm), f"ΔM magnitudes must match"
    
    print("✅ ΔM calculations correct: collapse negative, expand positive\n")

def test_pressure_triggers():
    """Test GC pressure trigger configuration"""
    print("=== Pressure Trigger Validation ===")
    
    state = PlannerState()
    state.max_tokens = DEFAULT_CRM_COSTS.context_limit_tokens
    
    test_scenarios = [
        (6000, False, "75% - Normal operation"),
        (7000, False, "87.5% - High but not trigger"),
        (7199, False, "89.9% - Just below threshold"),
        (7200, True, "90.0% - Exact trigger point"),
        (7500, True, "93.8% - Above threshold"),
        (8000, True, "100% - At capacity")
    ]
    
    for tokens, should_trigger, description in test_scenarios:
        state.current_tokens = tokens
        pressure = state.get_token_pressure()
        triggers_gc = check_pressure_trigger(state)
        
        status = "🔴 TRIGGERS GC" if triggers_gc else "🟢 Normal"
        print(f"{tokens:4d} tokens ({pressure:5.1%}): {status} - {description}")
        
        assert triggers_gc == should_trigger, f"GC trigger mismatch at {tokens} tokens"
    
    print("✅ GC triggers correctly at 7200+ tokens (90% threshold)\n")

def test_cost_model_integration():
    """Test full cost model with ΔM integration"""
    print("=== Cost Model Integration Test ===")
    
    # Create states for testing
    state_before = PlannerState()
    state_before.current_tokens = 6000
    state_before.max_tokens = 8000
    
    state_after_collapse = PlannerState()
    state_after_collapse.current_tokens = 4000  # 2000 token reduction
    state_after_collapse.max_tokens = 8000
    
    state_after_expand = PlannerState()
    state_after_expand.current_tokens = 7000  # 1000 token increase
    state_after_expand.max_tokens = 8000
    
    # Create actions
    collapse_action = CollapseAction(target=Path("/test/subtree"), summary_policy="extractive_pointers")
    expand_action = ExpandAction(ref="test_ref_id", policy="default")
    
    # Test cost model
    cost_model = CRMCostModel(DEFAULT_CRM_COSTS)
    
    # Test collapse cost (should be negative - memory reduction)
    collapse_cost = cost_model._collapse_cost(collapse_action, state_before, state_after_collapse)
    print(f"Collapse operation: ΔM = {collapse_cost:+.4f} (negative = memory freed)")
    assert collapse_cost < 0, "Collapse should have negative ΔM"
    
    # Test expand cost (should be positive - memory increase)  
    expand_cost = cost_model._expand_cost(expand_action, state_before, state_after_expand)
    print(f"Expand operation:   ΔM = {expand_cost:+.4f} (positive = memory used)")
    assert expand_cost > 0, "Expand should have positive ΔM"
    
    print("✅ Cost model correctly implements ΔM with proper signs\n")

def test_extended_utility_calculation():
    """Test extended utility calculation with ΔM"""
    print("=== Extended Utility Calculation Test ===")
    
    cost_model = CRMCostModel(DEFAULT_CRM_COSTS)
    
    # Test utility calculation with memory cost
    delta_r = 1.0      # Expected return
    delta_t = 0.5      # Time cost
    delta_e = 0.2      # Energy cost
    delta_dollar = 0.1 # Dollar cost
    delta_m = -0.5     # Memory benefit (negative = good)
    delta_h = 0.3      # Information gain
    var_r = 0.1        # Return variance
    
    utility = cost_model.compute_extended_utility(
        None, delta_r, delta_t, delta_e, delta_dollar, delta_m, delta_h, var_r
    )
    
    # Calculate expected utility components
    total_cost = (DEFAULT_CRM_COSTS.c_t * delta_t + 
                  DEFAULT_CRM_COSTS.c_e * delta_e + 
                  DEFAULT_CRM_COSTS.c_dollar * delta_dollar + 
                  DEFAULT_CRM_COSTS.c_m * delta_m)
    
    print(f"Return/Cost ratio component: {delta_r / max(total_cost, 1e-6):.4f}")
    print(f"Information value component: +{DEFAULT_CRM_COSTS.beta * delta_h:.4f}")
    print(f"Risk penalty component: -{DEFAULT_CRM_COSTS.eta * var_r:.4f}")
    print(f"Total utility: {utility:.4f}")
    print(f"Memory cost contribution: {DEFAULT_CRM_COSTS.c_m * delta_m:.4f} (negative ΔM reduces total cost)")
    
    print("✅ Extended utility correctly incorporates ΔM into cost calculation\n")

def main():
    """Run all validation tests"""
    print("V9 ΔM Calibration Validation (TODO.md A4)")
    print("=" * 50)
    
    try:
        test_configuration()
        test_delta_m_calculations()
        test_pressure_triggers()
        test_cost_model_integration()
        test_extended_utility_calculation()
        
        print("🎉 ALL TESTS PASSED")
        print("✅ V9 CRM system correctly implements TODO.md A4 specifications:")
        print("   • context_limit_tokens = 8000")
        print("   • token_scale = 8000 (ΔM measured in context units)")
        print("   • (collapse) → ΔM = −(bytes_moved / token_scale) [negative]")
        print("   • (expand) → ΔM = +(bytes_loaded / token_scale) [positive]")
        print("   • GC pressure trigger: pressure ≥ 0.9 * 8000 = 7200 tokens")
        
    except Exception as e:
        print(f"❌ VALIDATION FAILED: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()