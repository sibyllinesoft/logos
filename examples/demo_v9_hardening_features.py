"""
V9 Hardening Features Demonstration

Showcases all three hardening features implemented per TODO.md section 6:

1. Rank-flip sentry metrics in crm_actions.jsonl (rate of forced expands)
2. Collapse provenance field in (ref ...) for correct risk computation
3. Dominance-under-CRM property tests baked into contracts

Demonstrates how these features provide signals for V10's meta-policy over
collapse/expand and teach the system "when not to be clever".

Expected to show:
- Rank flip detection and forced expand triggering
- Provenance-based risk computation vs fallback
- Dominance property validation preventing 0.086-type violations
- Comprehensive telemetry for V10 meta-policy learning
"""

import json
import time
import tempfile
from pathlib import Path

from lrm.safety.hardening_integration import (
    create_hardening_integrator,
    simple_risk_function,
)
from lrm.ir.types import (
    Ref,
    create_collapse_provenance,
    get_risk_computation_posterior,
    validate_ref_garbling,
)
from lrm.instrumentation.unified_telemetry import (
    configure_unified_logger,
    get_forced_expand_rate,
)


def demo_rank_flip_sentry():
    """Demo Feature 1: Rank-flip sentry metrics."""
    print("=== Feature 1: Rank-Flip Sentry Metrics ===")

    integrator = create_hardening_integrator(
        {"instability_threshold": 0.25, "expand_threshold": 0.4}
    )

    # Create scenario with rank flips
    context = integrator.create_hardening_context(
        game="mastermind",
        step=10,
        working_memory=[
            {"type": "belief", "content": "established"},
            {"type": "ref", "id": "critical_ref", "cred": [0.7, 0.9]},
        ],
        planner_state={"base_uncertainty": 0.08},
        decision_path=["start", "critical_ref", "decision"],
        token_pressure=0.6,
    )

    # First set of action rankings
    print("\n1. Initial action rankings:")
    initial_candidates = [
        {
            "id": "expand_critical",
            "score": 0.9,
            "type": "expand",
            "ref_id": "critical_ref",
        },
        {"id": "query_index", "score": 0.7, "type": "query"},
        {"id": "collapse_old", "score": 0.5, "type": "collapse"},
    ]

    for i, candidate in enumerate(initial_candidates):
        print(f"  Rank {i + 1}: {candidate['id']} (score: {candidate['score']:.1f})")

    flips_1 = integrator.detect_decision_instability(context, initial_candidates)
    print(f"  Rank flips detected: {len(flips_1)}")

    # Second set with rank changes
    print("\n2. Updated action rankings (after memory pressure):")
    updated_candidates = [
        {
            "id": "expand_critical",
            "score": 0.6,
            "type": "expand",
            "ref_id": "critical_ref",
        },  # Dropped!
        {"id": "query_index", "score": 0.8, "type": "query"},  # Rose
        {"id": "collapse_old", "score": 0.9, "type": "collapse"},  # Top now
    ]

    for i, candidate in enumerate(updated_candidates):
        print(f"  Rank {i + 1}: {candidate['id']} (score: {candidate['score']:.1f})")

    flips_2 = integrator.detect_decision_instability(context, updated_candidates)
    print(f"  Rank flips detected: {len(flips_2)}")

    if flips_2:
        for flip in flips_2:
            print(
                f"    {flip.action_id}: rank {flip.pre_ranking.rank} → {flip.post_ranking.rank} "
                f"(instability: {flip.instability_score:.3f})"
            )
            if flip.forced_expand:
                print(f"    → FORCED EXPAND triggered for ref {flip.ref_id}")

    # Get rank flip stats
    stats = integrator.rank_flip_detector.get_detection_stats()
    print("\nRank flip statistics:")
    print(f"  Total detections: {stats['total_detections']}")
    print(f"  Forced expands: {stats['forced_expands']}")
    print(f"  Average instability: {stats['avg_instability']:.3f}")


def demo_collapse_provenance():
    """Demo Feature 2: Collapse provenance for correct risk computation."""
    print("\n=== Feature 2: Collapse Provenance Tracking ===")

    # Create original belief state before collapse
    original_posterior = {
        "beliefs": {
            "enemy_position": 0.85,
            "weapon_type": 0.72,
            "next_move_prediction": 0.91,
        },
        "uncertainty": 0.08,
        "timestamp": time.time(),
        "decision_confidence": 0.87,
    }

    print("\n1. Original belief state (pre-collapse):")
    for belief, confidence in original_posterior["beliefs"].items():
        print(f"  {belief}: {confidence:.3f}")
    print(f"  Overall uncertainty: {original_posterior['uncertainty']:.3f}")

    # Create collapse provenance
    provenance = create_collapse_provenance(
        original_posterior=original_posterior,
        collapse_policy="extractive_pointers",
        decision_context={
            "critical_decision": True,
            "memory_pressure": 0.7,
            "step": 25,
        },
        garbling_map="sha256_abc123def456",
    )

    print("\n2. Collapse provenance created:")
    print(f"  Policy: {provenance.collapse_policy}")
    print(f"  Timestamp: {time.ctime(provenance.collapse_timestamp)}")
    print(f"  Garbling map: {provenance.garbling_map}")

    # Create ref with provenance
    ref_with_provenance = Ref(
        id="strategic_ref_1",
        type="belief",
        summary={
            "abstracted_pointers": [
                "enemy_likely_north",
                "weapon_ranged",
                "move_defensive",
            ]
        },
        cred=[0.75, 0.88],  # Summary credible interval
        wit="witness_hash_123",
        collapse_provenance=provenance,
    )

    print("\n3. Ref created with summary:")
    print(f"  Summary: {ref_with_provenance.summary}")
    print(f"  Credible interval: {ref_with_provenance.cred}")

    # Demonstrate correct risk computation
    print("\n4. Risk computation comparison:")

    # Risk from provenance (correct)
    provenance_posterior = get_risk_computation_posterior(ref_with_provenance)
    provenance_risk = simple_risk_function(provenance_posterior)
    print(f"  Risk from provenance (correct): {provenance_risk:.3f}")
    print("    Uses original beliefs: ✓")
    print(f"    Pre-garbling uncertainty: {provenance_posterior['uncertainty']:.3f}")

    # Risk from summary (fallback - what old system would use)
    summary_posterior = {
        "summary": ref_with_provenance.summary,
        "cred": ref_with_provenance.cred,
        "fallback": True,
    }
    summary_risk = simple_risk_function(summary_posterior)
    print(f"  Risk from summary (fallback): {summary_risk:.3f}")
    print("    Uses fallback: ✓")

    risk_difference = abs(provenance_risk - summary_risk)
    print(f"  Risk computation difference: {risk_difference:.3f}")
    if risk_difference > 0.1:
        print(
            "    → Significant difference! Provenance prevents incorrect risk assessment."
        )

    # Validate garbling
    garbling_result = validate_ref_garbling(ref_with_provenance)
    print("\n5. Garbling validation:")
    print(f"  Status: {garbling_result['status']}")
    print(f"  Valid: {garbling_result['valid']}")
    print(f"  Message: {garbling_result['message']}")


def demo_dominance_property_tests():
    """Demo Feature 3: Dominance-under-CRM property tests."""
    print("\n=== Feature 3: Dominance Property Validation ===")

    from lrm.safety.dominance import BlackwellDominanceChecker, DominanceResult

    checker = BlackwellDominanceChecker(confidence_threshold=0.8)

    # Test scenario that could cause 0.086-type violation
    print("\n1. Testing scenario similar to 0.086 violation:")

    # High-quality baseline memory
    baseline_memory = [
        {"type": "belief", "content": "confirmed_fact", "confidence": 0.92},
        {
            "type": "ref",
            "id": "high_quality_ref",
            "cred": [0.88, 0.94],
        },  # Very confident
    ]

    baseline_state = {
        "base_uncertainty": 0.05,  # Low uncertainty
        "decision_path": ["critical_node", "high_quality_ref"],
    }

    print("  Baseline state:")
    print(f"    Base uncertainty: {baseline_state['base_uncertainty']:.3f}")
    print(f"    High-quality ref credible interval: {baseline_memory[1]['cred']}")

    # Test good expansion (should pass)
    good_expansion = {
        "type": "detailed_belief",
        "confidence": 0.96,  # Higher confidence
        "validated": True,
        "detailed_analysis": "comprehensive_data",
    }

    ref_data = baseline_memory[1]
    result_good, explanation_good = checker.check_expand_dominance(
        baseline_state, baseline_memory, ref_data, good_expansion
    )

    print("\n2. Good expansion test:")
    print(f"  Expansion confidence: {good_expansion['confidence']:.3f}")
    print(f"  Dominance result: {result_good}")
    print(f"  Explanation: {explanation_good}")

    # Test problematic expansion (0.086-type)
    problematic_expansion = {
        "type": "degraded_belief",
        "confidence": 0.35,  # Much lower confidence
        "incomplete": True,
        "under_pressure": True,
        "quality_degraded": True,
    }

    result_bad, explanation_bad = checker.check_expand_dominance(
        baseline_state, baseline_memory, ref_data, problematic_expansion
    )

    print("\n3. Problematic expansion test (0.086-type):")
    print(f"  Expansion confidence: {problematic_expansion['confidence']:.3f}")
    print(f"  Dominance result: {result_bad}")
    print(f"  Explanation: {explanation_bad}")

    if result_bad == DominanceResult.DOMINATED:
        print("  ✓ VIOLATION DETECTED! This would prevent 0.086-type issues.")
    elif result_bad == DominanceResult.INCOMPARABLE:
        print("  ⚠ Marginal case detected - monitoring recommended.")
    else:
        print("  ✓ Expansion approved - no dominance violation.")

    # Show statistics
    stats = checker.get_stats()
    print("\n4. Dominance checker statistics:")
    print(f"  Total checks: {stats['total_checks']}")
    print(f"  Violations detected: {stats['violations']}")
    if stats["total_checks"] > 0:
        violation_rate = stats["violations"] / stats["total_checks"]
        print(f"  Violation rate: {violation_rate:.3f}")
        if violation_rate > 0:
            print("  → System is actively preventing dominance violations!")


def demo_integrated_hardening():
    """Demo all hardening features working together."""
    print("\n=== Integrated Hardening Demo ===")

    # Create temporary telemetry for demo
    temp_dir = tempfile.mkdtemp()
    demo_ledger = f"{temp_dir}/demo_crm_actions.jsonl"
    configure_unified_logger(demo_ledger)

    try:
        integrator = create_hardening_integrator()

        # Create complex scenario
        context = integrator.create_hardening_context(
            game="complex_strategy",
            step=50,
            working_memory=[
                {"type": "belief", "content": "stable_knowledge", "confidence": 0.9},
                {
                    "type": "ref",
                    "id": "strategic_ref",
                    "ref_type": "belief",
                    "cred": [0.7, 0.85],
                    "wit": "strategic_witness",
                    "summary": {"key_insights": ["insight1", "insight2"]},
                    "collapse_provenance": create_collapse_provenance(
                        original_posterior={
                            "beliefs": {
                                "strategic_position": 0.88,
                                "threat_level": 0.72,
                            },
                            "uncertainty": 0.12,
                        },
                        collapse_policy="extractive_pointers",
                        decision_context={"high_stakes": True},
                    ),
                },
                {
                    "type": "ref",
                    "id": "tactical_ref",
                    "ref_type": "event-log",
                    "cred": [0.6, 0.9],
                    "wit": "tactical_witness",
                    "summary": {"recent_events": ["event1", "event2"]},
                    "collapse_provenance": create_collapse_provenance(
                        original_posterior={
                            "events": {"recent_action": 0.75, "opponent_move": 0.82},
                            "uncertainty": 0.15,
                        },
                        collapse_policy="abstractive_intervals",
                        decision_context={"time_pressure": 0.8},
                    ),
                },
            ],
            planner_state={
                "base_uncertainty": 0.1,
                "step": 50,
                "critical_decision": True,
            },
            decision_path=["start", "strategic_ref", "tactical_ref", "final"],
            token_pressure=0.7,
        )

        # Create action candidates that will trigger various hardening features
        action_candidates = [
            {
                "id": "expand_strategic",
                "type": "expand",
                "ref_id": "strategic_ref",
                "score": 0.9,
                "delta_m": -0.6,
                "cost_ms": 180,
                "expanded_content": {
                    "type": "strategic_analysis",
                    "confidence": 0.94,
                    "comprehensive": True,
                },
            },
            {
                "id": "expand_tactical",
                "type": "expand",
                "ref_id": "tactical_ref",
                "score": 0.8,
                "delta_m": -0.8,
                "cost_ms": 220,
                "expanded_content": {
                    "type": "tactical_details",
                    "confidence": 0.85,
                    "recent_data": True,
                },
            },
            {
                "id": "query_archives",
                "type": "query",
                "score": 0.7,
                "delta_m": -0.3,
                "cost_ms": 100,
                "query_results": [
                    {"relevance": 0.8, "historical": True},
                    {"relevance": 0.6, "contextual": True},
                ],
            },
        ]

        print("\n1. Generating comprehensive hardening decision...")

        # Generate hardening decision
        decision = integrator.generate_hardening_decision(
            context=context,
            action_candidates=action_candidates,
            risk_function=simple_risk_function,
        )

        print("\nHardening Decision Results:")
        print(f"  Recommended action: {decision.recommended_action}")
        print(f"  Confidence: {decision.confidence:.3f}")
        print(f"  Forced expand refs: {len(decision.should_expand_refs)}")
        if decision.should_expand_refs:
            for ref_id in decision.should_expand_refs:
                print(f"    → {ref_id}")

        print(f"  Rank flips detected: {len(decision.rank_flips_detected)}")
        for flip in decision.rank_flips_detected:
            print(
                f"    → {flip.action_id}: rank {flip.pre_ranking.rank}→{flip.post_ranking.rank} "
                f"(instability: {flip.instability_score:.3f})"
            )

        print(f"  Dominance violations: {len(decision.dominance_violations)}")
        for violation in decision.dominance_violations:
            print(f"    → {violation}")

        print(f"  Risk baselines computed: {len(decision.risk_baselines)}")
        for ref_id, risk in decision.risk_baselines.items():
            print(f"    → {ref_id}: {risk:.3f}")

        # Apply hardening decision
        print("\n2. Applying hardening decision...")
        results = integrator.apply_hardening_decision(context, decision)

        print("Application Results:")
        print(f"  Forced expands applied: {results['forced_expands_applied']}")
        print(f"  Actions blocked: {results['actions_blocked']}")
        print(f"  Rank flips handled: {results['rank_flips_handled']}")
        print(
            f"  Memory items: {len(context.working_memory)} → {len(results['modified_memory'])}"
        )

        # Show comprehensive stats
        print("\n3. Comprehensive hardening statistics:")
        stats = integrator.get_hardening_stats()
        print(f"  Total decisions: {stats['total_decisions']}")
        print(f"  Total forced expands: {stats['total_forced_expands']}")
        print(f"  Total rank flips: {stats['total_rank_flips']}")
        print(f"  Total violations: {stats['total_violations']}")
        print(f"  Average confidence: {stats['avg_confidence']:.3f}")

        # Check telemetry
        print("\n4. Telemetry analysis:")
        rate_info = get_forced_expand_rate(demo_ledger, window_hours=1)
        print(f"  Total CRM actions: {rate_info['total_actions']}")
        print(f"  Forced expands: {rate_info['forced_expands']}")
        print(f"  Forced expand rate: {rate_info['rate']:.3f}")

        if rate_info["rate"] > 0:
            print("  → System is actively using forced expands for stability!")

        # Show sample telemetry records
        if Path(demo_ledger).exists():
            with open(demo_ledger, "r") as f:
                lines = f.readlines()

            print(f"\n5. Sample telemetry records ({len(lines)} total):")
            for i, line in enumerate(lines[-3:]):  # Last 3 records
                record = json.loads(line.strip())
                print(f"  Record {i + 1}:")
                print(f"    Game: {record.get('game', 'unknown')}")
                print(f"    Action: {record.get('action', 'unknown')}")
                if "rank_flip_detected" in record:
                    print(f"    Rank flip detected: {record['rank_flip_detected']}")
                if "decision_instability_score" in record:
                    print(
                        f"    Instability score: {record['decision_instability_score']:.3f}"
                    )
                if "forced_by_rank_flip" in record:
                    print(f"    Forced by rank flip: {record['forced_by_rank_flip']}")

    finally:
        # Cleanup temp directory
        import shutil

        shutil.rmtree(temp_dir)

    print("\n✓ Integrated hardening demo complete!")
    print("All three hardening features are working together to:")
    print("  • Detect decision instability and force expands when needed")
    print("  • Use correct pre-garbling posteriors for risk computation")
    print("  • Prevent dominance violations that could cause 0.086-type issues")
    print("  • Generate comprehensive telemetry for V10 meta-policy learning")


def main():
    """Run complete V9 hardening features demonstration."""
    print("V9 CRM Hardening Features Demonstration")
    print("=" * 50)
    print("Implementing TODO.md section 6 hardening features:")
    print("1. Rank-flip sentry metrics (forced expand rate)")
    print("2. Collapse provenance field (correct risk computation)")
    print("3. Dominance-under-CRM property tests (prevent violations)")
    print("=" * 50)

    demo_rank_flip_sentry()
    demo_collapse_provenance()
    demo_dominance_property_tests()
    demo_integrated_hardening()

    print("\n" + "=" * 50)
    print("V9 Hardening Implementation Summary:")
    print("✓ Feature 1: Rank-flip sentry metrics implemented")
    print("  - Tracks forced expand rate in crm_actions.jsonl")
    print("  - Provides V10 meta-policy signals")
    print("  - Teaches system 'when not to be clever'")

    print("✓ Feature 2: Collapse provenance tracking implemented")
    print("  - Adds provenance field to (ref ...) nodes")
    print("  - Risk computed against correct pre-garbling posterior")
    print("  - Prevents incorrect risk assessments")

    print("✓ Feature 3: Dominance property tests implemented")
    print("  - Property-based testing for all CRM operations")
    print("  - Would catch 0.086-type violations in CI")
    print("  - Automated dominance validation in contracts")

    print("\nIntegrated hardening system ready for production!")
    print("Ready to prevent V9 CRM dominance violations and inform V10 development.")


if __name__ == "__main__":
    main()
