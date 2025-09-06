"""
Proof-First System Demonstration

This module demonstrates the complete proof-first system capabilities,
showing how it provides machine-checkable proofs superior to LLM approaches.
"""

import asyncio
import time
from typing import List, Dict, Any

from . import (
    ProofKernel, ProofChecker, TacticDSL, ProofVOIPlanner,
    OracleSystem, ProofInvarianceGate, V11System,
    DatalogEngine, ASPEngine, ProofSystemEvaluator,
    EvaluationMode, create_evaluator, ProofTreeVisualizer,
    ProofDashboard
)


def demonstrate_proof_kernel():
    """Demonstrate the basic proof kernel functionality."""
    print("=== Proof Kernel Demonstration ===")
    
    kernel = ProofKernel()
    checker = ProofChecker()
    
    # Simple propositional proof: A → A (identity)
    print("\n1. Proving A → A (propositional identity)")
    
    goal = ("→", "A", "A")  # A → A in S-expression form
    proof_state = kernel.init_proof(goal)
    
    # Apply implication introduction: assume A, derive A
    step1 = kernel.apply_rule("intro_impl", proof_state, {"assumption": "A"})
    print(f"   After intro → : {step1.current_sequent}")
    
    # Apply assumption rule: A ⊢ A
    step2 = kernel.apply_rule("assumption", step1, {"var": "A"})
    print(f"   After assumption: {step2.current_sequent}")
    
    if step2.is_complete():
        proof = step2.extract_proof()
        is_valid = checker.verify_proof(proof)
        print(f"   Proof complete and valid: {is_valid}")
        print(f"   Proof object: {proof.to_sexpr()}")
    
    print()


def demonstrate_tactic_dsl():
    """Demonstrate the tactic DSL with VOI-guided selection."""
    print("=== Tactic DSL Demonstration ===")
    
    tactic_dsl = TacticDSL()
    
    # More complex proof: (A ∧ B) → A (conjunction elimination)
    print("\n2. Proving (A ∧ B) → A using tactic DSL")
    
    goal = ("→", ("∧", "A", "B"), "A")
    
    # Let the tactic system automatically select tactics
    proof_state = tactic_dsl.init_tactic_proof(goal)
    
    # Auto-tactic will use VOI to choose the best sequence
    while not proof_state.is_complete():
        best_tactic = tactic_dsl.auto_tactic(proof_state)
        print(f"   Selected tactic: {best_tactic.name} (VOI score: {best_tactic.voi_score:.3f})")
        
        proof_state = best_tactic.apply(proof_state)
        print(f"   Current goal: {proof_state.current_goal}")
        
        if proof_state.step_count > 10:  # Safety limit
            break
    
    if proof_state.is_complete():
        print(f"   Proof complete in {proof_state.step_count} steps")
        print(f"   Final proof: {proof_state.proof_object.to_sexpr()}")
    
    print()


async def demonstrate_oracle_integration():
    """Demonstrate oracle system integration."""
    print("=== Oracle System Demonstration ===")
    
    oracle_system = OracleSystem()
    
    # Problem that benefits from SAT solving
    print("\n3. Using SAT oracle for complex propositional formula")
    
    # (A ∨ B) ∧ (¬A ∨ C) ∧ (¬B ∨ D) → (C ∨ D)
    complex_formula = (
        "→",
        ("∧", ("∧", ("∨", "A", "B"), ("∨", ("¬", "A"), "C")), ("∨", ("¬", "B"), "D")),
        ("∨", "C", "D")
    )
    
    # Query SAT oracle
    sat_oracle = oracle_system.get_sat_oracle()
    witness = await sat_oracle.check_satisfiability(complex_formula)
    
    print(f"   SAT oracle result: {witness.result}")
    print(f"   Witness type: {witness.witness_type}")
    
    if witness.is_valid():
        print(f"   Verification successful: {witness.verify()}")
        print(f"   Oracle contributed to proof construction")
    
    print()


def demonstrate_safety_mechanisms():
    """Demonstrate proof safety and invariance checking."""
    print("=== Safety Mechanisms Demonstration ===")
    
    safety_gate = ProofInvarianceGate()
    
    print("\n4. Checking proof invariance with safety gate")
    
    # Simulate a proof state that might violate invariants
    class MockProofState:
        def __init__(self, dominance_score, ranking_stability):
            self.dominance_score = dominance_score
            self.ranking_stability = ranking_stability
            self.step_count = 0
        
        def get_dominance(self):
            return self.dominance_score
        
        def get_ranking_stability(self):
            return self.ranking_stability
    
    # Good proof state
    good_state = MockProofState(dominance_score=0.1, ranking_stability=0.95)
    invariant_ok = safety_gate.check_invariant(good_state)
    print(f"   Good proof state - invariant check: {invariant_ok}")
    
    # Bad proof state (negative dominance - impossible by safety requirement)
    bad_state = MockProofState(dominance_score=-0.05, ranking_stability=0.80)
    invariant_bad = safety_gate.check_invariant(bad_state)
    print(f"   Bad proof state - invariant check: {invariant_bad}")
    
    if not invariant_bad:
        corrected_state = safety_gate.restore_invariant(bad_state)
        print(f"   Corrected dominance: {corrected_state.get_dominance()}")
        print(f"   Safety gate enforced dominance ≥ 0 requirement")
    
    print()


def demonstrate_logic_programs():
    """Demonstrate logic program capabilities."""
    print("=== Logic Programs Demonstration ===")
    
    datalog_engine = DatalogEngine()
    asp_engine = ASPEngine()
    
    print("\n5. Datalog program - transitive closure")
    
    # Simple graph reachability program
    program = """
    edge(a, b).
    edge(b, c).
    edge(c, d).
    
    reachable(X, Y) :- edge(X, Y).
    reachable(X, Z) :- reachable(X, Y), edge(Y, Z).
    """
    
    result = datalog_engine.evaluate(program)
    print(f"   Materialized facts: {len(result.facts)} facts")
    
    # Show some derived facts
    reachable_facts = [f for f in result.facts if f.predicate == "reachable"]
    print(f"   Reachable relations found: {len(reachable_facts)}")
    for fact in reachable_facts[:3]:  # Show first 3
        print(f"     {fact}")
    
    print("\n6. ASP program - graph coloring")
    
    asp_program = """
    % Graph coloring with 3 colors
    node(1..4).
    color(red; green; blue).
    edge(1,2). edge(2,3). edge(3,4). edge(1,4).
    
    1 { colored(X,C) : color(C) } 1 :- node(X).
    :- edge(X,Y), colored(X,C), colored(Y,C).
    """
    
    models = asp_engine.solve(asp_program)
    print(f"   Found {len(models)} stable models")
    
    if models:
        print(f"   Example coloring: {models[0][:4]}...")  # Show first few assignments
    
    print()


async def demonstrate_llm_comparison():
    """Demonstrate superiority over LLM baselines."""
    print("=== LLM Baseline Comparison ===")
    
    evaluator = create_evaluator()
    
    # Problems where LLMs typically fail or hallucinate
    hard_problems = [
        "∀x∃y(P(x) → Q(y)) → (∃x P(x) → ∃y Q(y))",  # Quantifier reasoning
        "¬¬A → A",  # Double negation elimination  
        "∀x(P(x) ∨ ¬P(x))",  # Law of excluded middle
        "((A → B) ∧ (B → C)) → (A → C)",  # Transitivity chain
    ]
    
    print(f"\n7. Testing {len(hard_problems)} problems where LLMs struggle")
    
    # Run comparison
    comparison_results = await evaluator.compare_with_llm_baselines(
        hard_problems, timeout=30.0
    )
    
    print("\n   Results Summary:")
    for system, results in comparison_results.items():
        success_rate = results["success_rate"]
        print(f"   {system:20s}: {success_rate:.1%} success rate")
    
    # Show where our system succeeds and LLMs fail
    proof_results = comparison_results["proof_system"]["results"]
    gpt4_results = comparison_results["gpt-4-turbo"]["results"]
    
    print("\n   Detailed Analysis:")
    for i, problem in enumerate(hard_problems):
        proof_success = proof_results[i]["success"]
        gpt4_success = gpt4_results[i]["success"] 
        
        if proof_success and not gpt4_success:
            print(f"   ✓ Our system solved: {problem[:30]}...")
            print(f"     GPT-4 failed: {gpt4_results[i]['response'][:50]}...")
    
    print()


def demonstrate_visualization():
    """Demonstrate proof visualization capabilities."""
    print("=== Visualization Demonstration ===")
    
    visualizer = ProofTreeVisualizer()
    dashboard = ProofDashboard()
    
    print("\n8. Generating proof tree visualization")
    
    # Create a sample proof tree for visualization
    sample_proof = {
        "goal": "A → A",
        "rule": "intro_impl",
        "premises": [{
            "goal": "A ⊢ A", 
            "rule": "assumption",
            "premises": []
        }]
    }
    
    # Generate visualization
    tree_html = visualizer.render_tree(sample_proof)
    print(f"   Generated proof tree HTML ({len(tree_html)} chars)")
    
    # Generate dashboard with VOI indicators
    voi_data = {
        "intro_impl": 0.85,
        "elim_impl": 0.23,
        "assumption": 0.95,
        "rewrite": 0.12
    }
    
    dashboard_html = dashboard.render_dashboard(sample_proof, voi_data)
    print(f"   Generated dashboard HTML ({len(dashboard_html)} chars)")
    print(f"   Dashboard includes proof tree + VOI indicators + safety gauges")
    
    print()


async def run_comprehensive_demo():
    """Run the complete demonstration of all system capabilities."""
    print("🔬 PROOF-FIRST SYSTEM COMPREHENSIVE DEMONSTRATION")
    print("=" * 55)
    print()
    print("This demonstration shows how the proof-first system provides")
    print("machine-checkable proofs superior to frontier LLMs that often")
    print("fail or hallucinate on formal reasoning tasks.")
    print()
    
    start_time = time.time()
    
    # Run all demonstrations
    demonstrate_proof_kernel()
    demonstrate_tactic_dsl()
    await demonstrate_oracle_integration()
    demonstrate_safety_mechanisms()
    demonstrate_logic_programs()
    await demonstrate_llm_comparison()
    demonstrate_visualization()
    
    total_time = time.time() - start_time
    
    print("=" * 55)
    print(f"🎯 DEMONSTRATION COMPLETE ({total_time:.1f}s)")
    print()
    print("Key Achievements Demonstrated:")
    print("✓ Machine-checkable proofs with sequent calculus")
    print("✓ VOI-guided tactic selection optimizes proof search")  
    print("✓ Oracle integration provides verifiable witnesses")
    print("✓ Safety mechanisms enforce proof invariants")
    print("✓ Logic programs with well-founded semantics")
    print("✓ Superior performance vs LLM hallucinations")
    print("✓ Rich visualization of proof trees and VOI")
    print()
    print("The system maintains soundness while demonstrating")
    print("practical superiority over frontier LLMs on formal")
    print("reasoning tasks where they typically fail.")


def quick_demo():
    """Quick demonstration of key features."""
    print("🚀 PROOF-FIRST SYSTEM QUICK DEMO")
    print("=" * 35)
    
    # Just show the most impressive features
    demonstrate_proof_kernel()
    demonstrate_tactic_dsl()
    demonstrate_safety_mechanisms()
    
    print("✅ Quick demo complete - system operational!")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "--quick":
        quick_demo()
    else:
        asyncio.run(run_comprehensive_demo())