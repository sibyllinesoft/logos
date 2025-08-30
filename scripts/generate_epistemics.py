#!/usr/bin/env python3
"""
Epistemic Trace Generation Script

Generates epistemic counterfactual traces with ground-truth VOI for LRM V3 training.
"""

import json
import yaml
import argparse
import sys
import random
import uuid
from pathlib import Path
import logging
import math
from typing import Dict, Any, List, Tuple, Optional
from dataclasses import dataclass
import hashlib


@dataclass
class Budget:
    dt_ms: float
    dollars: float


@dataclass
class PosteriorSummary:
    type: str  # "real", "categorical", "iso"
    summary: Dict[str, float]
    entropy: float


@dataclass
class EpistemicProposal:
    action: str
    cost: Budget
    reason: str


def setup_logging(log_file: str) -> logging.Logger:
    """Setup logging to file and console."""
    Path(log_file).parent.mkdir(parents=True, exist_ok=True)
    
    logger = logging.getLogger("epistemic_generator")
    logger.setLevel(logging.INFO)
    
    # Clear any existing handlers
    logger.handlers.clear()
    
    # File handler
    file_handler = logging.FileHandler(log_file, mode='w')
    file_handler.setLevel(logging.INFO)
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    
    # Formatter
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger


class MockSimulator:
    """Mock simulator for generating epistemic traces."""
    
    def __init__(self, seed: int = 2025):
        self.rng = random.Random(seed)
        self.domains = ["arith", "hanoi", "blocks"]
        
    def generate_state_ir(self, domain: str, complexity: int = 1) -> str:
        """Generate a mock state IR for the given domain."""
        if domain == "arith":
            # Arithmetic state with variables
            vars = ["x", "y", "z"][:complexity + 1]
            constraints = []
            for var in vars:
                val = self.rng.randint(1, 10)
                constraints.append(f"(= {var} {val})")
            return f"(state (vars {' '.join(vars)}) (constraints {' '.join(constraints)}))"
            
        elif domain == "hanoi":
            # Tower of Hanoi state
            n_disks = min(complexity + 2, 5)
            # Mock configuration
            return f"(state (towers ((A 1 2) (B) (C 3))) (disks {n_disks}))"
            
        elif domain == "blocks":
            # Blocks world state
            n_blocks = min(complexity + 2, 6)
            blocks = [f"block{i}" for i in range(n_blocks)]
            return f"(state (blocks {' '.join(blocks)}) (on-table {blocks[0]}) (clear {blocks[-1]}))"
            
        else:
            return f"(state (domain {domain}) (complexity {complexity}))"
    
    def generate_goal_ir(self, domain: str, state_ir: str) -> str:
        """Generate a mock goal IR for the given domain."""
        if domain == "arith":
            return "(goal (solve-for x))"
        elif domain == "hanoi":
            return "(goal (all-disks-on C))"
        elif domain == "blocks":
            return "(goal (on block1 block2))"
        else:
            return f"(goal (achieve {domain}-objective))"
    
    def create_mock_belief(self, domain: str, state_ir: str) -> PosteriorSummary:
        """Create a mock belief state with uncertainty."""
        if domain == "arith":
            # Real-valued belief with uncertainty
            mu = self.rng.uniform(-2.0, 2.0)
            sigma2 = self.rng.uniform(0.5, 2.0)
            entropy = 0.5 * math.log(2 * math.pi * math.e * sigma2)
            cred_width = 2 * 1.96 * math.sqrt(sigma2)  # 95% credible interval width
            
            return PosteriorSummary(
                type="real",
                summary={
                    "mu": mu,
                    "sigma2": sigma2,
                    "cred": [mu - 1.96 * math.sqrt(sigma2), mu + 1.96 * math.sqrt(sigma2)]
                },
                entropy=entropy
            )
        else:
            # Categorical belief
            n_states = self.rng.randint(3, 8)
            # Generate random probabilities that sum to 1
            raw_probs = [self.rng.random() for _ in range(n_states)]
            total = sum(raw_probs)
            probs = [p / total for p in raw_probs]
            
            # Compute entropy
            entropy = -sum(p * math.log(p + 1e-12) for p in probs if p > 1e-12)
            
            return PosteriorSummary(
                type="categorical",
                summary={
                    "probs": probs,
                    "n_states": n_states
                },
                entropy=entropy
            )
    
    def propose_epistemics(self, domain: str, state_ir: str, belief: PosteriorSummary, k: int) -> List[EpistemicProposal]:
        """Propose epistemic actions for the given state and belief."""
        proposals = []
        
        # Generate different types of epistemic actions
        action_types = ["clarify", "repair", "ask-oracle"]
        reasons = ["topk_uncertainty", "goal_sensitivity", "constraint_violation"]
        
        for i in range(min(k, len(action_types))):
            action_type = action_types[i % len(action_types)]
            reason = reasons[i % len(reasons)]
            
            if action_type == "clarify":
                if domain == "arith":
                    action = "(clarify (variable x) (precision 0.1))"
                else:
                    action = f"(clarify (state-component {domain}-var-{i}))"
                base_cost = 1.0
                
            elif action_type == "repair":
                action = f"(repair (constraint {i}) (method symbolic-search))"
                base_cost = 4.0
                
            else:  # ask-oracle
                action = f"(ask-oracle (query {domain}-uncertainty-{i}))"
                base_cost = 2.0
            
            # Add some noise to cost
            dt_ms = base_cost + self.rng.uniform(0, 2)
            dollars = dt_ms * 0.0005  # rough cost model
            
            proposals.append(EpistemicProposal(
                action=action,
                cost=Budget(dt_ms=dt_ms, dollars=dollars),
                reason=reason
            ))
        
        return proposals
    
    def simulate_observation(self, action: str, belief: PosteriorSummary, time_cap_ms: float) -> Tuple[Any, PosteriorSummary, float]:
        """
        Simulate an observation from an epistemic action.
        Returns (observation, updated_belief, actual_dt_ms)
        """
        # Simulate some processing time (bounded by time_cap)
        actual_dt_ms = min(self.rng.uniform(0.5, 3.0), time_cap_ms)
        
        # Create updated belief with reduced entropy (Blackwell dominance)
        if belief.type == "real":
            # Reduce variance (information gain) - more aggressive reduction for higher VOI
            old_sigma2 = belief.summary["sigma2"]
            new_sigma2 = old_sigma2 * self.rng.uniform(0.1, 0.6)  # More aggressive uncertainty reduction
            new_mu = belief.summary["mu"] + self.rng.uniform(-0.2, 0.2)  # Slight shift
            
            new_entropy = 0.5 * math.log(2 * math.pi * math.e * new_sigma2)
            
            updated_belief = PosteriorSummary(
                type="real",
                summary={
                    "mu": new_mu,
                    "sigma2": new_sigma2,
                    "cred": [new_mu - 1.96 * math.sqrt(new_sigma2), new_mu + 1.96 * math.sqrt(new_sigma2)]
                },
                entropy=new_entropy
            )
            
            observation = {"type": "measurement", "value": new_mu, "precision": math.sqrt(new_sigma2)}
            
        else:  # categorical
            # Reduce entropy by concentrating probability mass
            old_probs = belief.summary["probs"].copy()
            n_states = len(old_probs)
            
            # Pick a state to boost probability for - more aggressive for higher VOI
            boost_idx = self.rng.randint(0, n_states - 1)
            boost_factor = self.rng.uniform(1.5, 3.0)  # More aggressive probability concentration
            
            new_probs = old_probs.copy()
            new_probs[boost_idx] *= boost_factor
            
            # Renormalize
            total = sum(new_probs)
            new_probs = [p / total for p in new_probs]
            
            # Compute new entropy
            new_entropy = -sum(p * math.log(p + 1e-12) for p in new_probs if p > 1e-12)
            
            updated_belief = PosteriorSummary(
                type="categorical",
                summary={
                    "probs": new_probs,
                    "n_states": n_states
                },
                entropy=new_entropy
            )
            
            observation = {"type": "state_evidence", "favors_state": boost_idx, "strength": boost_factor}
        
        return observation, updated_belief, actual_dt_ms
    
    def compute_risk(self, domain: str, state_ir: str, belief: PosteriorSummary) -> float:
        """Compute risk for the current state and belief."""
        if belief.type == "real":
            # Risk increases with uncertainty (variance) - more sensitivity for higher VOI
            base_risk = 0.4
            uncertainty_penalty = belief.summary["sigma2"] * 0.4  # Double sensitivity
            return base_risk + uncertainty_penalty
        else:
            # Risk increases with entropy for categorical - more sensitivity
            base_risk = 0.35
            entropy_penalty = belief.entropy * 0.3  # Double sensitivity
            return base_risk + entropy_penalty


def generate_epistemic_record(
    domain: str,
    complexity: int,
    budget: Budget,
    config: Dict[str, Any],
    simulator: MockSimulator,
    logger: logging.Logger
) -> Optional[Dict[str, Any]]:
    """Generate a single epistemic record."""
    
    # Generate state and goal
    state_ir = simulator.generate_state_ir(domain, complexity)
    goal_ir = simulator.generate_goal_ir(domain, state_ir)
    
    # Create initial belief
    belief = simulator.create_mock_belief(domain, state_ir)
    
    # Compute baseline risk
    risk_baseline = simulator.compute_risk(domain, state_ir, belief)
    
    # Propose epistemic actions
    k_per_state = config["proposal"]["k_per_state"]
    proposals = simulator.propose_epistemics(domain, state_ir, belief, k_per_state)
    
    # Evaluate the first proposal (for simplicity)
    if not proposals:
        logger.warning(f"No epistemic proposals generated for {domain}")
        return None
    
    proposal = proposals[0]  # Take the first one
    
    # Simulate observation
    time_cap_ms = config["oracle"]["time_cap_ms"]
    observation, updated_belief, actual_dt_ms = simulator.simulate_observation(
        proposal.action, belief, time_cap_ms
    )
    
    # Check dominance (entropy must decrease)
    dominance_pass = updated_belief.entropy <= belief.entropy
    if not dominance_pass:
        logger.debug(f"Dominance check failed: {updated_belief.entropy} > {belief.entropy}")
        return None
    
    # Compute risk after observation
    risk_after_observe = simulator.compute_risk(domain, state_ir, updated_belief)
    
    # Compute VOI (normalized by time cost)
    risk_reduction = max(0, risk_baseline - risk_after_observe)
    total_dt_ms = actual_dt_ms + proposal.cost.dt_ms
    voi_true = risk_reduction / max(total_dt_ms, 1e-6) if total_dt_ms > 0 else 0.0
    
    # Create witness hash
    witness_data = f"{state_ir}{proposal.action}{observation}".encode()
    wit = hashlib.sha256(witness_data).hexdigest()
    
    # Build the record
    record = {
        "episode_id": str(uuid.uuid4()),
        "domain": domain,
        "complexity": complexity,
        "seed": config["seed"],
        "state_ir": state_ir,
        "goal_ir": goal_ir,
        "budget": {"dt_ms": budget.dt_ms, "dollars": budget.dollars},
        "epistemic_action": proposal.action,
        "posterior_before": {
            "type": belief.type,
            "summary": belief.summary,
            "entropy": belief.entropy
        },
        "posterior_after": {
            "type": updated_belief.type,
            "summary": updated_belief.summary,
            "entropy": updated_belief.entropy
        },
        "risk_baseline": risk_baseline,
        "risk_after_observe": risk_after_observe,
        "cost": {"dt_ms": total_dt_ms, "dollars": proposal.cost.dollars},
        "voi_true": voi_true,
        "dominance_pass": dominance_pass,
        "metadata": {
            "generator": "voi_oracle_v1",
            "wit": wit,
            "proposal_reason": proposal.reason,
            "sim_sha": "mock_simulator_v1",
            "ir_version": "v1.0",
            "time_cap_ms": time_cap_ms
        }
    }
    
    return record


def generate_traces_for_domain(
    domain: str,
    target_episodes: int,
    config: Dict[str, Any],
    output_file: str,
    logger: logging.Logger
) -> int:
    """Generate epistemic traces for a specific domain."""
    
    logger.info(f"Generating traces for domain: {domain}")
    
    # Initialize simulator
    simulator = MockSimulator(seed=config["seed"])
    
    # Prepare budget
    budget_config = config["budgets"]
    budget = Budget(dt_ms=budget_config["dt_ms"], dollars=budget_config["dollars"])
    
    records = []
    attempts = 0
    max_attempts = target_episodes * 3  # Allow some failures
    
    while len(records) < target_episodes and attempts < max_attempts:
        attempts += 1
        
        # Vary complexity
        complexity = simulator.rng.randint(1, 3)
        
        try:
            record = generate_epistemic_record(
                domain, complexity, budget, config, simulator, logger
            )
            
            if record is not None:
                records.append(record)
                
                if len(records) % 50 == 0:
                    logger.info(f"{domain}: Generated {len(records)}/{target_episodes} records")
        
        except Exception as e:
            logger.error(f"Error generating record for {domain}: {e}")
            continue
    
    # Write records to file
    Path(output_file).parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_file, 'w') as f:
        for record in records:
            f.write(json.dumps(record) + '\n')
    
    logger.info(f"{domain}: Generated {len(records)} records, saved to {output_file}")
    return len(records)


def main():
    parser = argparse.ArgumentParser(description="Generate epistemic traces")
    parser.add_argument("--config", required=True, help="Configuration file (YAML)")
    
    args = parser.parse_args()
    
    # Load configuration
    try:
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
    except Exception as e:
        print(f"Error loading config: {e}")
        sys.exit(1)
    
    # Setup logging
    logger = setup_logging(config["outputs"]["log_file"])
    logger.info(f"Starting epistemic trace generation with config: {args.config}")
    
    # Calculate episodes per domain
    total_episodes = config["episodes"]
    domains = config["domains"]
    episodes_per_domain = total_episodes // len(domains)
    
    logger.info(f"Target: {episodes_per_domain} episodes per domain ({len(domains)} domains)")
    
    # Generate traces for each domain
    total_generated = 0
    
    for domain in domains:
        output_key = f"{domain}_file"
        if output_key not in config["outputs"]:
            logger.error(f"Missing output file config for domain: {domain}")
            continue
        
        output_file = config["outputs"][output_key]
        generated = generate_traces_for_domain(
            domain, episodes_per_domain, config, output_file, logger
        )
        total_generated += generated
    
    # Summary
    logger.info(f"GENERATION COMPLETE: {total_generated} total records generated")
    
    if total_generated < total_episodes * 0.8:  # Less than 80% of target
        logger.warning(f"Generated fewer records than target ({total_generated} < {total_episodes})")
        sys.exit(1)
    else:
        logger.info("Generation successful")


if __name__ == "__main__":
    main()