# Algorithm Specifications

## LRM Step (Myopic Policy)

The core decision loop for the Language Reasoning Model:

```python
def step(state, belief, budget):
    # Enumerate possible world actions
    world_actions = enumerate_world(state)
    a_star = max(world_actions, key=lambda a: Q_world(state, belief, a))
    ΔQ = Q_world(state, belief, a_star) - Q_world_baseline(state, belief)
    Cw = cost(a_star)

    # Generate epistemic action candidates  
    candidates = propose_epistemics(belief, k=3)
    e_star = max(candidates, key=lambda e: voi_hat(belief, e)/cost(e))

    # Choose action based on value-per-cost ratio
    if voi_hat(belief, e_star)/cost(e_star) > ΔQ/Cw:
        act = e_star
    else:
        act = a_star

    # Enforce budget constraint
    if not budget.can_afford(cost(act)): 
        raise BudgetViolation()
    
    # Execute action
    next_state, obs = simulate_or_observe(state, act)
    
    # Validate epistemic actions with Blackwell dominance
    if is_epistemic(act):
        if not blackwell_dominates(belief, obs): 
            raise DominanceViolation()
        belief = bayes_update(belief, obs)

    budget -= cost(act)
    return next_state, belief, budget
```

## Blackwell Dominance Checks

### Real Variables (Normal-Inverse-Gamma)

```python
def blackwell_real(old, new, eps_sigma=1e-6, eps_cred=1e-6):
    """
    Check if new posterior dominates old in Blackwell order.
    
    Returns True if either:
    1. Variance decreased by at least eps_sigma
    2. Credible interval width decreased by at least eps_cred
    """
    variance_improved = (new.sigma2 <= old.sigma2 - eps_sigma)
    cred_improved = (new.cred_width() <= old.cred_width() - eps_cred)
    
    return variance_improved or cred_improved
```

### Categorical Variables

```python
def blackwell_categorical(old, new, eps_entropy=1e-4, eps_prob=1e-6):
    """
    Check dominance for categorical distributions.
    
    Returns True if either:
    1. Entropy decreased by at least eps_entropy  
    2. Maximum probability increased by at least eps_prob
    """
    old_entropy = -sum(p * log(p) for p in old.probs)
    new_entropy = -sum(p * log(p) for p in new.probs)
    
    entropy_improved = (new_entropy <= old_entropy - eps_entropy)
    prob_improved = (max(new.probs) >= max(old.probs) + eps_prob)
    
    return entropy_improved or prob_improved
```

## Lagrangian Update

```python
def update_lambda(lambda_vec, batch_cost, budget, learning_rate=1e-3):
    """
    Update Lagrange multipliers for cost-constrained optimization.
    
    λ_{k+1} = max(0, λ_k + α (E_batch[Cost] - B))
    """
    violation = batch_cost - budget
    
    new_lambda = CostVector(
        dt=max(0.0, lambda_vec.dt + learning_rate * violation.dt),
        dflops=max(0.0, lambda_vec.dflops + learning_rate * violation.dflops), 
        d_dollar=max(0.0, lambda_vec.d_dollar + learning_rate * violation.d_dollar),
        risk=max(0.0, lambda_vec.risk + learning_rate * violation.risk)
    )
    
    return new_lambda
```

## VOI Computation (Perfect Teacher)

```python
def compute_perfect_voi(belief_state, epistemic_action, world_state):
    """
    Compute perfect Value of Information for teacher training.
    
    Uses knowledge of hidden latents to calculate true expected
    risk reduction from taking epistemic action.
    """
    current_risk = compute_risk(belief_state, world_state)
    
    # Enumerate possible observations
    possible_observations = enumerate_outcomes(epistemic_action, world_state)
    
    expected_risk_after = 0.0
    for obs, prob in possible_observations:
        updated_belief = bayes_update(belief_state, obs)
        risk_after = compute_risk(updated_belief, world_state)
        expected_risk_after += prob * risk_after
    
    voi = max(0.0, current_risk - expected_risk_after)
    return voi
```

## Proposal Generator

```python
def propose_epistemics(belief, k=3):
    """
    Generate top-k epistemic action candidates.
    
    For V2-mini with only real variables:
    - Rank by credible interval width × goal sensitivity
    - Return ask-oracle actions for top-k variables
    """
    candidates = []
    
    # Real variables: rank by uncertainty × importance
    for var_id, var_state in belief.items():
        if var_state['type'] == 'real':
            uncertainty = var_state['cred'][1] - var_state['cred'][0]  # Width
            sensitivity = compute_goal_sensitivity(var_id, belief)
            score = uncertainty * sensitivity
            
            candidates.append({
                'type': 'ask_oracle',
                'variable': var_id,
                'score': score,
                'cost': estimate_oracle_cost(var_id)
            })
    
    # Sort by score and return top-k
    candidates.sort(key=lambda x: x['score'], reverse=True)
    return candidates[:k]
```

## Grammar-Constrained Decoding

```python
def decode_with_grammar(model, input_tokens, grammar_rules, max_length=512):
    """
    Decode while enforcing S-expression grammar constraints.
    
    Uses recursive descent parsing to mask invalid tokens at each step.
    """
    output_tokens = []
    parser_state = GrammarParser(grammar_rules)
    
    for step in range(max_length):
        # Get model logits
        logits = model.forward(input_tokens + output_tokens)
        
        # Mask invalid tokens based on current parser state
        valid_tokens = parser_state.get_valid_tokens()
        mask = create_token_mask(valid_tokens, vocab_size)
        masked_logits = logits + mask  # -inf for invalid tokens
        
        # Sample from valid distribution
        token = sample(masked_logits, temperature=0.7)
        output_tokens.append(token)
        
        # Update parser state
        parser_state.consume_token(token)
        
        if parser_state.is_complete():
            break
    
    return output_tokens
```

## Risk Computation

```python
def compute_risk(belief_state, world_state):
    """
    Compute current risk metric.
    
    Risk = expected remaining moves (Hanoi) + L1 error on target reals
    Scale each component to [0,1] before summation.
    """
    # Hanoi component
    if world_state.hanoi.is_solved():
        hanoi_risk = 0.0
    else:
        optimal_moves = (2 ** world_state.hanoi.num_disks) - 1
        hanoi_risk = max(0.0, optimal_moves - world_state.step_count)
    
    # Arithmetic component  
    arith_error = 0.0
    for var_id, target in world_state.arithmetic.target_values.items():
        if var_id in belief_state:
            # Use posterior mean as estimate
            estimate = belief_state[var_id]['mu']
            arith_error += abs(estimate - target)
        else:
            arith_error += abs(target)
    
    # Normalize to [0, 1]
    max_hanoi_risk = (2 ** world_state.hanoi.num_disks) - 1
    max_arith_risk = 100.0  # Assume max total error of 100
    
    normalized_hanoi = hanoi_risk / max_hanoi_risk if max_hanoi_risk > 0 else 0.0
    normalized_arith = min(arith_error / max_arith_risk, 1.0)
    
    return normalized_hanoi + normalized_arith
```

## Bayes Update (Normal-Inverse-Gamma)

```python
def bayes_update_real(prior, likelihood):
    """
    Update Normal-Inverse-Gamma posterior with Gaussian likelihood.
    
    Prior: NIG(μ₀, λ₀, α₀, β₀)
    Likelihood: N(x_obs, σ_obs²)
    Posterior: NIG(μ₁, λ₁, α₁, β₁)
    """
    # Prior parameters (from belief state)
    mu_0 = prior['mu']  
    lambda_0 = prior['lambda']  # Precision parameter
    alpha_0 = prior['alpha']
    beta_0 = prior['beta']
    
    # Observation
    x_obs = likelihood['mu']
    sigma_obs_sq = likelihood['sigma2']
    
    # Posterior update formulas
    lambda_1 = lambda_0 + 1/sigma_obs_sq
    mu_1 = (lambda_0 * mu_0 + x_obs/sigma_obs_sq) / lambda_1
    alpha_1 = alpha_0 + 0.5
    beta_1 = beta_0 + 0.5 * (lambda_0 * (x_obs - mu_0)**2) / lambda_1
    
    # Convert back to (μ, σ²) representation
    posterior_mu = mu_1
    posterior_sigma2 = beta_1 / (alpha_1 * lambda_1)
    
    # Update credible interval (95%)
    from scipy.stats import t
    df = 2 * alpha_1
    t_critical = t.ppf(0.975, df)
    margin = t_critical * sqrt(posterior_sigma2 * (1 + 1/lambda_1))
    
    return {
        'type': 'real',
        'mu': posterior_mu,
        'sigma2': posterior_sigma2,
        'cred': [posterior_mu - margin, posterior_mu + margin],
        'lambda': lambda_1,
        'alpha': alpha_1,
        'beta': beta_1
    }
```

These algorithms form the core computational primitives of the system. Each is designed to be:

1. **Mathematically sound**: Based on established Bayesian principles
2. **Computationally efficient**: O(1) or O(k) operations where possible
3. **Numerically stable**: Handles edge cases and precision issues
4. **Contractually validated**: Each algorithm has associated test contracts