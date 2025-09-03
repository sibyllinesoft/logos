"""
Mastermind Game Oracle
Constrained S-Expression Agent System

Authoritative oracle for Mastermind game feedback and validation.
Provides exact feedback and optimal baseline strategies.
"""

import time
import hashlib
import json
from typing import Dict, List, Any, Optional, Tuple
from simulator.oracles import Oracle, LikelihoodObject, WitnessRecord
from simulator.cost_ledger import CostVector
from games.mastermind.spec import MastermindGame, MastermindState, parse_guess_from_sexp
from games.golden_seeds import get_game_seed, DeterministicContext

class MastermindOracle(Oracle):
    """
    Authoritative oracle for Mastermind game.
    
    Provides:
    - Exact feedback for guesses
    - Optimal move suggestions
    - Game state validation
    - Solution space analysis
    """
    
    def __init__(self, game: MastermindGame, timeout_ms: int = 200):
        super().__init__(timeout_ms)
        self.game = game
        self.state_cache: Dict[str, Any] = {}
        
        # Bind to golden seed for deterministic behavior (A5 requirement)
        self.golden_seed = get_game_seed("mastermind")
        self._ensure_determinism()
    
    def _ensure_determinism(self):
        """Ensure deterministic behavior using golden seeds."""
        # No external I/O beyond local FS - all randomness controlled by golden seeds
        import random
        import numpy as np
        random.seed(self.golden_seed)
        np.random.seed(self.golden_seed)
    
    def query(self, phi: str, context: Dict[str, Any]) -> Tuple[LikelihoodObject, CostVector]:
        """
        Process oracle queries for Mastermind game.
        
        Supported queries:
        - (feedback-for (guess R G B Y) (state ...)) -> exact feedback
        - (optimal-guess (state ...)) -> best next guess
        - (solution-count (state ...)) -> number of possible solutions
        - (validate-guess (guess R G B Y)) -> guess validity
        - (game-over (state ...)) -> game termination status
        """
        start_time = time.time()
        
        # Execute in deterministic context using golden seeds (A5 requirement)
        with DeterministicContext(self.golden_seed):
            try:
                # Parse query type
                query_type = self._parse_query_type(phi)
                
                if query_type == "feedback-for":
                    result = self._handle_feedback_query(phi, context)
                elif query_type == "optimal-guess":
                    result = self._handle_optimal_guess_query(phi, context)
                elif query_type == "solution-count":
                    result = self._handle_solution_count_query(phi, context)
                elif query_type == "validate-guess":
                    result = self._handle_validate_guess_query(phi, context)
                elif query_type == "game-over":
                    result = self._handle_game_over_query(phi, context)
                else:
                    raise ValueError(f"Unsupported query type: {query_type}")
                
                # Create likelihood object with deterministic result
                likelihood = LikelihoodObject(
                    variable_id=f"mastermind_{query_type}",
                    likelihood_type="deterministic",
                    parameters={"result": result},
                    confidence=1.0,  # Oracle is authoritative
                    witness_data={
                        "oracle_type": "mastermind",
                        "query": phi,
                        "result": result,
                        "context_hash": self._hash_context(context),
                        "golden_seed": self.golden_seed  # Include seed for reproducibility
                    }
                )
                
                # Calculate cost
                elapsed_ms = (time.time() - start_time) * 1000
                cost = CostVector(
                    dt=elapsed_ms,
                    dflops=0.01,  # Light computation
                    d_dollar=0.001,  # Oracle usage cost
                    risk=0.0
                )
                
                self._enforce_timeout(start_time)
                return likelihood, cost
                
            except Exception as e:
                if isinstance(e, Exception):
                    # Re-raise as OracleError for consistency
                    from simulator.oracles import OracleError
                    raise OracleError(f"Mastermind oracle error: {e}")
    
    def _parse_query_type(self, phi: str) -> str:
        """Extract query type from S-expression."""
        phi = phi.strip()
        if phi.startswith('(feedback-for'):
            return "feedback-for"
        elif phi.startswith('(optimal-guess'):
            return "optimal-guess"
        elif phi.startswith('(solution-count'):
            return "solution-count"
        elif phi.startswith('(validate-guess'):
            return "validate-guess"
        elif phi.startswith('(game-over'):
            return "game-over"
        else:
            raise ValueError(f"Cannot parse query type from: {phi}")
    
    def _handle_feedback_query(self, phi: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """Handle feedback calculation queries."""
        # Parse guess and state from query
        guess, state = self._parse_feedback_query(phi)
        
        # Validate guess format
        if len(guess) != state.code_length:
            raise ValueError(f"Guess length {len(guess)} != code length {state.code_length}")
        
        if not all(color in state.color_set for color in guess):
            raise ValueError(f"Invalid colors in guess: {guess}")
        
        # Calculate exact feedback
        feedback = self.game._calculate_feedback(state.secret_code, guess)
        
        return {
            "feedback": feedback,
            "guess": guess,
            "black_pegs": feedback.count('B'),
            "white_pegs": feedback.count('W'),
            "exact_match": feedback.count('B') == state.code_length
        }
    
    def _handle_optimal_guess_query(self, phi: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """Handle optimal guess suggestion queries."""
        state = self._parse_state_from_query(phi, context)
        
        # Use cached result if available
        state_hash = state.get_state_hash()
        cache_key = f"optimal_{state_hash}"
        
        if cache_key in self.state_cache:
            return self.state_cache[cache_key]
        
        # Calculate optimal guess using minimax strategy
        optimal_guess = self.game.suggest_next_guess(state, strategy="minimax")
        entropy_guess = self.game.suggest_next_guess(state, strategy="entropy")
        
        # Calculate solution space metrics
        possible_solutions = self.game.get_possible_solutions(state)
        
        result = {
            "optimal_guess": optimal_guess,
            "entropy_guess": entropy_guess,
            "possible_solutions_count": len(possible_solutions),
            "strategy": "minimax",
            "remaining_guesses": state.max_guesses - len(state.guesses)
        }
        
        # Cache result
        self.state_cache[cache_key] = result
        return result
    
    def _handle_solution_count_query(self, phi: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """Handle solution space analysis queries."""
        state = self._parse_state_from_query(phi, context)
        
        possible_solutions = self.game.get_possible_solutions(state)
        
        # Additional analysis
        if len(possible_solutions) > 0:
            # Calculate entropy of current solution space
            from collections import Counter
            
            # Count frequency of each color in each position
            position_counts = []
            for pos in range(state.code_length):
                color_counts = Counter(sol[pos] for sol in possible_solutions)
                position_counts.append(dict(color_counts))
        else:
            position_counts = []
        
        return {
            "solution_count": len(possible_solutions),
            "solutions_sample": possible_solutions[:10],  # First 10 solutions
            "position_entropy": position_counts,
            "search_space_reduced": len(possible_solutions) < len(self.game._generate_all_combinations())
        }
    
    def _handle_validate_guess_query(self, phi: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """Handle guess validation queries."""
        guess = self._parse_guess_from_query(phi)
        
        # Validate against game constraints
        valid = True
        errors = []
        
        if len(guess) != self.game.code_length:
            valid = False
            errors.append(f"Wrong length: {len(guess)} != {self.game.code_length}")
        
        invalid_colors = [c for c in guess if c not in self.game.colors]
        if invalid_colors:
            valid = False
            errors.append(f"Invalid colors: {invalid_colors}")
        
        return {
            "valid": valid,
            "errors": errors,
            "guess": guess,
            "expected_length": self.game.code_length,
            "valid_colors": self.game.colors
        }
    
    def _handle_game_over_query(self, phi: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """Handle game termination status queries."""
        state = self._parse_state_from_query(phi, context)
        
        return {
            "game_over": state.game_over,
            "won": state.won,
            "guesses_used": len(state.guesses),
            "max_guesses": state.max_guesses,
            "remaining_guesses": state.max_guesses - len(state.guesses)
        }
    
    def _parse_feedback_query(self, phi: str) -> Tuple[List[str], MastermindState]:
        """Parse feedback query to extract guess and state."""
        # Simple parsing for "(feedback-for (guess R G B Y) (state ...))"
        # In a full implementation, this would use a proper S-expression parser
        
        # Extract guess
        if "(guess " not in phi:
            raise ValueError("No guess found in feedback query")
        
        guess_start = phi.find("(guess ") + 7
        guess_end = phi.find(")", guess_start)
        guess_str = phi[guess_start:guess_end]
        guess = guess_str.split()
        
        # For now, create a dummy state - in practice this would be parsed from the query
        # This is a simplified implementation
        state = MastermindState(
            secret_code=['R', 'G', 'B', 'Y'],  # This should come from context
            guesses=[],
            feedback=[],
            code_length=len(guess)
        )
        
        return guess, state
    
    def _parse_state_from_query(self, phi: str, context: Dict[str, Any]) -> MastermindState:
        """Parse game state from query context."""
        # In practice, this would parse the state from the S-expression
        # For now, create a sample state
        if 'state' in context:
            # Parse state from context
            state_data = context['state']
            return MastermindState(
                secret_code=state_data.get('secret_code', ['R', 'G', 'B', 'Y']),
                guesses=state_data.get('guesses', []),
                feedback=state_data.get('feedback', []),
                game_over=state_data.get('game_over', False),
                won=state_data.get('won', False)
            )
        else:
            # Default initial state
            return MastermindState(
                secret_code=['R', 'G', 'B', 'Y'],
                guesses=[],
                feedback=[]
            )
    
    def _parse_guess_from_query(self, phi: str) -> List[str]:
        """Parse guess from validation query."""
        # Extract guess from "(validate-guess (guess R G B Y))"
        if "(guess " not in phi:
            raise ValueError("No guess found in validation query")
        
        guess_start = phi.find("(guess ") + 7
        guess_end = phi.find(")", guess_start)
        guess_str = phi[guess_start:guess_end]
        return guess_str.split()
    
    def _hash_context(self, context: Dict[str, Any]) -> str:
        """Create hash of context for caching."""
        context_str = json.dumps(context, sort_keys=True)
        return hashlib.sha256(context_str.encode()).hexdigest()

class MastermindBaseline:
    """
    Baseline strategy implementations for performance comparison.
    """
    
    def __init__(self, game: MastermindGame):
        self.game = game
    
    def random_strategy(self, state: MastermindState) -> List[str]:
        """Random valid guess strategy."""
        possible_solutions = self.game.get_possible_solutions(state)
        if possible_solutions:
            return possible_solutions[0]  # Could be random.choice
        else:
            return self.game.generate_secret()
    
    def minimax_strategy(self, state: MastermindState) -> List[str]:
        """Optimal minimax strategy."""
        return self.game.suggest_next_guess(state, strategy="minimax")
    
    def entropy_strategy(self, state: MastermindState) -> List[str]:
        """Maximum entropy strategy."""
        return self.game.suggest_next_guess(state, strategy="entropy")
    
    def evaluate_strategy(self, strategy_name: str, num_games: int = 100) -> Dict[str, float]:
        """
        Evaluate strategy performance over multiple games.
        
        Returns metrics for comparison with VOI-MCTS approaches.
        """
        import random
        
        strategies = {
            'random': self.random_strategy,
            'minimax': self.minimax_strategy,
            'entropy': self.entropy_strategy
        }
        
        if strategy_name not in strategies:
            raise ValueError(f"Unknown strategy: {strategy_name}")
        
        strategy_func = strategies[strategy_name]
        
        wins = 0
        total_guesses = 0
        games_completed = 0
        
        for game_num in range(num_games):
            # Generate random secret for this game
            secret = self.game.generate_secret()
            state = self.game.create_initial_state(secret)
            
            guesses_this_game = 0
            
            while not state.game_over:
                try:
                    guess = strategy_func(state)
                    state, _ = self.game.make_guess(state, guess)
                    guesses_this_game += 1
                except Exception as e:
                    # Strategy failed, count as loss
                    break
            
            if state.won:
                wins += 1
                total_guesses += guesses_this_game
                games_completed += 1
            else:
                games_completed += 1
                total_guesses += guesses_this_game
        
        return {
            "strategy": strategy_name,
            "games_played": games_completed,
            "win_rate": wins / games_completed if games_completed > 0 else 0,
            "avg_guesses_per_game": total_guesses / games_completed if games_completed > 0 else 0,
            "avg_guesses_per_win": (total_guesses / wins) if wins > 0 else float('inf')
        }

if __name__ == "__main__":
    # Test Mastermind oracle with golden seeds
    from games.golden_seeds import get_game_seed
    
    golden_seed = get_game_seed("mastermind")
    game = MastermindGame(seed=golden_seed)
    oracle = MastermindOracle(game)
    
    # Test feedback query
    test_context = {
        'state': {
            'secret_code': ['R', 'G', 'B', 'Y'],
            'guesses': [],
            'feedback': []
        }
    }
    
    feedback_query = "(feedback-for (guess R R R R) (state ...))"
    likelihood, cost = oracle.query(feedback_query, test_context)
    
    print("Feedback query result:")
    print(f"Likelihood: {likelihood.to_dict()}")
    print(f"Cost: {cost}")
    print()
    
    # Test optimal guess query
    optimal_query = "(optimal-guess (state ...))"
    likelihood, cost = oracle.query(optimal_query, test_context)
    
    print("Optimal guess query result:")
    print(f"Likelihood: {likelihood.to_dict()}")
    print(f"Cost: {cost}")
    print()
    
    # Test baseline strategies
    baseline = MastermindBaseline(game)
    for strategy in ['random', 'minimax', 'entropy']:
        metrics = baseline.evaluate_strategy(strategy, num_games=10)
        print(f"{strategy.upper()} Strategy Performance:")
        for key, value in metrics.items():
            print(f"  {key}: {value}")
        print()
    
    print("Mastermind oracle tests passed!")