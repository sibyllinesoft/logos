"""
Mastermind/Wordle Game Specification
Constrained S-Expression Agent System

This game requires players to guess a secret sequence through feedback.
State representation uses S-expressions only.
Supports collapse/expand/query operations for cognitive gameplay.
"""

import random
from typing import Dict, List, Any, Tuple, Optional
from dataclasses import dataclass
from simulator.cost_ledger import CostVector
import hashlib
import json

@dataclass
class MastermindState:
    """State representation for Mastermind game in S-expression format."""
    secret_code: List[str]      # Hidden target sequence
    guesses: List[List[str]]    # List of guess attempts
    feedback: List[List[str]]   # List of feedback for each guess
    game_over: bool = False
    won: bool = False
    max_guesses: int = 6
    code_length: int = 4
    color_set: List[str] = None
    
    def __post_init__(self):
        if self.color_set is None:
            self.color_set = ['R', 'G', 'B', 'Y', 'O', 'P']  # Red, Green, Blue, Yellow, Orange, Purple

    def to_sexp(self) -> str:
        """Convert state to S-expression format."""
        # Encode guesses and feedback as nested lists
        guesses_sexp = []
        for guess in self.guesses:
            guesses_sexp.append(f"({' '.join(guess)})")
        
        feedback_sexp = []
        for fb in self.feedback:
            feedback_sexp.append(f"({' '.join(fb)})")
        
        return f"""(state
  (game mastermind)
  (secret-hidden true)
  (guesses ({' '.join(guesses_sexp)}))
  (feedback ({' '.join(feedback_sexp)}))
  (game-over {str(self.game_over).lower()})
  (won {str(self.won).lower()})
  (remaining-guesses {self.max_guesses - len(self.guesses)})
  (code-length {self.code_length})
  (color-set ({' '.join(self.color_set)})))"""

    def get_state_hash(self) -> str:
        """Generate hash of current state for caching/indexing."""
        state_data = {
            'guesses': self.guesses,
            'feedback': self.feedback,
            'game_over': self.game_over,
            'won': self.won
        }
        state_str = json.dumps(state_data, sort_keys=True)
        return hashlib.sha256(state_str.encode()).hexdigest()

class MastermindGame:
    """
    Mastermind game implementation with S-expression state.
    
    The game requires cognitive operations:
    - collapse: Summarize possible solutions based on feedback
    - expand: Generate specific guess candidates  
    - create-index: Index guesses by feedback patterns
    - query: Find guesses matching specific criteria
    """
    
    def __init__(self, code_length: int = 4, max_guesses: int = 6, 
                 color_count: int = 6, seed: Optional[int] = None):
        self.code_length = code_length
        self.max_guesses = max_guesses
        self.color_count = color_count
        self.colors = ['R', 'G', 'B', 'Y', 'O', 'P', 'W', 'K'][:color_count]
        
        if seed is not None:
            random.seed(seed)
    
    def generate_secret(self) -> List[str]:
        """Generate random secret code."""
        return random.choices(self.colors, k=self.code_length)
    
    def create_initial_state(self, secret: Optional[List[str]] = None) -> MastermindState:
        """Create initial game state."""
        if secret is None:
            secret = self.generate_secret()
            
        return MastermindState(
            secret_code=secret,
            guesses=[],
            feedback=[],
            game_over=False,
            won=False,
            max_guesses=self.max_guesses,
            code_length=self.code_length,
            color_set=self.colors
        )
    
    def make_guess(self, state: MastermindState, guess: List[str]) -> Tuple[MastermindState, CostVector]:
        """
        Make a guess and update state with feedback.
        
        Args:
            state: Current game state
            guess: Guess attempt as list of colors
            
        Returns:
            (new_state, cost_of_guess)
        """
        if state.game_over:
            raise ValueError("Game is already over")
            
        if len(guess) != state.code_length:
            raise ValueError(f"Guess must have length {state.code_length}")
            
        if not all(color in state.color_set for color in guess):
            raise ValueError(f"All colors must be from: {state.color_set}")
        
        # Calculate feedback
        feedback = self._calculate_feedback(state.secret_code, guess)
        
        # Create new state
        new_guesses = state.guesses + [guess]
        new_feedback = state.feedback + [feedback]
        
        # Check win condition
        won = feedback.count('B') == state.code_length  # All black pegs
        game_over = won or len(new_guesses) >= state.max_guesses
        
        new_state = MastermindState(
            secret_code=state.secret_code,
            guesses=new_guesses,
            feedback=new_feedback,
            game_over=game_over,
            won=won,
            max_guesses=state.max_guesses,
            code_length=state.code_length,
            color_set=state.color_set
        )
        
        # Cost calculation: each guess has fixed cognitive cost
        cost = CostVector(
            dt=100.0,  # 100ms thinking time per guess
            dflops=0.01,  # Minimal computation
            d_dollar=0.001,  # Small cost per guess
            risk=0.0
        )
        
        return new_state, cost
    
    def _calculate_feedback(self, secret: List[str], guess: List[str]) -> List[str]:
        """
        Calculate Mastermind feedback (black and white pegs).
        
        Black peg (B): Correct color in correct position
        White peg (W): Correct color in wrong position
        
        Returns list of 'B' and 'W' pegs, padded with empty strings.
        """
        if len(secret) != len(guess):
            raise ValueError("Secret and guess must have same length")
        
        feedback = []
        secret_copy = secret.copy()
        guess_copy = guess.copy()
        
        # First pass: find exact matches (black pegs)
        black_count = 0
        for i in range(len(secret)):
            if secret[i] == guess[i]:
                feedback.append('B')
                black_count += 1
                secret_copy[i] = None  # Mark as used
                guess_copy[i] = None   # Mark as used
        
        # Second pass: find color matches in wrong positions (white pegs)
        white_count = 0
        for i in range(len(guess)):
            if guess_copy[i] is not None:  # Not already matched
                if guess_copy[i] in secret_copy:
                    feedback.append('W')
                    white_count += 1
                    # Remove first occurrence of this color from secret
                    secret_copy[secret_copy.index(guess_copy[i])] = None
        
        # Sort feedback: blacks first, then whites
        feedback.sort(key=lambda x: (x != 'B', x != 'W'))
        
        # Pad to code length (traditional Mastermind shows empty pegs)
        while len(feedback) < self.code_length:
            feedback.append('')
        
        return feedback[:self.code_length]  # Ensure exact length
    
    def get_possible_solutions(self, state: MastermindState) -> List[List[str]]:
        """
        Get all possible solutions consistent with current feedback.
        This is used for collapse operations.
        """
        if not state.guesses:
            # All combinations possible initially
            return self._generate_all_combinations()
        
        possible = []
        all_combinations = self._generate_all_combinations()
        
        for candidate in all_combinations:
            consistent = True
            for guess, feedback in zip(state.guesses, state.feedback):
                if self._calculate_feedback(candidate, guess) != feedback:
                    consistent = False
                    break
            
            if consistent:
                possible.append(candidate)
        
        return possible
    
    def _generate_all_combinations(self) -> List[List[str]]:
        """Generate all possible color combinations."""
        from itertools import product
        return [list(combo) for combo in product(self.colors, repeat=self.code_length)]
    
    def suggest_next_guess(self, state: MastermindState, strategy: str = "minimax") -> List[str]:
        """
        Suggest optimal next guess using specified strategy.
        Used for baseline comparison.
        """
        if not state.guesses:
            # First guess: use balanced initial guess
            return ['R', 'G', 'B', 'Y'][:state.code_length]
        
        possible_solutions = self.get_possible_solutions(state)
        
        if len(possible_solutions) <= 1:
            return possible_solutions[0] if possible_solutions else self.generate_secret()
        
        if strategy == "minimax":
            return self._minimax_guess(state, possible_solutions)
        elif strategy == "entropy":
            return self._entropy_guess(state, possible_solutions)
        else:
            # Random choice from possible solutions
            return random.choice(possible_solutions)
    
    def _minimax_guess(self, state: MastermindState, possible_solutions: List[List[str]]) -> List[str]:
        """Implement minimax strategy for optimal guessing."""
        all_combinations = self._generate_all_combinations()
        best_guess = None
        best_worst_case = float('inf')
        
        for candidate_guess in all_combinations[:100]:  # Limit search for performance
            worst_case = 0
            
            # Group possible solutions by their feedback to this guess
            feedback_groups = {}
            for solution in possible_solutions:
                feedback = tuple(self._calculate_feedback(solution, candidate_guess))
                if feedback not in feedback_groups:
                    feedback_groups[feedback] = 0
                feedback_groups[feedback] += 1
            
            # Worst case is largest group size
            worst_case = max(feedback_groups.values())
            
            if worst_case < best_worst_case:
                best_worst_case = worst_case
                best_guess = candidate_guess
        
        return best_guess or possible_solutions[0]
    
    def _entropy_guess(self, state: MastermindState, possible_solutions: List[List[str]]) -> List[str]:
        """Implement maximum entropy strategy."""
        import math
        
        all_combinations = self._generate_all_combinations()
        best_guess = None
        max_entropy = -1
        
        for candidate_guess in all_combinations[:100]:  # Limit search
            # Calculate entropy of feedback distribution
            feedback_groups = {}
            for solution in possible_solutions:
                feedback = tuple(self._calculate_feedback(solution, candidate_guess))
                if feedback not in feedback_groups:
                    feedback_groups[feedback] = 0
                feedback_groups[feedback] += 1
            
            # Calculate entropy
            total = len(possible_solutions)
            entropy = 0
            for count in feedback_groups.values():
                if count > 0:
                    p = count / total
                    entropy -= p * math.log2(p)
            
            if entropy > max_entropy:
                max_entropy = entropy
                best_guess = candidate_guess
        
        return best_guess or possible_solutions[0]

def parse_guess_from_sexp(sexp_str: str) -> List[str]:
    """Parse a guess from S-expression format."""
    # Simple parser for "(guess R G B Y)" format
    sexp_str = sexp_str.strip()
    if sexp_str.startswith('(guess ') and sexp_str.endswith(')'):
        content = sexp_str[7:-1]  # Remove "(guess " and ")"
        return content.split()
    else:
        raise ValueError(f"Invalid guess S-expression: {sexp_str}")

if __name__ == "__main__":
    # Test the Mastermind game
    game = MastermindGame(seed=42)
    initial_state = game.create_initial_state(['R', 'G', 'B', 'Y'])
    
    print("Initial state S-expression:")
    print(initial_state.to_sexp())
    print()
    
    # Make some test guesses
    test_guesses = [
        ['R', 'R', 'R', 'R'],  # Should get 1 black, 0 white
        ['R', 'G', 'O', 'P'],  # Should get 2 black, 0 white  
        ['R', 'G', 'B', 'Y']   # Should get 4 black, 0 white (win)
    ]
    
    current_state = initial_state
    for i, guess in enumerate(test_guesses):
        print(f"Making guess {i+1}: {guess}")
        new_state, cost = game.make_guess(current_state, guess)
        print(f"Feedback: {new_state.feedback[-1]}")
        print(f"Cost: {cost}")
        print(f"Game over: {new_state.game_over}, Won: {new_state.won}")
        print()
        
        current_state = new_state
        if new_state.game_over:
            break
    
    print("Final state S-expression:")
    print(current_state.to_sexp())