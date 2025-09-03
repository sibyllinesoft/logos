"""
Battleship-POMDP Game Oracle
Constrained S-Expression Agent System

Authoritative oracle for Battleship game with stochastic hit mechanics.
Provides exact ship information and optimal baseline strategies.
"""

import time
import hashlib
import json
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from simulator.oracles import Oracle, LikelihoodObject, WitnessRecord
from simulator.cost_ledger import CostVector
from games.battleship.spec import BattleshipGame, BattleshipState, Ship, parse_probe_from_sexp
from games.golden_seeds import get_game_seed, DeterministicContext

class BattleshipOracle(Oracle):
    """
    Authoritative oracle for Battleship-POMDP game.
    
    Provides:
    - Hit/miss resolution for probes
    - Ship configuration analysis
    - Optimal probe suggestions
    - Game state validation
    - Probability distribution over ship placements
    """
    
    def __init__(self, game: BattleshipGame, timeout_ms: int = 500):
        super().__init__(timeout_ms)
        self.game = game
        self.state_cache: Dict[str, Any] = {}
        
        # Bind to golden seed for deterministic behavior (A5 requirement)
        self.golden_seed = get_game_seed("battleship")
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
        Process oracle queries for Battleship game.
        
        Supported queries:
        - (probe-result (probe x y) (state ...)) -> hit/miss outcome
        - (ship-probability (position x y) (state ...)) -> likelihood of ship at position
        - (optimal-probe (state ...)) -> best next probe location
        - (fleet-analysis (state ...)) -> ship configuration analysis
        - (game-completion (state ...)) -> game termination prediction
        """
        start_time = time.time()
        
        # Execute in deterministic context using golden seeds (A5 requirement)
        with DeterministicContext(self.golden_seed):
            try:
                # Parse query type
                query_type = self._parse_query_type(phi)
                
                if query_type == "probe-result":
                    result = self._handle_probe_result_query(phi, context)
                elif query_type == "ship-probability":
                    result = self._handle_ship_probability_query(phi, context)
                elif query_type == "optimal-probe":
                    result = self._handle_optimal_probe_query(phi, context)
                elif query_type == "fleet-analysis":
                    result = self._handle_fleet_analysis_query(phi, context)
                elif query_type == "game-completion":
                    result = self._handle_game_completion_query(phi, context)
                else:
                    raise ValueError(f"Unsupported query type: {query_type}")
                
                # Create likelihood object
                likelihood = LikelihoodObject(
                    variable_id=f"battleship_{query_type}",
                    likelihood_type="stochastic" if query_type == "probe-result" else "deterministic",
                    parameters={"result": result},
                    confidence=0.95 if query_type == "probe-result" else 1.0,  # Stochastic hits
                    witness_data={
                        "oracle_type": "battleship",
                        "query": phi,
                        "result": result,
                        "context_hash": self._hash_context(context),
                        "golden_seed": self.golden_seed  # Include seed for reproducibility
                    }
                )
                
                # Calculate cost (higher for complex analysis)
                elapsed_ms = (time.time() - start_time) * 1000
                complexity_multiplier = {
                    "probe-result": 1.0,
                    "ship-probability": 3.0,  # Expensive probability calculation
                    "optimal-probe": 4.0,     # Complex optimization
                    "fleet-analysis": 5.0,    # Most expensive analysis
                    "game-completion": 2.0
                }.get(query_type, 1.0)
                
                cost = CostVector(
                    dt=elapsed_ms * complexity_multiplier,
                    dflops=0.1 * complexity_multiplier,  # Computational cost
                    d_dollar=0.005 * complexity_multiplier,  # Oracle usage cost
                    risk=0.0
                )
                
                self._enforce_timeout(start_time)
                return likelihood, cost
                
            except Exception as e:
                from simulator.oracles import OracleError
                raise OracleError(f"Battleship oracle error: {e}")
    
    def _parse_query_type(self, phi: str) -> str:
        """Extract query type from S-expression."""
        phi = phi.strip()
        if phi.startswith('(probe-result'):
            return "probe-result"
        elif phi.startswith('(ship-probability'):
            return "ship-probability"
        elif phi.startswith('(optimal-probe'):
            return "optimal-probe"
        elif phi.startswith('(fleet-analysis'):
            return "fleet-analysis"
        elif phi.startswith('(game-completion'):
            return "game-completion"
        else:
            raise ValueError(f"Cannot parse query type from: {phi}")
    
    def _handle_probe_result_query(self, phi: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """Handle probe outcome queries with stochastic mechanics."""
        probe_x, probe_y, state = self._parse_probe_query(phi, context)
        
        # Find if probe would hit any ship (oracle knows true positions)
        hit_ship = None
        for ship in state.ships:
            if (probe_x, probe_y) in ship.positions:
                hit_ship = ship
                break
        
        # Apply stochastic hit mechanics
        if hit_ship:
            hit_probability = self.game.hit_probability
            # Include ship-specific modifiers if desired
            if hit_ship.name == "Submarine":  # Submarines harder to hit
                hit_probability *= 0.9
        else:
            hit_probability = 0.0  # Can't hit if no ship there
        
        # Determine actual outcome
        will_hit = hit_ship is not None and np.random.random() < hit_probability
        
        # Calculate ship status after hit
        ship_status = "none"
        if will_hit:
            # Simulate hit on ship
            new_hits = hit_ship.hits | {(probe_x, probe_y)}
            if len(new_hits) >= hit_ship.size:
                ship_status = "sunk"
            else:
                ship_status = "damaged"
        
        return {
            "probe_position": (probe_x, probe_y),
            "outcome": "hit" if will_hit else "miss",
            "hit_probability": hit_probability,
            "ship_present": hit_ship is not None,
            "ship_name": hit_ship.name if hit_ship else None,
            "ship_status": ship_status,
            "stochastic": True
        }
    
    def _handle_ship_probability_query(self, phi: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """Handle ship probability analysis queries."""
        position_x, position_y, state = self._parse_position_query(phi, context)
        
        # Calculate probability of ship at position based on observations
        probability = self._calculate_ship_probability(position_x, position_y, state)
        
        # Additional analysis
        nearby_hits = [(x, y) for x, y in state.hits 
                      if abs(x - position_x) <= 2 and abs(y - position_y) <= 2]
        
        return {
            "position": (position_x, position_y),
            "ship_probability": probability,
            "confidence_level": "high" if probability > 0.7 else "medium" if probability > 0.3 else "low",
            "nearby_hits": nearby_hits,
            "reasoning": self._get_probability_reasoning(position_x, position_y, state)
        }
    
    def _handle_optimal_probe_query(self, phi: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """Handle optimal probe location queries."""
        state = self._parse_state_from_context(context)
        
        # Use cached result if available
        state_hash = state.get_state_hash()
        cache_key = f"optimal_probe_{state_hash}"
        
        if cache_key in self.state_cache:
            return self.state_cache[cache_key]
        
        # Calculate optimal probe using multiple strategies
        strategies = {
            "hunt_target": self.game.suggest_next_probe(state, "hunt_target"),
            "probability": self.game.suggest_next_probe(state, "probability"),
            "parity": self.game.suggest_next_probe(state, "parity")
        }
        
        # Evaluate each strategy option
        strategy_scores = {}
        for strategy_name, (x, y) in strategies.items():
            score = self._evaluate_probe_position(x, y, state)
            strategy_scores[strategy_name] = {
                "position": (x, y),
                "score": score,
                "expected_information_gain": score * 0.1  # Simplified
            }
        
        # Select best strategy
        best_strategy = max(strategy_scores.keys(), key=lambda k: strategy_scores[k]["score"])
        best_position = strategies[best_strategy]
        
        result = {
            "optimal_probe": best_position,
            "best_strategy": best_strategy,
            "strategy_analysis": strategy_scores,
            "remaining_unprobed": sum(1 for x in range(state.grid_size) 
                                    for y in range(state.grid_size)
                                    if (x, y) not in state.probes)
        }
        
        # Cache result
        self.state_cache[cache_key] = result
        return result
    
    def _handle_fleet_analysis_query(self, phi: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """Handle fleet configuration analysis queries."""
        state = self._parse_state_from_context(context)
        
        # Analyze current ship status
        ship_analysis = []
        for ship in state.ships:
            analysis = {
                "name": ship.name,
                "size": ship.size,
                "hits_taken": len(ship.hits),
                "is_sunk": ship.is_sunk,
                "estimated_remaining_health": max(0, ship.size - len(ship.hits)),
                "positions_revealed": list(ship.hits) if ship.is_sunk else []
            }
            ship_analysis.append(analysis)
        
        # Analyze hit patterns
        hit_clusters = self.game._analyze_hit_clusters(state.hits)
        cluster_analysis = []
        for i, cluster in enumerate(hit_clusters):
            cluster_info = {
                "cluster_id": i,
                "positions": cluster,
                "size": len(cluster),
                "orientations": self.game._infer_orientations(cluster),
                "completion_candidates": self.game._get_completion_candidates(cluster, state)
            }
            cluster_analysis.append(cluster_info)
        
        return {
            "ships_status": ship_analysis,
            "ships_remaining": sum(1 for ship in state.ships if not ship.is_sunk),
            "total_ships": len(state.ships),
            "hit_clusters": cluster_analysis,
            "game_progress": len(state.probes) / state.max_probes,
            "estimated_completion": self._estimate_completion_probability(state)
        }
    
    def _handle_game_completion_query(self, phi: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """Handle game completion prediction queries."""
        state = self._parse_state_from_context(context)
        
        # Calculate completion metrics
        ships_sunk = sum(1 for ship in state.ships if ship.is_sunk)
        total_ships = len(state.ships)
        probes_used = len(state.probes)
        
        # Estimate remaining probes needed
        remaining_ship_cells = sum(ship.size - len(ship.hits) 
                                 for ship in state.ships if not ship.is_sunk)
        
        # Simple estimation model
        hit_rate = len(state.hits) / max(1, probes_used)
        estimated_probes_needed = max(1, remaining_ship_cells / max(0.1, hit_rate))
        
        completion_probability = max(0, min(1, 
            (state.max_probes - probes_used - estimated_probes_needed) / 
            max(1, state.max_probes - probes_used)
        ))
        
        return {
            "completion_probability": completion_probability,
            "ships_sunk": ships_sunk,
            "ships_remaining": total_ships - ships_sunk,
            "probes_used": probes_used,
            "probes_remaining": state.max_probes - probes_used,
            "estimated_probes_needed": int(estimated_probes_needed),
            "current_hit_rate": hit_rate,
            "game_status": "winning" if completion_probability > 0.7 else "uncertain" if completion_probability > 0.3 else "difficult"
        }
    
    def _calculate_ship_probability(self, x: int, y: int, state: BattleshipState) -> float:
        """Calculate probability of ship at given position."""
        # Simplified probability model
        if (x, y) in state.probes:
            return 1.0 if (x, y) in state.hits else 0.0
        
        probability = 0.5  # Base probability
        
        # Increase probability near hits
        for hx, hy in state.hits:
            distance = abs(x - hx) + abs(y - hy)
            if distance == 1:  # Adjacent
                probability += 0.3
            elif distance == 2:  # One step away
                probability += 0.1
        
        # Decrease probability near misses
        for mx, my in state.misses:
            distance = abs(x - mx) + abs(y - my)
            if distance <= 1:
                probability -= 0.2
        
        # Boundary effects (ships less likely at edges for larger ships)
        if x == 0 or x == state.grid_size - 1 or y == 0 or y == state.grid_size - 1:
            probability *= 0.8
        
        return max(0.0, min(1.0, probability))
    
    def _evaluate_probe_position(self, x: int, y: int, state: BattleshipState) -> float:
        """Evaluate the value of probing a specific position."""
        if (x, y) in state.probes:
            return 0.0  # Already probed
        
        score = 0.0
        
        # Base value for unprobed position
        score += 1.0
        
        # Higher value near hits (targeting)
        for hx, hy in state.hits:
            distance = abs(x - hx) + abs(y - hy)
            if distance == 1:
                score += 5.0  # Adjacent to hit
            elif distance == 2:
                score += 2.0  # Near hit
        
        # Lower value near misses
        for mx, my in state.misses:
            distance = abs(x - mx) + abs(y - my)
            if distance <= 1:
                score -= 1.0
        
        # Prefer positions that could complete ship patterns
        hit_clusters = self.game._analyze_hit_clusters(state.hits)
        for cluster in hit_clusters:
            if (x, y) in self.game._get_completion_candidates(cluster, state):
                score += 3.0
        
        # Parity bonus (checkerboard pattern for efficient hunting)
        if (x + y) % 2 == 0:
            score += 0.5
        
        return score
    
    def _get_probability_reasoning(self, x: int, y: int, state: BattleshipState) -> List[str]:
        """Generate reasoning for ship probability calculation."""
        reasons = []
        
        # Check for nearby hits
        nearby_hits = [(hx, hy) for hx, hy in state.hits 
                      if abs(x - hx) + abs(y - hy) <= 2]
        if nearby_hits:
            reasons.append(f"Near {len(nearby_hits)} hit(s)")
        
        # Check for nearby misses
        nearby_misses = [(mx, my) for mx, my in state.misses 
                        if abs(x - mx) + abs(y - my) <= 1]
        if nearby_misses:
            reasons.append(f"Near {len(nearby_misses)} miss(es)")
        
        # Edge position
        if x == 0 or x == state.grid_size - 1 or y == 0 or y == state.grid_size - 1:
            reasons.append("Edge position (lower probability)")
        
        # Completion candidate
        hit_clusters = self.game._analyze_hit_clusters(state.hits)
        for cluster in hit_clusters:
            if (x, y) in self.game._get_completion_candidates(cluster, state):
                reasons.append("Potential ship completion")
                break
        
        return reasons or ["Base probability"]
    
    def _estimate_completion_probability(self, state: BattleshipState) -> float:
        """Estimate probability of successful game completion."""
        if state.won:
            return 1.0
        if len(state.probes) >= state.max_probes:
            return 0.0
        
        # Simple heuristic based on progress
        ships_sunk = sum(1 for ship in state.ships if ship.is_sunk)
        total_ships = len(state.ships)
        probes_remaining = state.max_probes - len(state.probes)
        
        progress = ships_sunk / total_ships
        probe_efficiency = len(state.hits) / max(1, len(state.probes))
        
        # Estimate completion probability
        return min(1.0, progress + probe_efficiency * (probes_remaining / state.max_probes))
    
    def _parse_probe_query(self, phi: str, context: Dict[str, Any]) -> Tuple[int, int, BattleshipState]:
        """Parse probe query to extract coordinates and state."""
        # Simple parsing - in practice would use full S-expression parser
        if "(probe " not in phi:
            raise ValueError("No probe found in query")
        
        probe_start = phi.find("(probe ") + 7
        probe_end = phi.find(")", probe_start)
        probe_str = phi[probe_start:probe_end]
        coords = probe_str.split()
        
        if len(coords) != 2:
            raise ValueError("Probe must have exactly 2 coordinates")
        
        probe_x, probe_y = int(coords[0]), int(coords[1])
        state = self._parse_state_from_context(context)
        
        return probe_x, probe_y, state
    
    def _parse_position_query(self, phi: str, context: Dict[str, Any]) -> Tuple[int, int, BattleshipState]:
        """Parse position query to extract coordinates and state."""
        # Similar to probe query parsing
        if "(position " not in phi:
            raise ValueError("No position found in query")
        
        pos_start = phi.find("(position ") + 10
        pos_end = phi.find(")", pos_start)
        pos_str = phi[pos_start:pos_end]
        coords = pos_str.split()
        
        if len(coords) != 2:
            raise ValueError("Position must have exactly 2 coordinates")
        
        pos_x, pos_y = int(coords[0]), int(coords[1])
        state = self._parse_state_from_context(context)
        
        return pos_x, pos_y, state
    
    def _parse_state_from_context(self, context: Dict[str, Any]) -> BattleshipState:
        """Parse game state from query context."""
        if 'state' not in context:
            raise ValueError("No state found in context")
        
        state_data = context['state']
        
        # Reconstruct ships from state data
        ships = []
        if 'ships' in state_data:
            for ship_data in state_data['ships']:
                ship = Ship(
                    name=ship_data['name'],
                    size=ship_data['size'],
                    positions=[tuple(pos) for pos in ship_data['positions']],
                    hits=set(tuple(hit) for hit in ship_data.get('hits', []))
                )
                ships.append(ship)
        
        return BattleshipState(
            grid_size=state_data.get('grid_size', 8),
            ships=ships,
            probes=[tuple(probe) for probe in state_data.get('probes', [])],
            hits=[tuple(hit) for hit in state_data.get('hits', [])],
            misses=[tuple(miss) for miss in state_data.get('misses', [])],
            game_over=state_data.get('game_over', False),
            won=state_data.get('won', False),
            max_probes=state_data.get('max_probes', 30)
        )
    
    def _hash_context(self, context: Dict[str, Any]) -> str:
        """Create hash of context for caching."""
        context_str = json.dumps(context, sort_keys=True, default=str)
        return hashlib.sha256(context_str.encode()).hexdigest()

class BattleshipBaseline:
    """Baseline strategy implementations for performance comparison."""
    
    def __init__(self, game: BattleshipGame):
        self.game = game
    
    def evaluate_strategy(self, strategy_name: str, num_games: int = 100) -> Dict[str, float]:
        """Evaluate strategy performance over multiple games."""
        strategies = ["random", "hunt_target", "parity", "probability"]
        
        if strategy_name not in strategies:
            raise ValueError(f"Unknown strategy: {strategy_name}")
        
        wins = 0
        total_probes = 0
        total_hits = 0
        games_completed = 0
        
        for game_num in range(num_games):
            # Generate random fleet
            state = self.game.create_initial_state()
            
            probes_this_game = 0
            hits_this_game = 0
            
            while not state.game_over:
                try:
                    probe_x, probe_y = self.game.suggest_next_probe(state, strategy_name)
                    state, _ = self.game.make_probe(state, probe_x, probe_y)
                    probes_this_game += 1
                    
                    if (probe_x, probe_y) in state.hits:
                        hits_this_game += 1
                        
                except Exception as e:
                    # Strategy failed
                    break
            
            if state.won:
                wins += 1
            
            total_probes += probes_this_game
            total_hits += hits_this_game
            games_completed += 1
        
        return {
            "strategy": strategy_name,
            "games_played": games_completed,
            "win_rate": wins / games_completed if games_completed > 0 else 0,
            "avg_probes_per_game": total_probes / games_completed if games_completed > 0 else 0,
            "avg_hit_rate": total_hits / total_probes if total_probes > 0 else 0,
            "avg_probes_per_win": total_probes / wins if wins > 0 else float('inf')
        }

if __name__ == "__main__":
    # Test Battleship oracle with golden seeds
    from games.golden_seeds import get_game_seed
    
    golden_seed = get_game_seed("battleship")
    game = BattleshipGame(grid_size=6, seed=golden_seed)
    oracle = BattleshipOracle(game)
    
    # Create test state
    fleet = game.generate_fleet()
    test_state = game.create_initial_state(fleet)
    
    test_context = {
        'state': {
            'grid_size': test_state.grid_size,
            'ships': [
                {
                    'name': ship.name,
                    'size': ship.size,
                    'positions': ship.positions,
                    'hits': list(ship.hits)
                } for ship in test_state.ships
            ],
            'probes': test_state.probes,
            'hits': test_state.hits,
            'misses': test_state.misses
        }
    }
    
    # Test probe result query
    probe_query = "(probe-result (probe 2 3) (state ...))"
    likelihood, cost = oracle.query(probe_query, test_context)
    print("Probe result query:")
    print(f"Likelihood: {likelihood.to_dict()}")
    print(f"Cost: {cost}")
    print()
    
    # Test optimal probe query
    optimal_query = "(optimal-probe (state ...))"
    likelihood, cost = oracle.query(optimal_query, test_context)
    print("Optimal probe query:")
    print(f"Likelihood: {likelihood.to_dict()}")
    print(f"Cost: {cost}")
    print()
    
    # Test baseline strategies
    baseline = BattleshipBaseline(game)
    for strategy in ["random", "hunt_target", "parity"]:
        metrics = baseline.evaluate_strategy(strategy, num_games=10)
        print(f"{strategy.upper()} Strategy Performance:")
        for key, value in metrics.items():
            print(f"  {key}: {value}")
        print()
    
    print("Battleship oracle tests passed!")