"""
Mini-ARC Live Demo Integration Module
Bridges the demo controller with the actual Mini-ARC solver system
"""

import json
import asyncio
import time
from typing import Dict, List, Any, Optional, Callable
from dataclasses import dataclass
from enum import Enum
import logging

# Demo-specific imports (would be actual Mini-ARC imports in production)
# from arc_solver import ARCSolver, SolutionResult
# from crm_system import CRMProcessor, ConservativeMode


class DemoMode(Enum):
    LIVE = "live"
    REPLAY = "replay"
    HYBRID = "hybrid"


class PuzzleCategory(Enum):
    RELATIONAL = "relational"
    SIZE_OOD = "size-ood" 
    DECOY = "decoy"


@dataclass
class DemoSettings:
    """Conservative settings optimized for live demonstrations"""
    expand_capability: int = 2
    extractive_only: bool = True
    max_iterations: int = 3
    timeout_seconds: int = 30
    safety_checks: bool = True
    verbose_logging: bool = True
    auto_fallback: bool = True
    first_10_minutes_override: bool = True


@dataclass
class PuzzleResult:
    """Result from puzzle solving attempt"""
    success: bool
    solution: Optional[List[List[int]]]
    steps: List[str]
    processing_time: float
    confidence: float
    explanation: str
    failure_reason: Optional[str] = None


class LiveDemoIntegrator:
    """
    Integrates the demo controller with the actual Mini-ARC solver
    Handles live solving, failover, and demo-specific optimizations
    """
    
    def __init__(self, solver=None, crm_processor=None):
        self.solver = solver  # Would be actual ARCSolver instance
        self.crm_processor = crm_processor  # Would be actual CRMProcessor
        self.settings = DemoSettings()
        self.demo_start_time = None
        self.current_mode = DemoMode.LIVE
        self.callbacks: Dict[str, Callable] = {}
        
        # Load puzzle definitions
        self.puzzles = self._load_puzzle_definitions()
        
        # Setup logging for demo
        self.logger = logging.getLogger("mini_arc_demo")
        self.logger.setLevel(logging.INFO)
        
    def _load_puzzle_definitions(self) -> Dict[str, Any]:
        """Load puzzle definitions for all categories"""
        puzzles = {}
        for category in ['relational', 'size-ood', 'decoy']:
            try:
                with open(f'demo/puzzles/{category}.json', 'r') as f:
                    puzzles[category] = json.load(f)
            except FileNotFoundError:
                self.logger.warning(f"Puzzle file for {category} not found")
                puzzles[category] = {"puzzles": []}
        return puzzles
    
    def start_demo(self) -> None:
        """Initialize demo session with conservative settings"""
        self.demo_start_time = time.time()
        self.current_mode = DemoMode.LIVE
        
        # Apply first 10 minutes override if enabled
        if self.settings.first_10_minutes_override:
            self._apply_conservative_override()
            
        self.logger.info("Demo started with conservative CRM settings")
        self._notify_callback('demo_started', {'mode': self.current_mode})
    
    def _apply_conservative_override(self) -> None:
        """Apply extra conservative settings for demo opening"""
        self.settings.expand_capability = 1
        self.settings.max_iterations = 2
        self.settings.timeout_seconds = 15
        self.logger.info("Applied first-10-minutes conservative override")
    
    def _check_time_override(self) -> None:
        """Check if we should disable the 10-minute override"""
        if (self.demo_start_time and 
            time.time() - self.demo_start_time > 600 and  # 10 minutes
            self.settings.first_10_minutes_override):
            
            # Restore normal conservative settings
            self.settings.expand_capability = 2
            self.settings.max_iterations = 3
            self.settings.timeout_seconds = 30
            self.settings.first_10_minutes_override = False
            
            self.logger.info("Restored normal conservative settings after 10 minutes")
            self._notify_callback('settings_updated', self.settings.__dict__)
    
    async def solve_puzzle(self, category: str, puzzle_id: str) -> PuzzleResult:
        """
        Solve a puzzle with demo-optimized settings
        Includes automatic failover to replay mode if live solving fails
        """
        self._check_time_override()
        
        puzzle = self._get_puzzle(category, puzzle_id)
        if not puzzle:
            return PuzzleResult(
                success=False,
                solution=None,
                steps=["Puzzle not found"],
                processing_time=0.0,
                confidence=0.0,
                explanation="Puzzle definition not available",
                failure_reason="missing_puzzle"
            )
        
        self.logger.info(f"Starting {category} puzzle: {puzzle_id}")
        self._notify_callback('puzzle_started', {
            'category': category,
            'puzzle_id': puzzle_id,
            'mode': self.current_mode
        })
        
        if self.current_mode == DemoMode.LIVE:
            try:
                result = await self._solve_live(puzzle)
                
                # Check if result quality is sufficient for demo
                if result.success and result.confidence > 0.8:
                    return result
                else:
                    self.logger.warning("Live solving result quality insufficient")
                    return await self._failover_to_replay(category, puzzle_id)
                    
            except Exception as e:
                self.logger.error(f"Live solving failed: {e}")
                return await self._failover_to_replay(category, puzzle_id)
        
        elif self.current_mode == DemoMode.REPLAY:
            return await self._solve_replay(category, puzzle_id)
    
    async def _solve_live(self, puzzle: Dict) -> PuzzleResult:
        """Solve puzzle using live Mini-ARC system"""
        start_time = time.time()
        steps = []
        
        # Mock implementation - would use actual solver
        if self.solver is None:
            # Simulate live solving for demo purposes
            steps = await self._simulate_live_solving(puzzle)
            processing_time = time.time() - start_time
            
            # Simulate occasional failure for demo realism
            import random
            if random.random() < 0.1:  # 10% failure rate
                raise Exception("Simulated live solving failure")
            
            return PuzzleResult(
                success=True,
                solution=puzzle.get('test', {}).get('output'),
                steps=steps,
                processing_time=processing_time,
                confidence=0.9,
                explanation=f"Live solving: {puzzle.get('rule', 'Pattern identified')}"
            )
        
        # Actual solver integration would go here
        # result = await self.solver.solve(
        #     puzzle['test']['input'],
        #     training_examples=puzzle['training'],
        #     conservative_mode=True,
        #     expand_capability=self.settings.expand_capability,
        #     timeout=self.settings.timeout_seconds
        # )
        
        return PuzzleResult(
            success=False,
            solution=None,
            steps=["Solver not available in demo mode"],
            processing_time=0.0,
            confidence=0.0,
            explanation="Integration placeholder",
            failure_reason="no_solver"
        )
    
    async def _simulate_live_solving(self, puzzle: Dict) -> List[str]:
        """Simulate live solving steps for demo purposes"""
        steps = [
            "Initializing conservative CRM mode...",
            "Loading puzzle configuration...",
            "Analyzing input pattern structure...",
            "Generating limited hypotheses (expand-cap=2)...",
            "Testing pattern transformations...",
            "Validating solution against training examples...",
            "Applying safety checks...",
            "Solution validated!"
        ]
        
        # Simulate progressive solving with realistic delays
        result_steps = []
        for step in steps:
            await asyncio.sleep(1.5 + (len(step) * 0.02))  # Realistic timing
            result_steps.append(step)
            self._notify_callback('solving_step', {'step': step})
            
        return result_steps
    
    async def _failover_to_replay(self, category: str, puzzle_id: str) -> PuzzleResult:
        """Failover to pre-recorded replay mode"""
        self.logger.warning(f"Initiating failover for {category}:{puzzle_id}")
        self.current_mode = DemoMode.REPLAY
        
        self._notify_callback('failover_triggered', {
            'category': category,
            'puzzle_id': puzzle_id,
            'reason': 'live_solving_failed'
        })
        
        return await self._solve_replay(category, puzzle_id)
    
    async def _solve_replay(self, category: str, puzzle_id: str) -> PuzzleResult:
        """Execute pre-recorded replay"""
        puzzle_data = self.puzzles.get(category, {})
        replays = puzzle_data.get('backup_replays', {})
        replay_key = puzzle_id.split('_')[-1]  # Extract ID number
        
        if replay_key not in replays:
            return PuzzleResult(
                success=False,
                solution=None,
                steps=["Replay not available"],
                processing_time=0.0,
                confidence=0.0,
                explanation="No backup replay found",
                failure_reason="missing_replay"
            )
        
        replay = replays[replay_key]
        start_time = time.time()
        
        # Execute replay steps with original timings
        for i, (step, timing) in enumerate(zip(replay['steps'], replay['timings'])):
            await asyncio.sleep(timing / 1000.0)  # Convert ms to seconds
            self._notify_callback('solving_step', {'step': step, 'replay': True})
        
        processing_time = time.time() - start_time
        
        # Get the actual puzzle solution
        puzzle = self._get_puzzle(category, puzzle_id)
        solution = puzzle.get('test', {}).get('output') if puzzle else None
        
        return PuzzleResult(
            success=True,
            solution=solution,
            steps=replay['steps'],
            processing_time=processing_time,
            confidence=1.0,  # Replays are always "confident"
            explanation=f"Replay mode: {puzzle.get('rule', 'Pattern identified')}"
        )
    
    def _get_puzzle(self, category: str, puzzle_id: str) -> Optional[Dict]:
        """Retrieve puzzle definition by category and ID"""
        category_data = self.puzzles.get(category)
        if not category_data:
            return None
            
        for puzzle in category_data.get('puzzles', []):
            if puzzle.get('id') == puzzle_id:
                return puzzle
        
        return None
    
    def emergency_failover(self) -> None:
        """Emergency switch to replay mode"""
        self.logger.warning("Emergency failover triggered")
        self.current_mode = DemoMode.REPLAY
        self._notify_callback('emergency_failover', {'timestamp': time.time()})
    
    def switch_mode(self, mode: DemoMode) -> bool:
        """Manually switch between live and replay modes"""
        if mode == self.current_mode:
            return True
            
        try:
            self.current_mode = mode
            self.logger.info(f"Switched to {mode.value} mode")
            self._notify_callback('mode_switched', {'mode': mode.value})
            return True
        except Exception as e:
            self.logger.error(f"Mode switch failed: {e}")
            return False
    
    def register_callback(self, event: str, callback: Callable) -> None:
        """Register callback for demo events"""
        self.callbacks[event] = callback
    
    def _notify_callback(self, event: str, data: Any) -> None:
        """Notify registered callbacks of demo events"""
        if event in self.callbacks:
            try:
                self.callbacks[event](data)
            except Exception as e:
                self.logger.error(f"Callback error for {event}: {e}")
    
    def get_demo_statistics(self) -> Dict[str, Any]:
        """Get demo session statistics"""
        return {
            'demo_duration': time.time() - self.demo_start_time if self.demo_start_time else 0,
            'current_mode': self.current_mode.value,
            'settings': self.settings.__dict__,
            'puzzle_categories_loaded': len(self.puzzles),
            'total_puzzles_available': sum(
                len(cat_data.get('puzzles', [])) 
                for cat_data in self.puzzles.values()
            )
        }


# Flask/FastAPI endpoint example for web interface integration
def create_demo_api(integrator: LiveDemoIntegrator):
    """
    Example API endpoints for web interface integration
    Would be integrated with Flask, FastAPI, or similar web framework
    """
    
    async def start_demo_endpoint():
        integrator.start_demo()
        return {"status": "started", "mode": integrator.current_mode.value}
    
    async def solve_puzzle_endpoint(category: str, puzzle_id: str):
        result = await integrator.solve_puzzle(category, puzzle_id)
        return {
            "success": result.success,
            "solution": result.solution,
            "steps": result.steps,
            "processing_time": result.processing_time,
            "confidence": result.confidence,
            "explanation": result.explanation,
            "mode": integrator.current_mode.value
        }
    
    async def emergency_failover_endpoint():
        integrator.emergency_failover()
        return {"status": "failover_activated", "mode": "replay"}
    
    async def switch_mode_endpoint(mode: str):
        success = integrator.switch_mode(DemoMode(mode))
        return {"status": "success" if success else "failed", "mode": mode}
    
    async def get_statistics_endpoint():
        return integrator.get_demo_statistics()
    
    return {
        'start_demo': start_demo_endpoint,
        'solve_puzzle': solve_puzzle_endpoint,
        'emergency_failover': emergency_failover_endpoint,
        'switch_mode': switch_mode_endpoint,
        'get_statistics': get_statistics_endpoint
    }


# Example usage
if __name__ == "__main__":
    # Initialize demo integrator
    integrator = LiveDemoIntegrator()
    
    # Register callbacks for demo events
    integrator.register_callback('demo_started', lambda data: print(f"Demo started: {data}"))
    integrator.register_callback('solving_step', lambda data: print(f"Step: {data['step']}"))
    integrator.register_callback('failover_triggered', lambda data: print(f"Failover: {data}"))
    
    # Example demo session
    async def run_demo():
        integrator.start_demo()
        
        # Solve puzzles from each category
        categories = [
            ('relational', 'rel_001'),
            ('size-ood', 'size_001'), 
            ('decoy', 'decoy_001')
        ]
        
        for category, puzzle_id in categories:
            print(f"\n=== {category.upper()} CATEGORY ===")
            result = await integrator.solve_puzzle(category, puzzle_id)
            
            print(f"Success: {result.success}")
            print(f"Time: {result.processing_time:.2f}s")
            print(f"Confidence: {result.confidence:.2f}")
            print(f"Steps: {len(result.steps)}")
            
            if not result.success:
                print(f"Failure reason: {result.failure_reason}")
        
        # Get final statistics
        stats = integrator.get_demo_statistics()
        print(f"\n=== DEMO STATISTICS ===")
        print(f"Duration: {stats['demo_duration']:.1f}s")
        print(f"Final mode: {stats['current_mode']}")
        print(f"Puzzles available: {stats['total_puzzles_available']}")
    
    # Run the example (would need asyncio.run(run_demo()) in real usage)
    print("Mini-ARC Demo Integration Module loaded")
    print("Use asyncio.run(run_demo()) to test the demo flow")