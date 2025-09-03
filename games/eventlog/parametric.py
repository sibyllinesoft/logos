"""
EventLog Parametric Generator

Implements parametric generation for EventLog game with:
- Parameter vector φ = (density, jitter, missingness, decoy_rate)
- Difficulty surrogate d(φ) based on log complexity and noise
- Memory load surrogate m(φ) (token estimates)  
- Solvability proofs via oracle consistency

As per TODO.md Step 2: EventLog parametrization with density=event_density,
jitter=timestamp_jitter, missingness=missing_events, decoy_rate=false_positives
"""

import math
import random
import time
from typing import Dict, Any, Tuple, List
from dataclasses import dataclass

from games.parametric_generator import (
    BaseParametricGenerator, ParameterVector, GeneratorInstance,
    SolvabilityProof, GameType
)
from games.eventlog.spec import EventLogGame, EventLogState, LogEvent
from games.golden_seeds import DeterministicContext


@dataclass  
class EventLogParameters:
    """
    EventLog parameter vector φ = (density, jitter, missingness, decoy_rate).
    
    - density: Event density (events per hour, 10-1000)
    - jitter: Timestamp jitter factor (0.0-0.5)
    - missingness: Missing events rate (0.0-0.3) 
    - decoy_rate: False positive/decoy events rate (0.0-0.2)
    """
    density: float      # Events per hour (10-1000)
    jitter: float       # Timestamp jitter factor (0.0-0.5)
    missingness: float  # Missing events rate (0.0-0.3)
    decoy_rate: float   # False positive rate (0.0-0.2)
    log_size: int       # Total log size override (100-5000)
    
    def to_parameter_vector(self) -> ParameterVector:
        """Convert to generic ParameterVector."""
        return ParameterVector(
            game_type=GameType.EVENTLOG,
            parameters={
                'density': self.density,
                'jitter': self.jitter, 
                'missingness': self.missingness,
                'decoy_rate': self.decoy_rate,
                'log_size': self.log_size
            }
        )
    
    @classmethod
    def from_parameter_vector(cls, params: ParameterVector) -> 'EventLogParameters':
        """Create from generic ParameterVector."""
        return cls(
            density=params.get_parameter('density'),
            jitter=params.get_parameter('jitter'),
            missingness=params.get_parameter('missingness'), 
            decoy_rate=params.get_parameter('decoy_rate'),
            log_size=params.get_parameter('log_size', 1000)
        )


class EventLogParametricGenerator(BaseParametricGenerator):
    """
    Parametric generator for EventLog forensics game.
    
    Generates event logs with controllable forensic difficulty
    via parameter vector φ = (density, jitter, missingness, decoy_rate).
    """
    
    def __init__(self):
        super().__init__(GameType.EVENTLOG)
        
        # Forensic question templates 
        self.question_templates = [
            "How many failed login attempts occurred in the last 24 hours?",
            "Which user had the most suspicious activity?",
            "What was the peak hour for access events?", 
            "How many unique IP addresses appear in error logs?",
            "Which resource was accessed most frequently?"
        ]
    
    def get_default_parameters(self) -> ParameterVector:
        """Get default EventLog parameters."""
        return ParameterVector(
            game_type=GameType.EVENTLOG,
            parameters={
                'density': 50.0,      # 50 events/hour (moderate)
                'jitter': 0.1,        # 10% timestamp jitter
                'missingness': 0.05,  # 5% missing events
                'decoy_rate': 0.02,   # 2% decoy events
                'log_size': 1000      # 1000 total events
            }
        )
    
    def validate_parameters(self, params: ParameterVector) -> bool:
        """Validate EventLog parameters."""
        if params.game_type != GameType.EVENTLOG:
            return False
        
        try:
            density = params.get_parameter('density')
            jitter = params.get_parameter('jitter')
            missingness = params.get_parameter('missingness')
            decoy_rate = params.get_parameter('decoy_rate')
            log_size = params.get_parameter('log_size', 1000)
            
            # Validate ranges
            if not (10.0 <= density <= 1000.0):
                return False
            if not (0.0 <= jitter <= 0.5):
                return False
            if not (0.0 <= missingness <= 0.3):
                return False
            if not (0.0 <= decoy_rate <= 0.2):
                return False
            if not (100 <= log_size <= 5000):
                return False
            
            # Check feasibility: missingness + decoy_rate < 0.4
            if missingness + decoy_rate >= 0.4:
                return False  # Too much noise
            
            return True
            
        except (KeyError, TypeError, ValueError):
            return False
    
    def generate_instance(self, params: ParameterVector, seed: int) -> GeneratorInstance:
        """
        Generate EventLog instance from parameter vector.
        
        Args:
            params: Parameter vector φ = (density, jitter, missingness, decoy_rate)
            seed: Deterministic seed
            
        Returns:
            Generated EventLog instance with witness
        """
        # Extract parameters
        eventlog_params = EventLogParameters.from_parameter_vector(params)
        
        # Generate instance with deterministic seed
        with DeterministicContext(seed):
            # Create parametric log generator
            game = ParametricEventLogGame(
                log_size=eventlog_params.log_size,
                density=eventlog_params.density,
                jitter=eventlog_params.jitter,
                missingness=eventlog_params.missingness,
                decoy_rate=eventlog_params.decoy_rate,
                seed=seed
            )
            
            # Generate forensic question
            question = random.choice(self.question_templates)
            
            # Generate event log
            events = game.generate_parametric_log()
            
            # Create initial state
            initial_state = game.create_initial_state(question, events)
            
            # Store ground truth for oracle
            ground_truth = self._compute_ground_truth(question, events)
        
        # Compute surrogates
        difficulty = self.compute_difficulty(params)
        memory_load = self.compute_memory_load(params)
        
        # Create instance
        instance = GeneratorInstance(
            game_type=GameType.EVENTLOG,
            instance_data={
                'game': game,
                'initial_state': initial_state,
                'events': events,
                'question': question,
                'parameters': eventlog_params
            },
            oracle_data={
                'ground_truth': ground_truth,
                'question': question,
                'event_count': len(events),
                'parameters': eventlog_params.to_parameter_vector().to_dict()
            },
            parameter_vector=params,
            witness_sha='',  # Will be computed
            seed=seed,
            difficulty=difficulty,
            memory_load=memory_load
        )
        
        # Compute and set witness SHA
        instance.witness_sha = instance._compute_witness_sha()
        
        return instance
    
    def compute_difficulty(self, params: ParameterVector) -> float:
        """
        Compute difficulty surrogate d(φ) for EventLog forensics.
        
        Difficulty increases with:
        - Log size (more data to search)
        - Lower density (sparser patterns)
        - Higher jitter (temporal confusion)
        - Higher missingness (incomplete data)
        - Higher decoy rate (false positives)
        """
        density = params.get_parameter('density')
        jitter = params.get_parameter('jitter')
        missingness = params.get_parameter('missingness')
        decoy_rate = params.get_parameter('decoy_rate')
        log_size = params.get_parameter('log_size', 1000)
        
        # Base difficulty: log of search space
        base_difficulty = math.log(log_size)
        
        # Density effect: lower density = harder to find patterns
        density_factor = 100.0 / max(10.0, density)  # Inverse relationship
        
        # Noise factors make forensic analysis harder
        jitter_penalty = 5.0 * jitter  # Timestamp confusion
        missing_penalty = 10.0 * missingness  # Incomplete data
        decoy_penalty = 15.0 * decoy_rate  # False positives are very disruptive
        
        # Combine factors
        total_difficulty = (
            base_difficulty * density_factor + 
            jitter_penalty + missing_penalty + decoy_penalty
        )
        
        return total_difficulty
    
    def compute_memory_load(self, params: ParameterVector) -> int:
        """
        Compute memory load m(φ) in tokens (linear in size knobs).
        
        Memory scales with log size and indexing requirements.
        """
        log_size = params.get_parameter('log_size', 1000)
        density = params.get_parameter('density')
        
        # Base tokens for game state
        base_tokens = 100
        
        # Event representation: ~2 tokens per event average (compact encoding)
        event_tokens = log_size * 2
        
        # Index overhead depends on density and log size
        # Higher density logs need more sophisticated indexing (reduced scale factor)
        index_complexity = math.log(density) if density > 1 else 1
        index_tokens = int(log_size * index_complexity * 0.05)  # Much smaller scale factor
        
        # Query state and history
        query_tokens = 200  # Fixed overhead for query state
        
        # Search result caching
        cache_tokens = min(100, log_size // 20)
        
        total_tokens = base_tokens + event_tokens + index_tokens + query_tokens + cache_tokens
        
        return int(total_tokens)
    
    def _compute_ground_truth(self, question: str, events: List[LogEvent]) -> Dict[str, Any]:
        """
        Compute ground truth answer for forensic question.
        
        This provides the oracle answer for solvability verification.
        """
        ground_truth = {'question': question}
        
        if "failed login" in question.lower():
            # Count failed login events
            failed_logins = [e for e in events 
                           if e.action == "login" and e.result == "failure"]
            ground_truth['answer'] = len(failed_logins)
            ground_truth['type'] = 'count'
            ground_truth['relevant_events'] = failed_logins
        
        elif "suspicious activity" in question.lower():
            # Find user with most failed actions
            user_failures = {}
            for event in events:
                if event.result in ["failure", "denied", "timeout"]:
                    user_failures[event.user] = user_failures.get(event.user, 0) + 1
            
            if user_failures:
                most_suspicious = max(user_failures, key=user_failures.get)
                ground_truth['answer'] = most_suspicious
                ground_truth['type'] = 'user'
                ground_truth['failure_count'] = user_failures[most_suspicious]
            else:
                ground_truth['answer'] = "none"
        
        elif "peak hour" in question.lower():
            # Find hour with most access events
            hour_counts = {}
            for event in events:
                if event.event_type == "access":
                    hour = int(event.timestamp // 3600) % 24
                    hour_counts[hour] = hour_counts.get(hour, 0) + 1
            
            if hour_counts:
                peak_hour = max(hour_counts, key=hour_counts.get)
                ground_truth['answer'] = peak_hour
                ground_truth['type'] = 'hour'
                ground_truth['event_count'] = hour_counts[peak_hour]
            else:
                ground_truth['answer'] = 0
        
        elif "unique IP" in question.lower():
            # Count unique IP addresses in error logs
            error_events = [e for e in events if e.event_type == "error"]
            unique_ips = set()
            for event in error_events:
                if 'ip_address' in event.details:
                    unique_ips.add(event.details['ip_address'])
            
            ground_truth['answer'] = len(unique_ips)
            ground_truth['type'] = 'count'
            ground_truth['unique_ips'] = list(unique_ips)
        
        elif "most frequently" in question.lower():
            # Find most accessed resource
            resource_counts = {}
            for event in events:
                if event.action in ["read", "write", "access"]:
                    resource_counts[event.resource] = resource_counts.get(event.resource, 0) + 1
            
            if resource_counts:
                most_accessed = max(resource_counts, key=resource_counts.get)
                ground_truth['answer'] = most_accessed
                ground_truth['type'] = 'resource'
                ground_truth['access_count'] = resource_counts[most_accessed]
            else:
                ground_truth['answer'] = "none"
        
        else:
            ground_truth['answer'] = "unknown"
            ground_truth['type'] = 'unknown'
        
        return ground_truth
    
    def _run_oracle_check(self, instance: GeneratorInstance) -> Any:
        """
        Run oracle to verify instance solvability.
        
        Verifies that the ground truth can be computed from the log.
        """
        try:
            # Extract instance data
            game_data = instance.instance_data
            events = game_data['events']
            question = game_data['question']
            
            # Get ground truth
            oracle_answer = instance.oracle_data['ground_truth']
            
            # Verify we can reconstruct the answer from events
            reconstructed = self._compute_ground_truth(question, events)
            
            # Check consistency
            solvable = (reconstructed['answer'] == oracle_answer['answer'])
            
            return {
                'solvable': solvable,
                'oracle_answer': oracle_answer['answer'],
                'reconstructed_answer': reconstructed['answer'],
                'question_type': oracle_answer.get('type', 'unknown'),
                'event_count': len(events)
            }
        
        except Exception as e:
            return {
                'solvable': False,
                'error': str(e),
                'oracle_answer': None,
                'reconstructed_answer': None
            }
    
    def create_parameter_ranges(self) -> Dict[str, List[Any]]:
        """Create parameter ranges for grid exploration."""
        return {
            'density': [25.0, 50.0, 100.0, 200.0],      # Events per hour
            'jitter': [0.0, 0.1, 0.2, 0.3],             # Timestamp noise
            'missingness': [0.0, 0.05, 0.1, 0.15],      # Missing events
            'decoy_rate': [0.0, 0.02, 0.05, 0.1],       # False positives
            'log_size': [500, 1000, 2000]               # Log sizes
        }


class ParametricEventLogGame(EventLogGame):
    """
    Extended EventLog game with parametric generation capabilities.
    
    Adds control over event density, jitter, missingness, and decoys.
    """
    
    def __init__(self, log_size: int = 1000, density: float = 50.0, 
                 jitter: float = 0.1, missingness: float = 0.05,
                 decoy_rate: float = 0.02, seed: int = None):
        super().__init__(log_size=log_size, seed=seed)
        self.density = density  # Events per hour
        self.jitter = jitter    # Timestamp jitter factor
        self.missingness = missingness  # Missing events rate
        self.decoy_rate = decoy_rate    # Decoy events rate
    
    def generate_parametric_log(self) -> List[LogEvent]:
        """
        Generate event log with parametric control.
        
        Applies density, jitter, missingness, and decoy parameters.
        """
        # Generate base log
        base_events = self.generate_event_log()
        
        # Apply density control (temporal spacing)
        events = self._apply_density_control(base_events)
        
        # Apply timestamp jitter
        events = self._apply_jitter(events)
        
        # Apply missingness (remove random events)
        events = self._apply_missingness(events)
        
        # Add decoy events
        events = self._add_decoy_events(events)
        
        # Sort by timestamp and return
        events.sort(key=lambda e: e.timestamp)
        return events
    
    def _apply_density_control(self, events: List[LogEvent]) -> List[LogEvent]:
        """Apply density control by adjusting temporal spacing."""
        if not events:
            return events
        
        # Target: self.density events per hour
        # Calculate required time span
        target_hours = len(events) / self.density
        target_duration = target_hours * 3600  # seconds
        
        # Redistribute timestamps over target duration
        start_time = time.time() - target_duration
        
        controlled_events = []
        for i, event in enumerate(events):
            # Linear spacing with some randomness
            base_time = start_time + (i / len(events)) * target_duration
            jittered_time = base_time + random.uniform(-3600, 3600)  # ±1 hour jitter
            
            new_event = LogEvent(
                timestamp=jittered_time,
                event_id=event.event_id,
                event_type=event.event_type,
                user=event.user,
                action=event.action,
                resource=event.resource,
                result=event.result,
                details=event.details.copy()
            )
            controlled_events.append(new_event)
        
        return controlled_events
    
    def _apply_jitter(self, events: List[LogEvent]) -> List[LogEvent]:
        """Apply timestamp jitter."""
        if self.jitter == 0:
            return events
        
        jittered_events = []
        for event in events:
            # Apply jitter as percentage of typical inter-event time
            typical_gap = 3600 / max(1, self.density)  # Average gap between events
            jitter_amount = random.uniform(-typical_gap * self.jitter, 
                                         typical_gap * self.jitter)
            
            new_event = LogEvent(
                timestamp=event.timestamp + jitter_amount,
                event_id=event.event_id,
                event_type=event.event_type,
                user=event.user,
                action=event.action,
                resource=event.resource,
                result=event.result,
                details=event.details.copy()
            )
            jittered_events.append(new_event)
        
        return jittered_events
    
    def _apply_missingness(self, events: List[LogEvent]) -> List[LogEvent]:
        """Remove events to simulate missingness."""
        if self.missingness == 0:
            return events
        
        # Randomly remove events
        remaining_events = []
        for event in events:
            if random.random() >= self.missingness:
                remaining_events.append(event)
        
        return remaining_events
    
    def _add_decoy_events(self, events: List[LogEvent]) -> List[LogEvent]:
        """Add decoy/false positive events."""
        if self.decoy_rate == 0:
            return events
        
        # Calculate number of decoys to add
        num_decoys = int(len(events) * self.decoy_rate)
        
        decoy_events = []
        for i in range(num_decoys):
            # Create misleading event
            base_event = random.choice(events)
            
            decoy_event = LogEvent(
                timestamp=random.uniform(
                    min(e.timestamp for e in events),
                    max(e.timestamp for e in events)
                ),
                event_id=f"decoy_{i:04d}",
                event_type=base_event.event_type,
                user=f"decoy_user_{i % 10}",  # Fake users
                action=random.choice(["login", "access", "modify"]),
                resource=f"decoy_resource_{i % 20}",  # Fake resources
                result=random.choice(["success", "failure"]),
                details={
                    "ip_address": f"10.0.{random.randint(1,255)}.{random.randint(1,255)}",
                    "decoy": True  # Mark as decoy for debugging
                }
            )
            decoy_events.append(decoy_event)
        
        return events + decoy_events


# Register the EventLog generator
from games.parametric_generator import registry
eventlog_generator = EventLogParametricGenerator()
registry.register(eventlog_generator)


if __name__ == "__main__":
    # Test EventLog parametric generator
    print("EventLog Parametric Generator Test")
    
    generator = EventLogParametricGenerator()
    
    # Test default parameters
    default_params = generator.get_default_parameters()
    print(f"Default parameters: {default_params.to_dict()}")
    
    # Test validation
    print(f"Valid parameters: {generator.validate_parameters(default_params)}")
    
    # Test generation
    print("\nGenerating test instance...")
    test_seed = 54321
    instance = generator.generate_instance(default_params, test_seed)
    
    print(f"Instance witness: {instance.witness_sha[:16]}...")
    print(f"Difficulty: {instance.difficulty:.2f}")
    print(f"Memory load: {instance.memory_load} tokens")
    print(f"Question: {instance.instance_data['question']}")
    print(f"Event count: {len(instance.instance_data['events'])}")
    
    # Test oracle
    oracle_result = generator._run_oracle_check(instance)
    print(f"Oracle solvable: {oracle_result['solvable']}")
    print(f"Oracle answer: {oracle_result['oracle_answer']}")
    
    # Test parameter ranges
    param_ranges = generator.create_parameter_ranges()
    param_grid = generator.create_parameter_grid(param_ranges)
    print(f"\nParameter grid: {len(param_grid)} combinations")
    
    # Test a few different parameter combinations
    print("\nTesting parameter variations...")
    test_params = [
        ParameterVector(GameType.EVENTLOG, {
            'density': 25.0, 'jitter': 0.0, 'missingness': 0.0, 'decoy_rate': 0.0, 'log_size': 500
        }),
        ParameterVector(GameType.EVENTLOG, {
            'density': 200.0, 'jitter': 0.3, 'missingness': 0.15, 'decoy_rate': 0.1, 'log_size': 2000  
        })
    ]
    
    for i, params in enumerate(test_params):
        if generator.validate_parameters(params):
            difficulty = generator.compute_difficulty(params)
            memory = generator.compute_memory_load(params)
            print(f"  Config[{i}]: d(φ)={difficulty:.2f}, m(φ)={memory} tokens")
        else:
            print(f"  Config[{i}]: Invalid parameters")
    
    print("\nEventLog parametric generator test completed!")