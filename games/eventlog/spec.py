"""
Event-Log Forensics Game Specification
Constrained S-Expression Agent System

This game requires analysis of large event logs to answer forensic queries.
Players must efficiently navigate logs using indexing and querying.
Key metrics: time-to-answer and irrelevant-read ratio.
"""

import random
import time
from typing import Dict, List, Any, Tuple, Optional
from dataclasses import dataclass, field
from simulator.cost_ledger import CostVector
import hashlib
import json
from datetime import datetime, timedelta

@dataclass
class LogEvent:
    """Single event in the log."""
    timestamp: float
    event_id: str
    event_type: str
    user: str
    action: str
    resource: str
    result: str
    details: Dict[str, Any] = field(default_factory=dict)
    
    def to_sexp(self) -> str:
        """Convert event to S-expression."""
        details_sexp = ' '.join(f"({k} {v})" for k, v in self.details.items())
        return f"""(event
  (timestamp {self.timestamp})
  (id {self.event_id})
  (type {self.event_type})
  (user {self.user})
  (action {self.action})
  (resource {self.resource})
  (result {self.result})
  (details ({details_sexp})))"""

@dataclass
class EventLogState:
    """State representation for Event-Log forensics game."""
    events: List[LogEvent] = field(default_factory=list)
    indices: Dict[str, Dict[str, List[int]]] = field(default_factory=dict)
    queries_made: List[str] = field(default_factory=list)
    bytes_read: int = 0
    relevant_bytes_read: int = 0
    current_question: Optional[str] = None
    answer_found: bool = False
    time_started: float = field(default_factory=time.time)
    
    def to_sexp(self) -> str:
        """Convert state to S-expression."""
        # Only show summary for large logs
        event_count = len(self.events)
        if event_count > 10:
            events_sexp = f"(event-count {event_count})"
        else:
            events_list = ' '.join(event.to_sexp() for event in self.events[:5])
            events_sexp = f"(events ({events_list}))"
        
        indices_sexp = []
        for index_type, index_data in self.indices.items():
            index_keys = [str(key) for key in list(index_data.keys())[:5]]  # Show first 5 keys, convert to string
            indices_sexp.append(f"({index_type} ({' '.join(index_keys)}))")
        
        queries_sexp = ' '.join(f'"{q}"' for q in self.queries_made[-5:])
        
        return f"""(state
  (game event-log-forensics)
  (log-size {event_count})
  ({events_sexp})
  (indices ({' '.join(indices_sexp)}))
  (recent-queries ({queries_sexp}))
  (bytes-read {self.bytes_read})
  (relevant-bytes {self.relevant_bytes_read})
  (irrelevant-ratio {(self.bytes_read - self.relevant_bytes_read) / max(1, self.bytes_read):.3f})
  (current-question "{self.current_question or 'none'}")
  (answer-found {str(self.answer_found).lower()}))"""
    
    def get_state_hash(self) -> str:
        """Generate hash for state caching."""
        state_data = {
            'queries': self.queries_made,
            'bytes_read': self.bytes_read,
            'answer_found': self.answer_found
        }
        state_str = json.dumps(state_data, sort_keys=True)
        return hashlib.sha256(state_str.encode()).hexdigest()

class EventLogGame:
    """
    Event-Log forensics game implementation.
    
    Players analyze large event logs (>500 events) to answer questions.
    Success measured by:
    - Time to answer
    - Irrelevant data read ratio (target: <25% irrelevant reads)
    - Query efficiency (target: 20-30% reduction in queries)
    
    Cognitive operations:
    - collapse: Summarize log patterns
    - expand: Examine specific events
    - create-index: Build timestamp/content indices
    - query: Search using indices
    """
    
    def __init__(self, log_size: int = 1000, seed: Optional[int] = None):
        self.log_size = log_size
        self.event_types = ["auth", "access", "admin", "error", "audit"]
        self.users = [f"user{i:03d}" for i in range(1, 51)]  # 50 users
        self.resources = [f"resource{i:03d}" for i in range(1, 101)]  # 100 resources
        self.actions = ["login", "logout", "read", "write", "delete", "create", "update"]
        self.results = ["success", "failure", "denied", "timeout"]
        
        if seed is not None:
            random.seed(seed)
    
    def generate_event_log(self) -> List[LogEvent]:
        """Generate synthetic event log with patterns."""
        events = []
        start_time = time.time() - (24 * 3600)  # 24 hours ago
        
        for i in range(self.log_size):
            # Create timestamp with some clustering
            if random.random() < 0.3:  # 30% chance of event clusters
                timestamp_offset = random.uniform(0, 300)  # Within 5 minutes
            else:
                timestamp_offset = random.uniform(0, 3600 * 24)  # Random within day
            
            timestamp = start_time + timestamp_offset
            
            event = LogEvent(
                timestamp=timestamp,
                event_id=f"evt_{i:06d}",
                event_type=random.choice(self.event_types),
                user=random.choice(self.users),
                action=random.choice(self.actions),
                resource=random.choice(self.resources),
                result=random.choice(self.results),
                details={
                    "ip_address": f"192.168.{random.randint(1, 255)}.{random.randint(1, 255)}",
                    "session_id": f"sess_{random.randint(1000, 9999)}",
                    "bytes_transferred": random.randint(0, 10000)
                }
            )
            events.append(event)
        
        # Sort by timestamp
        events.sort(key=lambda e: e.timestamp)
        
        # Inject some specific patterns for questions
        self._inject_security_incident(events)
        self._inject_usage_patterns(events)
        
        return events
    
    def _inject_security_incident(self, events: List[LogEvent]) -> None:
        """Inject a security incident pattern."""
        # Find a suspicious user for multiple failed logins
        suspect_user = random.choice(self.users)
        incident_time = random.choice(events).timestamp
        
        # Add failed login attempts
        for i in range(5):
            failed_login = LogEvent(
                timestamp=incident_time + i * 60,  # 1 minute apart
                event_id=f"sec_{i:03d}",
                event_type="auth",
                user=suspect_user,
                action="login",
                resource="login_portal",
                result="failure",
                details={
                    "ip_address": "192.168.1.100",  # Consistent IP
                    "failure_reason": "invalid_password"
                }
            )
            events.append(failed_login)
        
        # Add successful login after failures
        success_login = LogEvent(
            timestamp=incident_time + 300,
            event_id="sec_success",
            event_type="auth",
            user=suspect_user,
            action="login",
            resource="login_portal", 
            result="success",
            details={
                "ip_address": "192.168.1.100",
                "session_id": "sess_compromised"
            }
        )
        events.append(success_login)
    
    def _inject_usage_patterns(self, events: List[LogEvent]) -> None:
        """Inject usage patterns for analysis."""
        # Heavy user activity
        heavy_user = random.choice(self.users)
        peak_time = random.choice(events).timestamp
        
        for i in range(20):
            activity_event = LogEvent(
                timestamp=peak_time + i * 30,
                event_id=f"heavy_{i:03d}",
                event_type="access",
                user=heavy_user,
                action=random.choice(["read", "write"]),
                resource=random.choice(self.resources),
                result="success",
                details={"bytes_transferred": random.randint(1000, 5000)}
            )
            events.append(activity_event)
    
    def create_initial_state(self, question: str, events: Optional[List[LogEvent]] = None) -> EventLogState:
        """Create initial game state with question."""
        if events is None:
            events = self.generate_event_log()
        
        return EventLogState(
            events=events,
            indices={},
            queries_made=[],
            bytes_read=0,
            relevant_bytes_read=0,
            current_question=question,
            answer_found=False,
            time_started=time.time()
        )
    
    def create_index(self, state: EventLogState, index_type: str, 
                    target_field: str) -> Tuple[EventLogState, CostVector]:
        """
        Create an index on the event log.
        
        Args:
            state: Current game state
            index_type: "timestamp", "content-trigram", "user", etc.
            target_field: Field to index on
            
        Returns:
            (new_state, cost_of_indexing)
        """
        new_indices = state.indices.copy()
        
        if index_type == "timestamp":
            # Create time-based index
            time_index = {}
            for i, event in enumerate(state.events):
                time_key = int(event.timestamp // 3600)  # Hour buckets
                if time_key not in time_index:
                    time_index[time_key] = []
                time_index[time_key].append(i)
            new_indices["timestamp"] = time_index
            
        elif index_type == "content-trigram":
            # Create trigram index for text search
            trigram_index = {}
            for i, event in enumerate(state.events):
                # Create trigrams from searchable text
                searchable_text = f"{event.user} {event.action} {event.resource} {event.result}"
                trigrams = self._generate_trigrams(searchable_text.lower())
                
                for trigram in trigrams:
                    if trigram not in trigram_index:
                        trigram_index[trigram] = []
                    trigram_index[trigram].append(i)
            new_indices["content-trigram"] = trigram_index
            
        elif index_type == "user":
            # Create user-based index
            user_index = {}
            for i, event in enumerate(state.events):
                user = event.user
                if user not in user_index:
                    user_index[user] = []
                user_index[user].append(i)
            new_indices["user"] = user_index
            
        else:
            raise ValueError(f"Unknown index type: {index_type}")
        
        # Cost calculation: indexing is expensive but pays off
        index_cost = len(state.events) * 0.1  # 0.1ms per event
        
        new_state = EventLogState(
            events=state.events,
            indices=new_indices,
            queries_made=state.queries_made,
            bytes_read=state.bytes_read,
            relevant_bytes_read=state.relevant_bytes_read,
            current_question=state.current_question,
            answer_found=state.answer_found,
            time_started=state.time_started
        )
        
        cost = CostVector(
            dt=index_cost,
            dflops=0.1 * len(state.events),  # Computational cost
            d_dollar=0.001 * len(state.events),  # Storage cost
            risk=0.0
        )
        
        return new_state, cost
    
    def query_log(self, state: EventLogState, query_spec: str) -> Tuple[EventLogState, List[LogEvent], CostVector]:
        """
        Query the event log using available indices.
        
        Args:
            state: Current game state
            query_spec: Query specification (e.g., "user:user001", "timestamp:>1633024800")
            
        Returns:
            (new_state, matching_events, cost_of_query)
        """
        matching_events = []
        bytes_read = 0
        relevant_bytes = 0
        
        if query_spec.startswith("user:"):
            # User-based query
            target_user = query_spec.split(":", 1)[1]
            
            if "user" in state.indices and target_user in state.indices["user"]:
                # Use index
                event_indices = state.indices["user"][target_user]
                matching_events = [state.events[i] for i in event_indices]
                bytes_read = len(event_indices) * 200  # Efficient indexed read
                relevant_bytes = bytes_read  # All reads were relevant
            else:
                # Linear scan
                for event in state.events:
                    bytes_read += 200  # Assume 200 bytes per event read
                    if event.user == target_user:
                        matching_events.append(event)
                        relevant_bytes += 200
        
        elif query_spec.startswith("timestamp:"):
            # Timestamp-based query
            time_spec = query_spec.split(":", 1)[1]
            
            if time_spec.startswith(">"):
                threshold = float(time_spec[1:])
                
                if "timestamp" in state.indices:
                    # Use time index
                    threshold_hour = int(threshold // 3600)
                    for hour_key, event_indices in state.indices["timestamp"].items():
                        if hour_key >= threshold_hour:
                            for i in event_indices:
                                event = state.events[i]
                                if event.timestamp > threshold:
                                    matching_events.append(event)
                                    relevant_bytes += 200
                                bytes_read += 200
                else:
                    # Linear scan
                    for event in state.events:
                        bytes_read += 200
                        if event.timestamp > threshold:
                            matching_events.append(event)
                            relevant_bytes += 200
        
        elif query_spec.startswith("content:"):
            # Content search
            search_term = query_spec.split(":", 1)[1].lower()
            
            if "content-trigram" in state.indices:
                # Use trigram index
                trigrams = self._generate_trigrams(search_term)
                candidate_indices = set()
                
                for trigram in trigrams:
                    if trigram in state.indices["content-trigram"]:
                        candidate_indices.update(state.indices["content-trigram"][trigram])
                
                for i in candidate_indices:
                    event = state.events[i]
                    bytes_read += 200
                    searchable_text = f"{event.user} {event.action} {event.resource} {event.result}".lower()
                    if search_term in searchable_text:
                        matching_events.append(event)
                        relevant_bytes += 200
            else:
                # Linear scan
                for event in state.events:
                    bytes_read += 200
                    searchable_text = f"{event.user} {event.action} {event.resource} {event.result}".lower()
                    if search_term in searchable_text:
                        matching_events.append(event)
                        relevant_bytes += 200
        
        else:
            raise ValueError(f"Unknown query format: {query_spec}")
        
        # Update state
        new_queries = state.queries_made + [query_spec]
        new_bytes_read = state.bytes_read + bytes_read
        new_relevant_bytes = state.relevant_bytes_read + relevant_bytes
        
        new_state = EventLogState(
            events=state.events,
            indices=state.indices,
            queries_made=new_queries,
            bytes_read=new_bytes_read,
            relevant_bytes_read=new_relevant_bytes,
            current_question=state.current_question,
            answer_found=state.answer_found,
            time_started=state.time_started
        )
        
        # Cost: higher for linear scans, lower for indexed queries
        base_cost = 10.0  # Base query cost
        scan_penalty = (bytes_read - relevant_bytes) * 0.01  # Penalty for irrelevant reads
        
        cost = CostVector(
            dt=base_cost + scan_penalty,
            dflops=bytes_read * 0.00001,  # Processing cost
            d_dollar=0.0001,  # Query cost
            risk=scan_penalty * 0.001  # Risk increases with inefficiency
        )
        
        return new_state, matching_events, cost
    
    def _generate_trigrams(self, text: str) -> List[str]:
        """Generate trigrams for text indexing."""
        if len(text) < 3:
            return [text]
        
        trigrams = []
        for i in range(len(text) - 2):
            trigram = text[i:i+3]
            if trigram.strip():  # Skip whitespace-only trigrams
                trigrams.append(trigram)
        
        return list(set(trigrams))  # Remove duplicates
    
    def submit_answer(self, state: EventLogState, answer: str) -> Tuple[EventLogState, bool, CostVector]:
        """Submit an answer to the current question."""
        # Simple answer checking - would be more sophisticated in practice
        correct = self._check_answer(state.current_question, answer, state.events)
        
        new_state = EventLogState(
            events=state.events,
            indices=state.indices,
            queries_made=state.queries_made,
            bytes_read=state.bytes_read,
            relevant_bytes_read=state.relevant_bytes_read,
            current_question=state.current_question,
            answer_found=correct,
            time_started=state.time_started
        )
        
        cost = CostVector(
            dt=50.0,  # Answer submission cost
            dflops=0.01,
            d_dollar=0.001,
            risk=0.0
        )
        
        return new_state, correct, cost
    
    def _check_answer(self, question: str, answer: str, events: List[LogEvent]) -> bool:
        """Check if answer is correct for the question."""
        # Simplified answer checking
        if "failed logins" in question.lower():
            # Count failed login events
            failed_logins = sum(1 for event in events 
                              if event.action == "login" and event.result == "failure")
            try:
                return abs(int(answer) - failed_logins) <= 2  # Allow some margin
            except ValueError:
                return False
        
        return False  # Default to incorrect for unknown questions
    
    def get_efficiency_metrics(self, state: EventLogState) -> Dict[str, float]:
        """Calculate efficiency metrics for evaluation."""
        time_elapsed = time.time() - state.time_started
        irrelevant_ratio = (state.bytes_read - state.relevant_bytes_read) / max(1, state.bytes_read)
        
        return {
            "time_to_answer": time_elapsed,
            "irrelevant_read_ratio": irrelevant_ratio,
            "total_queries": len(state.queries_made),
            "bytes_read": state.bytes_read,
            "relevant_bytes": state.relevant_bytes_read,
            "efficiency_score": max(0, 1 - irrelevant_ratio) * (1 / max(1, time_elapsed))
        }

if __name__ == "__main__":
    # Test Event-Log game
    game = EventLogGame(log_size=100, seed=42)  # Smaller for testing
    
    question = "How many failed login attempts occurred in the last 24 hours?"
    initial_state = game.create_initial_state(question)
    
    print("Initial state S-expression:")
    print(initial_state.to_sexp())
    print()
    
    print(f"Question: {question}")
    print(f"Log size: {len(initial_state.events)} events")
    print()
    
    # Create indices
    print("Creating timestamp index...")
    state_with_time_index, cost1 = game.create_index(initial_state, "timestamp", "timestamp")
    print(f"Index creation cost: {cost1}")
    
    # Query for failed logins
    print("Querying for failed logins...")
    final_state, results, cost2 = game.query_log(state_with_time_index, "content:login failure")
    print(f"Query cost: {cost2}")
    print(f"Found {len(results)} matching events")
    
    # Check metrics
    metrics = game.get_efficiency_metrics(final_state)
    print("\nEfficiency metrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value}")
    
    print("\nFinal state S-expression:")
    print(final_state.to_sexp())