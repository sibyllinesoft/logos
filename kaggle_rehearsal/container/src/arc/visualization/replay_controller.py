"""Replay Controller for Session Recording and Playback

Records visualization states during ARC puzzle solving sessions and provides playback controls.
"""

from typing import List, Dict, Any, Optional, Callable
from dataclasses import dataclass, asdict
from enum import Enum
import time
import json
import asyncio
from pathlib import Path


class PlaybackState(Enum):
    STOPPED = "stopped"
    PLAYING = "playing"
    PAUSED = "paused"
    RECORDING = "recording"


class PlaybackSpeed(Enum):
    QUARTER = 0.25
    HALF = 0.5
    NORMAL = 1.0
    DOUBLE = 2.0
    QUAD = 4.0


@dataclass
class SessionEvent:
    """Individual session event with timestamp and data"""
    timestamp: float
    event_type: str
    panel_data: Dict[str, Any]
    metadata: Optional[Dict[str, Any]] = None


@dataclass
class SessionRecording:
    """Complete session recording with metadata"""
    session_id: str
    start_time: float
    end_time: Optional[float]
    task_id: Optional[str]
    events: List[SessionEvent]
    metadata: Dict[str, Any]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization"""
        return {
            'session_id': self.session_id,
            'start_time': self.start_time,
            'end_time': self.end_time,
            'task_id': self.task_id,
            'events': [asdict(event) for event in self.events],
            'metadata': self.metadata
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'SessionRecording':
        """Create from dictionary"""
        events = [SessionEvent(**event_data) for event_data in data.get('events', [])]
        return cls(
            session_id=data['session_id'],
            start_time=data['start_time'],
            end_time=data.get('end_time'),
            task_id=data.get('task_id'),
            events=events,
            metadata=data.get('metadata', {})
        )


class ReplayController:
    """Controls session recording and playback for visualization system"""
    
    def __init__(self, states: Optional[List[Dict[str, Any]]] = None, save_directory: Optional[Path] = None):
        self.save_directory = save_directory or Path('./replay_sessions')
        self.save_directory.mkdir(exist_ok=True)
        
        self.current_session: Optional[SessionRecording] = None
        self.playback_state: PlaybackState = PlaybackState.STOPPED
        self.playback_speed: PlaybackSpeed = PlaybackSpeed.NORMAL
        self.current_event_index: int = 0
        self.playback_start_time: float = 0.0
        
        # For simplified test interface
        self.states = states or []
        self.current_index = 0
        
        # Callbacks for playback events
        self.state_change_callback: Optional[Callable] = None
        self.event_playback_callback: Optional[Callable] = None
    
    def next(self):
        """Move to next state"""
        if self.current_index < len(self.states) - 1:
            self.current_index += 1
    
    def previous(self):
        """Move to previous state"""
        if self.current_index > 0:
            self.current_index -= 1
    
    def jump_to(self, index: int):
        """Jump to specific state index"""
        if 0 <= index < len(self.states):
            self.current_index = index
    
    def current_state(self):
        """Get current state"""
        if 0 <= self.current_index < len(self.states):
            return self.states[self.current_index]
        return {}
    
    def start_recording(self, task_id: Optional[str] = None, metadata: Optional[Dict[str, Any]] = None) -> str:
        """Start recording a new session"""
        import uuid
        
        session_id = f"session_{int(time.time())}_{str(uuid.uuid4())[:8]}"
        
        self.current_session = SessionRecording(
            session_id=session_id,
            start_time=time.time(),
            end_time=None,
            task_id=task_id,
            events=[],
            metadata=metadata or {}
        )
        
        self.playback_state = PlaybackState.RECORDING
        return session_id
    
    def stop_recording(self) -> Optional[str]:
        """Stop current recording and save to file"""
        if self.current_session and self.playback_state == PlaybackState.RECORDING:
            self.current_session.end_time = time.time()
            self.playback_state = PlaybackState.STOPPED
            
            # Save to file
            filename = f"{self.current_session.session_id}.json"
            filepath = self.save_directory / filename
            
            try:
                with open(filepath, 'w') as f:
                    json.dump(self.current_session.to_dict(), f, indent=2)
                return str(filepath)
            except Exception as e:
                print(f"Failed to save session: {e}")
                return None
        
        return None
    
    def record_state(self, panel_state: Any):
        """Record current panel state during recording"""
        if self.current_session and self.playback_state == PlaybackState.RECORDING:
            # Convert panel state to serializable format
            if hasattr(panel_state, '__dict__'):
                panel_data = asdict(panel_state) if hasattr(panel_state, '__dataclass_fields__') else vars(panel_state)
            else:
                panel_data = {'state': str(panel_state)}
            
            event = SessionEvent(
                timestamp=time.time(),
                event_type='state_update',
                panel_data=panel_data,
                metadata={'recording_time': time.time() - self.current_session.start_time}
            )
            
            self.current_session.events.append(event)
    
    def record_custom_event(self, event_type: str, data: Dict[str, Any], metadata: Optional[Dict[str, Any]] = None):
        """Record custom event during session"""
        if self.current_session and self.playback_state == PlaybackState.RECORDING:
            event = SessionEvent(
                timestamp=time.time(),
                event_type=event_type,
                panel_data=data,
                metadata=metadata
            )
            
            self.current_session.events.append(event)
    
    def load_session(self, filepath: Path) -> bool:
        """Load session from file"""
        try:
            with open(filepath, 'r') as f:
                data = json.load(f)
            
            self.current_session = SessionRecording.from_dict(data)
            self.playback_state = PlaybackState.STOPPED
            self.current_event_index = 0
            return True
            
        except Exception as e:
            print(f"Failed to load session: {e}")
            return False
    
    def start_playback(self):
        """Start playback of loaded session"""
        if self.current_session and self.current_session.events:
            self.playback_state = PlaybackState.PLAYING
            self.playback_start_time = time.time()
            self.current_event_index = 0
    
    def pause_playback(self):
        """Pause current playback"""
        if self.playback_state == PlaybackState.PLAYING:
            self.playback_state = PlaybackState.PAUSED
    
    def resume_playback(self):
        """Resume paused playback"""
        if self.playback_state == PlaybackState.PAUSED:
            self.playback_state = PlaybackState.PLAYING
            # Adjust start time to account for pause duration
            elapsed_time = self._get_elapsed_playback_time()
            self.playback_start_time = time.time() - elapsed_time
    
    def stop_playback(self):
        """Stop current playback"""
        self.playback_state = PlaybackState.STOPPED
        self.current_event_index = 0
    
    def seek_to_time(self, target_time: float):
        """Seek to specific time in playback"""
        if not self.current_session or not self.current_session.events:
            return
        
        # Find event index closest to target time
        session_start = self.current_session.start_time
        target_timestamp = session_start + target_time
        
        for i, event in enumerate(self.current_session.events):
            if event.timestamp >= target_timestamp:
                self.current_event_index = i
                break
        else:
            self.current_event_index = len(self.current_session.events) - 1
        
        # Update playback start time if playing
        if self.playback_state == PlaybackState.PLAYING:
            self.playback_start_time = time.time() - target_time
    
    def seek_to_event(self, event_index: int):
        """Seek to specific event index"""
        if self.current_session and 0 <= event_index < len(self.current_session.events):
            self.current_event_index = event_index
            
            # Update playback timing
            event = self.current_session.events[event_index]
            elapsed_time = event.timestamp - self.current_session.start_time
            
            if self.playback_state == PlaybackState.PLAYING:
                self.playback_start_time = time.time() - elapsed_time
    
    def set_playback_speed(self, speed: PlaybackSpeed):
        """Set playback speed"""
        if self.playback_state == PlaybackState.PLAYING:
            # Adjust timing when speed changes during playback
            elapsed_time = self._get_elapsed_playback_time()
            self.playback_speed = speed
            self.playback_start_time = time.time() - elapsed_time
        else:
            self.playback_speed = speed
    
    def _get_elapsed_playback_time(self) -> float:
        """Get elapsed time in playback (accounting for speed)"""
        if self.playback_state != PlaybackState.PLAYING:
            return 0.0
        
        real_elapsed = time.time() - self.playback_start_time
        return real_elapsed * self.playback_speed.value
    
    async def run_playback_loop(self):
        """Main playback loop - should be run in async context"""
        while self.playback_state == PlaybackState.PLAYING and self.current_session:
            if self.current_event_index >= len(self.current_session.events):
                self.playback_state = PlaybackState.STOPPED
                break
            
            current_event = self.current_session.events[self.current_event_index]
            session_start = self.current_session.start_time
            event_time = current_event.timestamp - session_start
            
            elapsed_playback = self._get_elapsed_playback_time()
            
            if elapsed_playback >= event_time:
                # Time to play this event
                if self.event_playback_callback:
                    await self.event_playback_callback(current_event)
                
                self.current_event_index += 1
            
            await asyncio.sleep(0.01)  # Small delay to prevent busy waiting
    
    def get_playback_status(self) -> Dict[str, Any]:
        """Get current playback status and timeline info"""
        if not self.current_session:
            return {
                'state': self.playback_state.value,
                'session_loaded': False,
                'total_events': 0,
                'current_event': 0,
                'progress': 0.0
            }
        
        total_duration = (
            (self.current_session.end_time or time.time()) - self.current_session.start_time
        )
        
        if self.playback_state == PlaybackState.PLAYING:
            current_time = self._get_elapsed_playback_time()
        else:
            current_event = self.current_session.events[self.current_event_index] if self.current_event_index < len(self.current_session.events) else None
            current_time = (current_event.timestamp - self.current_session.start_time) if current_event else 0.0
        
        progress = min(current_time / total_duration, 1.0) if total_duration > 0 else 0.0
        
        return {
            'state': self.playback_state.value,
            'speed': self.playback_speed.value,
            'session_loaded': True,
            'session_id': self.current_session.session_id,
            'task_id': self.current_session.task_id,
            'total_events': len(self.current_session.events),
            'current_event': self.current_event_index,
            'progress': round(progress, 3),
            'current_time': round(current_time, 2),
            'total_duration': round(total_duration, 2)
        }
    
    def get_timeline_markers(self) -> List[Dict[str, Any]]:
        """Get timeline markers for visualization"""
        if not self.current_session:
            return []
        
        markers = []
        session_start = self.current_session.start_time
        total_duration = (self.current_session.end_time or time.time()) - session_start
        
        for i, event in enumerate(self.current_session.events[::5]):  # Every 5th event
            event_time = event.timestamp - session_start
            position = (event_time / total_duration) * 100 if total_duration > 0 else 0
            
            markers.append({
                'event_index': i * 5,
                'position': round(position, 2),
                'timestamp': event.timestamp,
                'event_type': event.event_type,
                'is_current': i * 5 == self.current_event_index
            })
        
        return markers
    
    def list_saved_sessions(self) -> List[Dict[str, Any]]:
        """List all saved session files"""
        sessions = []
        
        for filepath in self.save_directory.glob("*.json"):
            try:
                with open(filepath, 'r') as f:
                    data = json.load(f)
                
                sessions.append({
                    'filename': filepath.name,
                    'filepath': str(filepath),
                    'session_id': data.get('session_id'),
                    'task_id': data.get('task_id'),
                    'start_time': data.get('start_time'),
                    'end_time': data.get('end_time'),
                    'event_count': len(data.get('events', [])),
                    'duration': data.get('end_time', 0) - data.get('start_time', 0)
                })
                
            except Exception as e:
                print(f"Error reading session file {filepath}: {e}")
        
        # Sort by start time (newest first)
        sessions.sort(key=lambda x: x.get('start_time', 0), reverse=True)
        return sessions
    
    def set_state_change_callback(self, callback: Callable):
        """Set callback for state changes"""
        self.state_change_callback = callback
    
    def set_event_playback_callback(self, callback: Callable):
        """Set callback for event playback"""
        self.event_playback_callback = callback