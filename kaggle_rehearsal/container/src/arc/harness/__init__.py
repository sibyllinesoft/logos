"""
ARC Harness - Task Loading, Attempt Protocol, and Scoring System

This package implements the comprehensive ARC evaluation harness supporting:
- ARC-AGI-1 (recorded) and Mini-ARC (live) datasets
- Two-attempt protocol with MAP program and rank-stable fallback
- Accuracy, ECE, cost, and fairness metrics
- Budget parity and block pairing fairness controls
"""

from .task_loader import TaskLoader
from .attempt_protocol import AttemptProtocol
from .scoring_system import ScoringSystem
from .dataset_manager import DatasetManager
from .fairness_controller import FairnessController

__all__ = [
    'TaskLoader',
    'AttemptProtocol', 
    'ScoringSystem',
    'DatasetManager',
    'FairnessController',
]

__version__ = "1.0.0"