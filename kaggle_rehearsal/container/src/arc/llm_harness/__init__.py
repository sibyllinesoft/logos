"""
LLM Harness for Fair ARC Task Comparison

This package provides a fairness-first harness for comparing LRM systems against
frontier LLMs on ARC tasks with strict budget controls and prompt isolation.

Key Components:
- LLMInterface: Unified API for multiple LLM providers
- PromptTemplates: ARC-specific prompts with no fine-tuned priors
- BudgetController: Query/oracle budget management and cost metering
- ResponseParser: Parse LLM outputs into grid predictions
- FairnessEnforcer: Ensure no prompt leaking or unfair advantages
"""

from .llm_interface import LLMInterface, LLMProvider, LLMRequest, LLMResponse
from .prompt_templates import PromptTemplates, ARCPrompt
from .budget_controller import BudgetController, BudgetAllocation, CostMeter
from .response_parser import ResponseParser, GridPrediction, ParsingError
from .fairness_enforcer import FairnessEnforcer, FairnessViolation, AuditReport

__all__ = [
    # Core interfaces
    'LLMInterface',
    'LLMProvider', 
    'LLMRequest',
    'LLMResponse',
    
    # Prompt management
    'PromptTemplates',
    'ARCPrompt',
    
    # Budget control
    'BudgetController',
    'BudgetAllocation',
    'CostMeter',
    
    # Response processing
    'ResponseParser',
    'GridPrediction',
    'ParsingError',
    
    # Fairness enforcement
    'FairnessEnforcer',
    'FairnessViolation',
    'AuditReport',
]

__version__ = "1.0.0"