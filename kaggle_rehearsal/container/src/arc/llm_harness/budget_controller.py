"""
Query/oracle budget management and cost metering.

Provides strict budget controls to ensure fair comparison between 
LRM systems and LLMs with equivalent resource constraints.
"""

import time
from dataclasses import dataclass, field
from decimal import Decimal
from enum import Enum
from typing import Any, Dict, List, Optional, Set
import logging

from .llm_interface import LLMRequest, LLMResponse, LLMProvider

logger = logging.getLogger(__name__)


class BudgetType(Enum):
    """Types of budget constraints."""
    MONETARY = "monetary"  # Dollar cost budget
    TOKEN = "token"        # Token usage budget  
    REQUEST = "request"    # Number of requests budget
    TIME = "time"         # Wall-clock time budget


@dataclass
class BudgetAllocation:
    """Budget allocation for a specific resource."""
    budget_type: BudgetType
    total_budget: Decimal
    used_budget: Decimal = field(default_factory=lambda: Decimal("0"))
    reserved_budget: Decimal = field(default_factory=lambda: Decimal("0"))
    
    @property
    def remaining_budget(self) -> Decimal:
        """Get remaining budget after usage and reservations."""
        return self.total_budget - self.used_budget - self.reserved_budget
    
    @property
    def utilization_percent(self) -> float:
        """Get budget utilization as percentage."""
        if self.total_budget == 0:
            return 0.0
        return float(self.used_budget / self.total_budget * 100)
    
    def can_afford(self, cost: Decimal) -> bool:
        """Check if we can afford a given cost."""
        return cost <= self.remaining_budget
    
    def reserve(self, amount: Decimal) -> bool:
        """Reserve budget for future use."""
        if amount <= self.remaining_budget:
            self.reserved_budget += amount
            return True
        return False
    
    def release_reservation(self, amount: Decimal):
        """Release a budget reservation."""
        self.reserved_budget = max(Decimal("0"), self.reserved_budget - amount)
    
    def consume(self, amount: Decimal) -> bool:
        """Consume budget for actual usage."""
        if amount <= self.remaining_budget + self.reserved_budget:
            # First use any reservations
            reservation_used = min(amount, self.reserved_budget)
            self.reserved_budget -= reservation_used
            self.used_budget += amount
            return True
        return False


@dataclass
class CostMeter:
    """Tracks costs and usage metrics."""
    provider: LLMProvider
    model: str
    request_count: int = 0
    total_tokens: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_cost: Decimal = field(default_factory=lambda: Decimal("0"))
    total_latency: float = 0.0
    error_count: int = 0
    first_request_time: Optional[float] = None
    last_request_time: Optional[float] = None
    
    def record_request(self, request: LLMRequest, response: LLMResponse):
        """Record a request/response for cost tracking."""
        now = time.time()
        
        if self.first_request_time is None:
            self.first_request_time = now
        self.last_request_time = now
        
        self.request_count += 1
        self.total_tokens += response.total_tokens
        self.prompt_tokens += response.prompt_tokens
        self.completion_tokens += response.completion_tokens
        self.total_cost += response.cost
        self.total_latency += response.latency
        
        if response.error:
            self.error_count += 1
    
    @property
    def average_latency(self) -> float:
        """Get average latency per request."""
        return self.total_latency / self.request_count if self.request_count > 0 else 0.0
    
    @property
    def error_rate(self) -> float:
        """Get error rate as percentage."""
        return (self.error_count / self.request_count * 100) if self.request_count > 0 else 0.0
    
    @property
    def cost_per_token(self) -> Decimal:
        """Get average cost per token."""
        return self.total_cost / self.total_tokens if self.total_tokens > 0 else Decimal("0")
    
    @property
    def duration(self) -> float:
        """Get total duration of requests."""
        if self.first_request_time is None or self.last_request_time is None:
            return 0.0
        return self.last_request_time - self.first_request_time


class BudgetController:
    """Controls and enforces budget constraints across LLM usage."""
    
    def __init__(self):
        self.budgets: Dict[BudgetType, BudgetAllocation] = {}
        self.cost_meters: Dict[str, CostMeter] = {}  # key: f"{provider}:{model}"
        self.task_budgets: Dict[str, Dict[BudgetType, BudgetAllocation]] = {}
        self.blocked_requests: List[Dict[str, Any]] = []
        self.start_time = time.time()
        
    def set_budget(self, budget_type: BudgetType, total_budget: Decimal):
        """Set a global budget constraint."""
        self.budgets[budget_type] = BudgetAllocation(budget_type, total_budget)
        logger.info(f"Set {budget_type.value} budget: {total_budget}")
    
    def allocate_task_budget(
        self,
        task_id: str,
        budget_allocations: Dict[BudgetType, Decimal]
    ):
        """Allocate budget for a specific task."""
        if task_id not in self.task_budgets:
            self.task_budgets[task_id] = {}
        
        for budget_type, amount in budget_allocations.items():
            # Check if we have global budget for this allocation
            if budget_type in self.budgets:
                if not self.budgets[budget_type].reserve(amount):
                    raise ValueError(f"Insufficient {budget_type.value} budget for task {task_id}")
            
            self.task_budgets[task_id][budget_type] = BudgetAllocation(budget_type, amount)
            logger.info(f"Allocated {amount} {budget_type.value} budget to task {task_id}")
    
    def check_budget_remaining(self, budget_type: BudgetType, task_id: Optional[str] = None) -> Decimal:
        """Check remaining budget for a type, optionally for a specific task."""
        if task_id and task_id in self.task_budgets:
            task_budget = self.task_budgets[task_id].get(budget_type)
            if task_budget:
                return task_budget.remaining_budget
        
        global_budget = self.budgets.get(budget_type)
        if global_budget:
            return global_budget.remaining_budget
        
        return Decimal("0")
    
    def estimate_request_cost(self, request: LLMRequest) -> Dict[BudgetType, Decimal]:
        """Estimate costs for all budget types for a request."""
        # This would need to be imported from llm_interface
        from .llm_interface import LLMInterface
        
        costs = {
            BudgetType.MONETARY: Decimal("0"),
            BudgetType.TOKEN: Decimal("0"),
            BudgetType.REQUEST: Decimal("1"),
            BudgetType.TIME: Decimal("30")  # Default timeout estimate
        }
        
        # Estimate monetary and token costs (simplified)
        estimated_tokens = len(request.prompt) // 4 + (request.max_tokens or 1000)
        costs[BudgetType.TOKEN] = Decimal(str(estimated_tokens))
        
        # Rough cost estimation based on provider
        if request.provider == LLMProvider.OPENAI:
            costs[BudgetType.MONETARY] = Decimal("0.001") * estimated_tokens / 1000
        elif request.provider == LLMProvider.ANTHROPIC:
            costs[BudgetType.MONETARY] = Decimal("0.003") * estimated_tokens / 1000
        elif request.provider == LLMProvider.LOCAL:
            costs[BudgetType.MONETARY] = Decimal("0")
        
        return costs
    
    def pre_request_check(self, request: LLMRequest, task_id: Optional[str] = None) -> bool:
        """Check if request is within budget before sending."""
        estimated_costs = self.estimate_request_cost(request)
        
        # Check all budget types
        for budget_type, estimated_cost in estimated_costs.items():
            remaining = self.check_budget_remaining(budget_type, task_id)
            
            if estimated_cost > remaining:
                self.blocked_requests.append({
                    "request": request,
                    "task_id": task_id,
                    "blocked_reason": f"Insufficient {budget_type.value} budget",
                    "estimated_cost": estimated_cost,
                    "remaining_budget": remaining,
                    "timestamp": time.time()
                })
                logger.warning(f"Request blocked: insufficient {budget_type.value} budget "
                             f"(need {estimated_cost}, have {remaining})")
                return False
        
        return True
    
    def post_request_update(
        self,
        request: LLMRequest,
        response: LLMResponse,
        task_id: Optional[str] = None
    ):
        """Update budgets after a request is completed."""
        # Track in cost meters
        meter_key = f"{response.provider.value}:{response.model}"
        if meter_key not in self.cost_meters:
            self.cost_meters[meter_key] = CostMeter(response.provider, response.model)
        
        self.cost_meters[meter_key].record_request(request, response)
        
        # Update budget consumption
        actual_costs = {
            BudgetType.MONETARY: response.cost,
            BudgetType.TOKEN: Decimal(str(response.total_tokens)),
            BudgetType.REQUEST: Decimal("1"),
            BudgetType.TIME: Decimal(str(response.latency))
        }
        
        # Consume from task budgets first, then global
        for budget_type, actual_cost in actual_costs.items():
            consumed = False
            
            # Try task budget first
            if task_id and task_id in self.task_budgets:
                task_budget = self.task_budgets[task_id].get(budget_type)
                if task_budget and task_budget.consume(actual_cost):
                    consumed = True
            
            # Fall back to global budget
            if not consumed and budget_type in self.budgets:
                self.budgets[budget_type].consume(actual_cost)
    
    def enforce_budget_limits(self, request: LLMRequest, task_id: Optional[str] = None) -> bool:
        """Enforce budget limits before allowing a request."""
        
        # Check time budget (wall-clock time)
        current_time = time.time()
        elapsed_time = current_time - self.start_time
        
        time_budget = self.budgets.get(BudgetType.TIME)
        if time_budget and elapsed_time >= float(time_budget.total_budget):
            logger.error("Time budget exceeded")
            return False
        
        return self.pre_request_check(request, task_id)
    
    def get_budget_summary(self) -> Dict[str, Any]:
        """Get comprehensive budget utilization summary."""
        summary = {
            "global_budgets": {},
            "task_budgets": {},
            "cost_meters": {},
            "blocked_requests": len(self.blocked_requests),
            "total_runtime": time.time() - self.start_time
        }
        
        # Global budgets
        for budget_type, allocation in self.budgets.items():
            summary["global_budgets"][budget_type.value] = {
                "total": float(allocation.total_budget),
                "used": float(allocation.used_budget),
                "reserved": float(allocation.reserved_budget),
                "remaining": float(allocation.remaining_budget),
                "utilization_percent": allocation.utilization_percent
            }
        
        # Task budgets
        for task_id, budgets in self.task_budgets.items():
            summary["task_budgets"][task_id] = {}
            for budget_type, allocation in budgets.items():
                summary["task_budgets"][task_id][budget_type.value] = {
                    "total": float(allocation.total_budget),
                    "used": float(allocation.used_budget),
                    "remaining": float(allocation.remaining_budget),
                    "utilization_percent": allocation.utilization_percent
                }
        
        # Cost meters
        for meter_key, meter in self.cost_meters.items():
            summary["cost_meters"][meter_key] = {
                "requests": meter.request_count,
                "total_tokens": meter.total_tokens,
                "total_cost": float(meter.total_cost),
                "average_latency": meter.average_latency,
                "error_rate": meter.error_rate,
                "cost_per_token": float(meter.cost_per_token),
                "duration": meter.duration
            }
        
        return summary
    
    def reset_budgets(self):
        """Reset all budgets and meters."""
        for allocation in self.budgets.values():
            allocation.used_budget = Decimal("0")
            allocation.reserved_budget = Decimal("0")
        
        for task_budgets in self.task_budgets.values():
            for allocation in task_budgets.values():
                allocation.used_budget = Decimal("0")
                allocation.reserved_budget = Decimal("0")
        
        self.cost_meters.clear()
        self.blocked_requests.clear()
        self.start_time = time.time()
        
        logger.info("Reset all budgets and meters")
    
    def export_usage_report(self) -> Dict[str, Any]:
        """Export detailed usage report for analysis."""
        report = {
            "experiment_metadata": {
                "start_time": self.start_time,
                "end_time": time.time(),
                "total_duration": time.time() - self.start_time
            },
            "budget_summary": self.get_budget_summary(),
            "detailed_usage": []
        }
        
        # Add detailed per-request usage if available
        for meter in self.cost_meters.values():
            report["detailed_usage"].append({
                "provider": meter.provider.value,
                "model": meter.model,
                "metrics": {
                    "request_count": meter.request_count,
                    "total_tokens": meter.total_tokens,
                    "prompt_tokens": meter.prompt_tokens,
                    "completion_tokens": meter.completion_tokens,
                    "total_cost": float(meter.total_cost),
                    "average_latency": meter.average_latency,
                    "error_count": meter.error_count,
                    "error_rate": meter.error_rate
                }
            })
        
        return report