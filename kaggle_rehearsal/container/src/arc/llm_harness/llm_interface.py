"""
Generic LLM API interface with multiple provider support.

Provides a unified interface for interacting with various LLM providers
while maintaining strict budget controls and fairness constraints.
"""

import asyncio
import json
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Union
from decimal import Decimal
import logging

logger = logging.getLogger(__name__)


class LLMProvider(Enum):
    """Supported LLM providers."""
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    GOOGLE = "google"
    LOCAL = "local"
    AZURE_OPENAI = "azure_openai"


@dataclass
class LLMRequest:
    """Represents a request to an LLM."""
    prompt: str
    provider: LLMProvider
    model: str
    max_tokens: Optional[int] = None
    temperature: float = 0.0
    top_p: Optional[float] = None
    frequency_penalty: Optional[float] = None
    presence_penalty: Optional[float] = None
    stop_sequences: Optional[List[str]] = None
    timeout: int = 30
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass 
class LLMResponse:
    """Represents a response from an LLM."""
    content: str
    provider: LLMProvider
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cost: Decimal
    latency: float
    timestamp: float
    raw_response: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


class BaseLLMProvider(ABC):
    """Abstract base class for LLM providers."""
    
    @abstractmethod
    async def send_request(self, request: LLMRequest) -> LLMResponse:
        """Send a request to the LLM provider."""
        pass
    
    @abstractmethod
    def estimate_cost(self, request: LLMRequest) -> Decimal:
        """Estimate the cost of a request before sending."""
        pass
    
    @abstractmethod
    def get_supported_models(self) -> List[str]:
        """Get list of supported models for this provider."""
        pass


class OpenAIProvider(BaseLLMProvider):
    """OpenAI LLM provider implementation."""
    
    def __init__(self, api_key: str, base_url: Optional[str] = None):
        self.api_key = api_key
        self.base_url = base_url or "https://api.openai.com/v1"
        self._pricing = {
            "gpt-4o": {"input": Decimal("0.0025"), "output": Decimal("0.01")},
            "gpt-4o-mini": {"input": Decimal("0.00015"), "output": Decimal("0.0006")},
            "gpt-3.5-turbo": {"input": Decimal("0.0005"), "output": Decimal("0.0015")},
        }
    
    async def send_request(self, request: LLMRequest) -> LLMResponse:
        """Send request to OpenAI API."""
        import openai
        
        start_time = time.time()
        
        try:
            client = openai.AsyncOpenAI(api_key=self.api_key, base_url=self.base_url)
            
            messages = [{"role": "user", "content": request.prompt}]
            
            response = await client.chat.completions.create(
                model=request.model,
                messages=messages,
                max_tokens=request.max_tokens,
                temperature=request.temperature,
                top_p=request.top_p,
                frequency_penalty=request.frequency_penalty,
                presence_penalty=request.presence_penalty,
                stop=request.stop_sequences,
                timeout=request.timeout
            )
            
            latency = time.time() - start_time
            usage = response.usage
            cost = self._calculate_cost(request.model, usage.prompt_tokens, usage.completion_tokens)
            
            return LLMResponse(
                content=response.choices[0].message.content or "",
                provider=LLMProvider.OPENAI,
                model=request.model,
                prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens, 
                total_tokens=usage.total_tokens,
                cost=cost,
                latency=latency,
                timestamp=time.time(),
                raw_response=response.model_dump()
            )
            
        except Exception as e:
            logger.error(f"OpenAI request failed: {e}")
            return LLMResponse(
                content="",
                provider=LLMProvider.OPENAI,
                model=request.model,
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=0,
                cost=Decimal("0"),
                latency=time.time() - start_time,
                timestamp=time.time(),
                error=str(e)
            )
    
    def estimate_cost(self, request: LLMRequest) -> Decimal:
        """Estimate cost based on prompt length and expected completion."""
        if request.model not in self._pricing:
            return Decimal("0")
        
        # Rough estimation: 4 chars per token
        estimated_prompt_tokens = len(request.prompt) // 4
        estimated_completion_tokens = request.max_tokens or 1000
        
        pricing = self._pricing[request.model]
        cost = (
            pricing["input"] * estimated_prompt_tokens / 1000 +
            pricing["output"] * estimated_completion_tokens / 1000
        )
        
        return cost
    
    def get_supported_models(self) -> List[str]:
        """Get supported OpenAI models."""
        return list(self._pricing.keys())
    
    def _calculate_cost(self, model: str, prompt_tokens: int, completion_tokens: int) -> Decimal:
        """Calculate actual cost based on token usage."""
        if model not in self._pricing:
            return Decimal("0")
        
        pricing = self._pricing[model]
        cost = (
            pricing["input"] * prompt_tokens / 1000 +
            pricing["output"] * completion_tokens / 1000
        )
        
        return cost


class AnthropicProvider(BaseLLMProvider):
    """Anthropic LLM provider implementation."""
    
    def __init__(self, api_key: str):
        self.api_key = api_key
        self._pricing = {
            "claude-3-5-sonnet-20241022": {"input": Decimal("0.003"), "output": Decimal("0.015")},
            "claude-3-5-haiku-20241022": {"input": Decimal("0.001"), "output": Decimal("0.005")},
            "claude-3-opus-20240229": {"input": Decimal("0.015"), "output": Decimal("0.075")},
        }
    
    async def send_request(self, request: LLMRequest) -> LLMResponse:
        """Send request to Anthropic API."""
        import anthropic
        
        start_time = time.time()
        
        try:
            client = anthropic.AsyncAnthropic(api_key=self.api_key)
            
            response = await client.messages.create(
                model=request.model,
                max_tokens=request.max_tokens or 1000,
                temperature=request.temperature,
                top_p=request.top_p,
                stop_sequences=request.stop_sequences,
                messages=[{"role": "user", "content": request.prompt}],
                timeout=request.timeout
            )
            
            latency = time.time() - start_time
            usage = response.usage
            cost = self._calculate_cost(request.model, usage.input_tokens, usage.output_tokens)
            
            return LLMResponse(
                content=response.content[0].text,
                provider=LLMProvider.ANTHROPIC,
                model=request.model,
                prompt_tokens=usage.input_tokens,
                completion_tokens=usage.output_tokens,
                total_tokens=usage.input_tokens + usage.output_tokens,
                cost=cost,
                latency=latency,
                timestamp=time.time(),
                raw_response=response.model_dump()
            )
            
        except Exception as e:
            logger.error(f"Anthropic request failed: {e}")
            return LLMResponse(
                content="",
                provider=LLMProvider.ANTHROPIC,
                model=request.model,
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=0,
                cost=Decimal("0"),
                latency=time.time() - start_time,
                timestamp=time.time(),
                error=str(e)
            )
    
    def estimate_cost(self, request: LLMRequest) -> Decimal:
        """Estimate cost for Anthropic request."""
        if request.model not in self._pricing:
            return Decimal("0")
        
        estimated_prompt_tokens = len(request.prompt) // 4
        estimated_completion_tokens = request.max_tokens or 1000
        
        pricing = self._pricing[request.model]
        cost = (
            pricing["input"] * estimated_prompt_tokens / 1000 +
            pricing["output"] * estimated_completion_tokens / 1000
        )
        
        return cost
    
    def get_supported_models(self) -> List[str]:
        """Get supported Anthropic models."""
        return list(self._pricing.keys())
    
    def _calculate_cost(self, model: str, input_tokens: int, output_tokens: int) -> Decimal:
        """Calculate actual cost based on token usage."""
        if model not in self._pricing:
            return Decimal("0")
        
        pricing = self._pricing[model]
        cost = (
            pricing["input"] * input_tokens / 1000 +
            pricing["output"] * output_tokens / 1000
        )
        
        return cost


class LocalProvider(BaseLLMProvider):
    """Local/self-hosted LLM provider implementation."""
    
    def __init__(self, base_url: str, models: List[str]):
        self.base_url = base_url
        self.models = models
    
    async def send_request(self, request: LLMRequest) -> LLMResponse:
        """Send request to local LLM endpoint."""
        import aiohttp
        
        start_time = time.time()
        
        try:
            payload = {
                "model": request.model,
                "prompt": request.prompt,
                "max_tokens": request.max_tokens or 1000,
                "temperature": request.temperature,
                "top_p": request.top_p,
                "stop": request.stop_sequences
            }
            
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{self.base_url}/v1/completions",
                    json=payload,
                    timeout=aiohttp.ClientTimeout(total=request.timeout)
                ) as response:
                    response_data = await response.json()
            
            latency = time.time() - start_time
            
            return LLMResponse(
                content=response_data.get("choices", [{}])[0].get("text", ""),
                provider=LLMProvider.LOCAL,
                model=request.model,
                prompt_tokens=response_data.get("usage", {}).get("prompt_tokens", 0),
                completion_tokens=response_data.get("usage", {}).get("completion_tokens", 0),
                total_tokens=response_data.get("usage", {}).get("total_tokens", 0),
                cost=Decimal("0"),  # Local models have no cost
                latency=latency,
                timestamp=time.time(),
                raw_response=response_data
            )
            
        except Exception as e:
            logger.error(f"Local provider request failed: {e}")
            return LLMResponse(
                content="",
                provider=LLMProvider.LOCAL,
                model=request.model,
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=0,
                cost=Decimal("0"),
                latency=time.time() - start_time,
                timestamp=time.time(),
                error=str(e)
            )
    
    def estimate_cost(self, request: LLMRequest) -> Decimal:
        """Local models have no cost."""
        return Decimal("0")
    
    def get_supported_models(self) -> List[str]:
        """Get supported local models."""
        return self.models


class LLMInterface:
    """Unified interface for multiple LLM providers."""
    
    def __init__(self):
        self.providers: Dict[LLMProvider, BaseLLMProvider] = {}
        self.request_log: List[LLMRequest] = []
        self.response_log: List[LLMResponse] = []
    
    def register_provider(self, provider_type: LLMProvider, provider: BaseLLMProvider):
        """Register an LLM provider."""
        self.providers[provider_type] = provider
        logger.info(f"Registered {provider_type.value} provider")
    
    async def send_request(self, request: LLMRequest) -> LLMResponse:
        """Send a request through the appropriate provider."""
        if request.provider not in self.providers:
            raise ValueError(f"Provider {request.provider.value} not registered")
        
        provider = self.providers[request.provider]
        
        # Log request
        self.request_log.append(request)
        
        # Send request
        response = await provider.send_request(request)
        
        # Log response
        self.response_log.append(response)
        
        return response
    
    def estimate_cost(self, request: LLMRequest) -> Decimal:
        """Estimate cost for a request."""
        if request.provider not in self.providers:
            raise ValueError(f"Provider {request.provider.value} not registered")
        
        provider = self.providers[request.provider]
        return provider.estimate_cost(request)
    
    def get_supported_models(self, provider: LLMProvider) -> List[str]:
        """Get supported models for a provider."""
        if provider not in self.providers:
            raise ValueError(f"Provider {provider.value} not registered")
        
        return self.providers[provider].get_supported_models()
    
    def track_usage(self, request: LLMRequest, response: LLMResponse, cost: Decimal):
        """Track usage statistics."""
        logger.info(f"Request to {request.provider.value}:{request.model} - "
                   f"Tokens: {response.total_tokens}, Cost: ${cost}, "
                   f"Latency: {response.latency:.2f}s")
    
    def get_usage_stats(self) -> Dict[str, Any]:
        """Get aggregated usage statistics."""
        total_requests = len(self.response_log)
        total_tokens = sum(r.total_tokens for r in self.response_log)
        total_cost = sum(r.cost for r in self.response_log)
        avg_latency = sum(r.latency for r in self.response_log) / total_requests if total_requests > 0 else 0
        
        by_provider = {}
        for response in self.response_log:
            provider = response.provider.value
            if provider not in by_provider:
                by_provider[provider] = {
                    "requests": 0,
                    "tokens": 0,
                    "cost": Decimal("0"),
                    "avg_latency": 0
                }
            
            by_provider[provider]["requests"] += 1
            by_provider[provider]["tokens"] += response.total_tokens
            by_provider[provider]["cost"] += response.cost
        
        # Calculate average latencies
        for provider in by_provider:
            provider_responses = [r for r in self.response_log if r.provider.value == provider]
            by_provider[provider]["avg_latency"] = (
                sum(r.latency for r in provider_responses) / len(provider_responses)
                if provider_responses else 0
            )
        
        return {
            "total_requests": total_requests,
            "total_tokens": total_tokens,
            "total_cost": float(total_cost),
            "average_latency": avg_latency,
            "by_provider": by_provider
        }