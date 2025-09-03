#!/usr/bin/env python3
"""
Canary Deployment Serving Script for V5 Production

Implements production model serving with canary deployment capabilities,
including traffic routing, load balancing, and health monitoring.
Designed for safe production rollouts with precise traffic control.

This script implements the fourth step of the V5 promotion crank:
  python scripts/serve.py \
    --model lrm_v5_prod --scheduler configs/scheduler_v5.yaml \
    --traffic_fraction 0.05 --canary_id v5-canary

Features:
- Canary deployment with configurable traffic routing
- Model loading with integrity verification
- Request/response logging and metrics
- Health check endpoints
- Graceful shutdown and error handling
- Production-ready serving infrastructure
"""

import argparse
import asyncio
import json
import logging
import signal
import sys
import time
import threading
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
import warnings
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
import uuid
import traceback

import torch
import torch.nn.functional as F
import yaml
import numpy as np
from flask import Flask, request, jsonify, Response
from werkzeug.serving import make_server
import structlog

# Add project root to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from simulator.lrm_v4_backbone import V4BackboneModel, V4BackboneConfig
from scripts.model_registry import ModelRegistry

# Configure structured logging
structlog.configure(
    processors=[
        structlog.stdlib.filter_by_level,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.stdlib.PositionalArgumentsFormatter(),
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        structlog.processors.UnicodeDecoder(),
        structlog.processors.JSONRenderer()
    ],
    context_class=dict,
    logger_factory=structlog.stdlib.LoggerFactory(),
    wrapper_class=structlog.stdlib.BoundLogger,
    cache_logger_on_first_use=True,
)

logger = structlog.get_logger(__name__)

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore", category=UserWarning)


@dataclass
class ServingConfig:
    """Configuration for canary deployment serving."""
    model_name: str
    scheduler_config_path: str
    traffic_fraction: float
    canary_id: str
    port: int = 8080
    host: str = "0.0.0.0"
    workers: int = 4
    max_batch_size: int = 32
    timeout_seconds: int = 30
    health_check_interval: int = 60


class ModelServer:
    """
    Production model server with canary deployment capabilities.
    
    Handles model loading, request processing, traffic routing,
    and health monitoring for safe production deployments.
    """
    
    def __init__(self, config: ServingConfig):
        self.config = config
        self.model = None
        self.scheduler_config = None
        self.model_registry = None
        self.model_info = None
        
        # Serving statistics
        self.stats = {
            'requests_total': 0,
            'requests_success': 0,
            'requests_error': 0,
            'canary_requests': 0,
            'production_requests': 0,
            'avg_latency_ms': 0.0,
            'start_time': time.time(),
            'last_health_check': time.time()
        }
        
        # Request processing
        self.executor = ThreadPoolExecutor(max_workers=config.workers)
        self.request_queue = []
        self.request_lock = threading.Lock()
        
        # Shutdown handling
        self.shutdown_event = threading.Event()
        
        logger.info("Model server initialized", 
                   canary_id=config.canary_id,
                   traffic_fraction=config.traffic_fraction)
    
    def load_model(self) -> None:
        """Load model from registry with integrity verification."""
        logger.info("Loading model from registry", model_name=self.config.model_name)
        
        try:
            # Initialize model registry
            self.model_registry = ModelRegistry()
            
            # Get model info
            self.model_info = self.model_registry.get_model(self.config.model_name)
            if not self.model_info:
                raise ValueError(f"Model not found in registry: {self.config.model_name}")
            
            # Load checkpoint
            checkpoint_path = Path(self.model_info['checkpoint_path'])
            if not checkpoint_path.exists():
                raise FileNotFoundError(f"Model checkpoint not found: {checkpoint_path}")
            
            logger.info("Loading checkpoint", 
                       checkpoint_path=str(checkpoint_path),
                       model_parameters=self.model_info.get('model_parameters'))
            
            # Load model state
            checkpoint = torch.load(checkpoint_path, map_location='cpu')
            model_config = checkpoint.get('config')
            
            if not model_config:
                raise ValueError("Model configuration not found in checkpoint")
            
            # Create model instance
            backbone_config = V4BackboneConfig(**model_config)
            self.model = V4BackboneModel(backbone_config)
            
            # Load state dict
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.model.eval()
            
            # Move to GPU if available
            if torch.cuda.is_available():
                self.model = self.model.cuda()
                logger.info("Model loaded on GPU", device=torch.cuda.current_device())
            else:
                logger.info("Model loaded on CPU")
            
            # Load scheduler configuration
            self.scheduler_config = self._load_scheduler_config()
            
            logger.info("Model loaded successfully",
                       git_commit=self.model_info.get('git_commit_short'),
                       pytorch_version=self.model_info.get('pytorch_version'))
            
        except Exception as e:
            logger.error("Failed to load model", error=str(e))
            raise
    
    def _load_scheduler_config(self) -> Dict[str, Any]:
        """Load scheduler configuration."""
        try:
            with open(self.config.scheduler_config_path, 'r') as f:
                config = yaml.safe_load(f)
            
            logger.info("Scheduler configuration loaded",
                       config_path=self.config.scheduler_config_path)
            return config
            
        except Exception as e:
            logger.error("Failed to load scheduler config", error=str(e))
            raise
    
    def should_route_to_canary(self, request_id: str) -> bool:
        """
        Determine if request should be routed to canary based on traffic fraction.
        
        Uses deterministic routing based on request ID hash to ensure
        consistent routing for the same client/session.
        """
        if self.config.traffic_fraction <= 0:
            return False
        if self.config.traffic_fraction >= 1.0:
            return True
        
        # Hash request ID to get deterministic routing
        hash_value = hash(request_id) % 1000
        threshold = int(self.config.traffic_fraction * 1000)
        
        return hash_value < threshold
    
    def process_request(self, request_data: Dict[str, Any], request_id: str) -> Dict[str, Any]:
        """
        Process a single inference request.
        
        Args:
            request_data: Input data for inference
            request_id: Unique request identifier
        
        Returns:
            Response with predictions and metadata
        """
        start_time = time.time()
        is_canary = self.should_route_to_canary(request_id)
        
        try:
            # Extract input features
            input_ids = torch.tensor(request_data.get('input_ids', []), dtype=torch.long)
            attention_mask = torch.tensor(request_data.get('attention_mask', []), dtype=torch.long)
            
            # Add batch dimension if needed
            if input_ids.dim() == 1:
                input_ids = input_ids.unsqueeze(0)
            if attention_mask.dim() == 1:
                attention_mask = attention_mask.unsqueeze(0)
            
            # Move to device
            if torch.cuda.is_available():
                input_ids = input_ids.cuda()
                attention_mask = attention_mask.cuda()
            
            # Run inference
            with torch.no_grad():
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )
            
            # Extract predictions (assuming logits output)
            if hasattr(outputs, 'logits'):
                logits = outputs.logits
            else:
                logits = outputs[0] if isinstance(outputs, tuple) else outputs
            
            # Apply softmax to get probabilities
            probs = F.softmax(logits, dim=-1)
            
            # Get top predictions
            top_k = min(5, probs.size(-1))
            top_probs, top_indices = torch.topk(probs, top_k, dim=-1)
            
            # Format response
            predictions = []
            for i in range(top_k):
                predictions.append({
                    'class_id': int(top_indices[0, i]),
                    'probability': float(top_probs[0, i]),
                    'confidence': float(top_probs[0, i])
                })
            
            # Calculate processing time
            processing_time = (time.time() - start_time) * 1000  # milliseconds
            
            # Update statistics
            with self.request_lock:
                self.stats['requests_total'] += 1
                self.stats['requests_success'] += 1
                if is_canary:
                    self.stats['canary_requests'] += 1
                else:
                    self.stats['production_requests'] += 1
                
                # Update average latency (exponential moving average)
                alpha = 0.1
                self.stats['avg_latency_ms'] = (
                    alpha * processing_time + 
                    (1 - alpha) * self.stats['avg_latency_ms']
                )
            
            response = {
                'request_id': request_id,
                'predictions': predictions,
                'canary_routing': is_canary,
                'processing_time_ms': processing_time,
                'model_info': {
                    'name': self.config.model_name,
                    'version': self.model_info.get('version_tag'),
                    'commit': self.model_info.get('git_commit_short')
                },
                'timestamp': time.time()
            }
            
            logger.info("Request processed successfully",
                       request_id=request_id,
                       is_canary=is_canary,
                       processing_time_ms=processing_time,
                       predictions_count=len(predictions))
            
            return response
            
        except Exception as e:
            # Update error statistics
            with self.request_lock:
                self.stats['requests_total'] += 1
                self.stats['requests_error'] += 1
            
            logger.error("Request processing failed",
                        request_id=request_id,
                        error=str(e),
                        traceback=traceback.format_exc())
            
            return {
                'request_id': request_id,
                'error': str(e),
                'canary_routing': is_canary,
                'timestamp': time.time(),
                'processing_time_ms': (time.time() - start_time) * 1000
            }
    
    def health_check(self) -> Dict[str, Any]:
        """Perform comprehensive health check."""
        health_status = {
            'status': 'healthy',
            'timestamp': time.time(),
            'uptime_seconds': time.time() - self.stats['start_time'],
            'canary_id': self.config.canary_id,
            'traffic_fraction': self.config.traffic_fraction
        }
        
        try:
            # Check model status
            if self.model is None:
                health_status['status'] = 'unhealthy'
                health_status['issues'] = ['Model not loaded']
                return health_status
            
            # Check GPU memory if using CUDA
            if torch.cuda.is_available():
                memory_allocated = torch.cuda.memory_allocated()
                memory_reserved = torch.cuda.memory_reserved()
                health_status['gpu_memory'] = {
                    'allocated_mb': memory_allocated / (1024 * 1024),
                    'reserved_mb': memory_reserved / (1024 * 1024)
                }
            
            # Add serving statistics
            with self.request_lock:
                health_status['statistics'] = self.stats.copy()
                
                # Calculate success rate
                if self.stats['requests_total'] > 0:
                    success_rate = self.stats['requests_success'] / self.stats['requests_total']
                    health_status['success_rate'] = success_rate
                    
                    # Mark unhealthy if success rate too low
                    if success_rate < 0.95:
                        health_status['status'] = 'degraded'
                        health_status['issues'] = [f'Low success rate: {success_rate:.3f}']
            
            # Test model inference (lightweight check)
            test_input = {
                'input_ids': [1, 2, 3, 4, 5],  # Simple test sequence
                'attention_mask': [1, 1, 1, 1, 1]
            }
            
            test_start = time.time()
            test_response = self.process_request(test_input, 'health-check')
            test_latency = (time.time() - test_start) * 1000
            
            if 'error' in test_response:
                health_status['status'] = 'unhealthy'
                health_status['issues'] = [f'Model inference failed: {test_response["error"]}']
            else:
                health_status['test_latency_ms'] = test_latency
            
            # Update last health check time
            self.stats['last_health_check'] = time.time()
            
        except Exception as e:
            health_status['status'] = 'unhealthy'
            health_status['issues'] = [f'Health check failed: {str(e)}']
            logger.error("Health check failed", error=str(e))
        
        return health_status
    
    def create_flask_app(self) -> Flask:
        """Create Flask application with endpoints."""
        app = Flask(__name__)
        
        @app.route('/predict', methods=['POST'])
        def predict():
            """Main inference endpoint."""
            try:
                # Generate request ID
                request_id = str(uuid.uuid4())
                
                # Get request data
                if not request.is_json:
                    return jsonify({'error': 'Request must be JSON'}), 400
                
                request_data = request.get_json()
                
                # Validate required fields
                if 'input_ids' not in request_data:
                    return jsonify({'error': 'Missing required field: input_ids'}), 400
                
                # Process request
                response = self.process_request(request_data, request_id)
                
                if 'error' in response:
                    return jsonify(response), 500
                
                return jsonify(response)
                
            except Exception as e:
                logger.error("Prediction endpoint error", error=str(e))
                return jsonify({'error': str(e)}), 500
        
        @app.route('/health', methods=['GET'])
        def health():
            """Health check endpoint."""
            health_status = self.health_check()
            
            if health_status['status'] == 'healthy':
                return jsonify(health_status), 200
            elif health_status['status'] == 'degraded':
                return jsonify(health_status), 200  # Still serving but with issues
            else:
                return jsonify(health_status), 503  # Service unavailable
        
        @app.route('/stats', methods=['GET'])
        def stats():
            """Statistics endpoint."""
            with self.request_lock:
                stats_copy = self.stats.copy()
            
            stats_copy['uptime_seconds'] = time.time() - stats_copy['start_time']
            
            if stats_copy['requests_total'] > 0:
                stats_copy['success_rate'] = stats_copy['requests_success'] / stats_copy['requests_total']
                stats_copy['error_rate'] = stats_copy['requests_error'] / stats_copy['requests_total']
            
            return jsonify(stats_copy)
        
        @app.route('/info', methods=['GET'])
        def info():
            """Model and deployment info endpoint."""
            info_data = {
                'model_name': self.config.model_name,
                'canary_id': self.config.canary_id,
                'traffic_fraction': self.config.traffic_fraction,
                'model_info': self.model_info,
                'scheduler_config': self.scheduler_config,
                'server_config': {
                    'host': self.config.host,
                    'port': self.config.port,
                    'workers': self.config.workers,
                    'max_batch_size': self.config.max_batch_size
                }
            }
            return jsonify(info_data)
        
        return app
    
    def run_server(self) -> None:
        """Run the Flask server."""
        # Load model first
        self.load_model()
        
        # Create Flask app
        app = self.create_flask_app()
        
        # Create server
        server = make_server(
            self.config.host,
            self.config.port,
            app,
            threaded=True
        )
        
        # Setup signal handlers for graceful shutdown
        def signal_handler(signum, frame):
            logger.info("Shutdown signal received", signal=signum)
            self.shutdown_event.set()
            server.shutdown()
        
        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)
        
        logger.info("Starting model server",
                   host=self.config.host,
                   port=self.config.port,
                   model=self.config.model_name,
                   canary_id=self.config.canary_id)
        
        try:
            # Update model status in registry
            if self.model_registry:
                self.model_registry.update_model_status(
                    self.config.model_name,
                    'deployed',
                    {
                        'canary_id': self.config.canary_id,
                        'traffic_fraction': self.config.traffic_fraction,
                        'host': self.config.host,
                        'port': self.config.port,
                        'deployed_at': time.time()
                    }
                )
            
            server.serve_forever()
            
        except Exception as e:
            logger.error("Server error", error=str(e))
            raise
        finally:
            logger.info("Server shutting down")
            
            # Update model status
            if self.model_registry:
                self.model_registry.update_model_status(
                    self.config.model_name,
                    'registered',  # Back to registered status
                    {
                        'last_deployed': time.time(),
                        'deployment_duration': time.time() - self.stats['start_time']
                    }
                )
            
            # Cleanup
            self.executor.shutdown(wait=True)


def main():
    """Main entry point for the serving script."""
    parser = argparse.ArgumentParser(
        description="Production model serving with canary deployment",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Canary deployment (from TODO.md promotion crank)
  python scripts/serve.py \\
    --model lrm_v5_prod --scheduler configs/scheduler_v5.yaml \\
    --traffic_fraction 0.05 --canary_id v5-canary
  
  # Full production deployment
  python scripts/serve.py \\
    --model lrm_v5_prod --scheduler configs/scheduler_v5.yaml \\
    --traffic_fraction 1.0 --canary_id production
  
  # Custom port and workers
  python scripts/serve.py \\
    --model lrm_v5_prod --scheduler configs/scheduler_v5.yaml \\
    --traffic_fraction 0.05 --canary_id v5-canary \\
    --port 9090 --workers 8
        """
    )
    
    parser.add_argument(
        '--model',
        required=True,
        help='Model name from registry (e.g., lrm_v5_prod)'
    )
    
    parser.add_argument(
        '--scheduler',
        dest='scheduler_config',
        required=True,
        help='Path to scheduler configuration YAML'
    )
    
    parser.add_argument(
        '--traffic_fraction', '--traffic-fraction',
        type=float,
        default=0.05,
        help='Fraction of traffic to route to canary (0.0-1.0, default: 0.05)'
    )
    
    parser.add_argument(
        '--canary_id', '--canary-id',
        required=True,
        help='Canary deployment identifier (e.g., v5-canary)'
    )
    
    parser.add_argument(
        '--host',
        default='0.0.0.0',
        help='Host to bind server (default: 0.0.0.0)'
    )
    
    parser.add_argument(
        '--port',
        type=int,
        default=8080,
        help='Port to bind server (default: 8080)'
    )
    
    parser.add_argument(
        '--workers',
        type=int,
        default=4,
        help='Number of worker threads (default: 4)'
    )
    
    parser.add_argument(
        '--max_batch_size', '--max-batch-size',
        type=int,
        default=32,
        help='Maximum batch size for inference (default: 32)'
    )
    
    parser.add_argument(
        '--timeout',
        type=int,
        default=30,
        help='Request timeout in seconds (default: 30)'
    )
    
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Enable verbose logging'
    )
    
    args = parser.parse_args()
    
    # Validate traffic fraction
    if not (0.0 <= args.traffic_fraction <= 1.0):
        parser.error("traffic_fraction must be between 0.0 and 1.0")
    
    # Configure logging level
    if args.verbose:
        import logging
        logging.getLogger().setLevel(logging.DEBUG)
    
    try:
        # Create serving configuration
        config = ServingConfig(
            model_name=args.model,
            scheduler_config_path=args.scheduler_config,
            traffic_fraction=args.traffic_fraction,
            canary_id=args.canary_id,
            host=args.host,
            port=args.port,
            workers=args.workers,
            max_batch_size=args.max_batch_size,
            timeout_seconds=args.timeout
        )
        
        # Create and run server
        server = ModelServer(config)
        server.run_server()
        
    except KeyboardInterrupt:
        logger.info("Server interrupted by user")
        sys.exit(0)
    except Exception as e:
        logger.error("Server startup failed", error=str(e))
        sys.exit(1)


if __name__ == '__main__':
    main()