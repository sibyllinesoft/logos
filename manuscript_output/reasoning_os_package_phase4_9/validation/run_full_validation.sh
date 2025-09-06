#!/bin/bash
set -e

echo "Running Reasoning OS Full Validation..."

echo "1. Running L24 Cross-Domain Validation..."
python -m src.l24_cross_domain_validation

echo "2. Running ψ-Disruption Recovery..."  
python -m src.psi_disruption_system

echo "3. Running Performance Benchmarks..."
python -m src.phase4_manuscript_generator

echo "✅ All validations complete!"