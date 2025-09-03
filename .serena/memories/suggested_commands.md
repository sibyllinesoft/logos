# Suggested Commands

## Development Setup
```bash
# Install dependencies
pip install -r requirements.txt
pip install -r requirements-test.txt

# Docker setup (recommended)
docker build --target development -t csea:dev .
docker run --rm -it -v $(pwd):/home/agent/constrained-sexp-agent csea:dev bash
```

## Testing Commands
```bash
# Core contract tests
python -m pytest tests/contracts/ -v

# Property-based tests  
python -m pytest tests/properties/ -v

# Full test suite with coverage
python -m pytest tests/ -v --cov=simulator --cov=spec

# Run terminal tests
python run_terminal_tests.py
```

## Execution Commands
```bash
# Run specific variant
./scripts/run_variant.sh V1 --seed 1337 --budget dt=2000,d$=0.01 --episodes 100

# Docker variant execution
docker run --rm -v $(pwd)/artifacts:/home/agent/constrained-sexp-agent/artifacts \
  csea:dev ./scripts/run_variant.sh V1 --episodes 50
```

## Development Utilities
```bash
# Validate pipeline health
python scripts/validate_pipeline_health.py

# Run smoke tests
python scripts/run_smoke_tests.py

# Check CI locally
bash scripts/test_ci_locally.sh

# Generate training data
python scripts/generate_traces.py

# Validate data
python scripts/validate_teacher_data.py
```

## Quality Gates
```bash
# Run gatekeeper validation
python scripts/gatekeeper.py

# Enhanced gatekeeper
python scripts/enhanced_gatekeeper.py

# Version-specific gatekeepers
python scripts/gatekeeper_v4.py
python scripts/gatekeeper_v5.py
```

## Analysis & Debugging
```bash
# Check logs
tail -f artifacts/runs/V1_*/logs/run.log

# Minimal validation
python -c "from simulator.validator import BlackwellValidator; v = BlackwellValidator(); print('Validator OK')"

# Run toyworld directly
python simulator/toyworld.py

# Analyze datasets
python scripts/analyze_dataset.py
```