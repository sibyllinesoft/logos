# Tech Stack

## Core Technologies
- **Python 3.13+**: Main development language
- **PyTorch 2.0+**: Deep learning framework for LRM
- **Transformers 4.30+**: Hugging Face transformers library
- **NumPy/SciPy**: Scientific computing foundation
- **Pydantic 2.0+**: Data validation and settings management

## Development Tools
- **pytest**: Primary testing framework
- **structlog**: Structured logging
- **jsonlines**: JSONL data format handling
- **jsonschema**: Schema validation
- **click**: CLI interface construction
- **Docker**: Containerized development environment

## Data & ML Pipeline
- **pandas**: Data manipulation and analysis
- **matplotlib/seaborn**: Visualization (optional)
- **numba**: Performance optimization (optional)
- **YAML**: Configuration management

## Infrastructure
- **Docker**: Container-based deployment
- **GitHub Actions**: CI/CD pipeline
- **Quality Gates**: Comprehensive validation framework

## Project Structure
- `simulator/`: Core simulation and validation logic
- `spec/`: Formal specifications and type definitions
- `tests/`: Comprehensive test suites (contracts, properties, metamorphic)
- `scripts/`: Execution and automation scripts
- `artifacts/`: Generated outputs, metrics, reports
- `configs/`: Configuration files for different variants