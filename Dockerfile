# Multi-stage Docker build for Constrained S-Expression Agent
# Ensures hermetic, reproducible execution environment

# Base stage with Python and system dependencies
FROM python:3.11-slim as base

# Set environment variables for reproducible builds
ENV PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    DEBIAN_FRONTEND=noninteractive

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    curl \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user for security
RUN useradd --create-home --shell /bin/bash agent
USER agent
WORKDIR /home/agent

# Development stage with additional tools
FROM base as development

USER root
RUN apt-get update && apt-get install -y --no-install-recommends \
    jq \
    vim \
    htop \
    && rm -rf /var/lib/apt/lists/*

USER agent

# Copy requirements first for better caching
COPY --chown=agent:agent requirements.txt ./
RUN pip install --user -r requirements.txt

# Copy source code
COPY --chown=agent:agent . ./constrained-sexp-agent/

# Set Python path
ENV PYTHONPATH="/home/agent/constrained-sexp-agent:${PYTHONPATH}"
WORKDIR /home/agent/constrained-sexp-agent

# Production stage (minimal)
FROM base as production

# Copy only necessary files
COPY --chown=agent:agent requirements.txt ./
RUN pip install --user -r requirements.txt

# Copy source code (excluding dev files)
COPY --chown=agent:agent spec/ ./constrained-sexp-agent/spec/
COPY --chown=agent:agent simulator/ ./constrained-sexp-agent/simulator/
COPY --chown=agent:agent scripts/ ./constrained-sexp-agent/scripts/
COPY --chown=agent:agent data/ ./constrained-sexp-agent/data/
COPY --chown=agent:agent infra/entrypoint.sh ./constrained-sexp-agent/

# Set up execution environment
ENV PYTHONPATH="/home/agent/constrained-sexp-agent:${PYTHONPATH}"
WORKDIR /home/agent/constrained-sexp-agent

# Make entrypoint executable
RUN chmod +x entrypoint.sh

# Create directories for artifacts
RUN mkdir -p artifacts/{metrics,plots,reports,witnesses,runs}

ENTRYPOINT ["./entrypoint.sh"]

# Test stage for CI
FROM development as test

# Install test dependencies
COPY --chown=agent:agent requirements-test.txt ./
RUN pip install --user -r requirements-test.txt

# Copy test files
COPY --chown=agent:agent tests/ ./constrained-sexp-agent/tests/

# Run tests by default
CMD ["python", "-m", "pytest", "tests/", "-v", "--tb=short"]