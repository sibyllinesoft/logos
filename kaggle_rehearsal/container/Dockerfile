
# Kaggle-compatible ARC-AGI-2 submission container
FROM gcr.io/kaggle-gpu-images/python:latest

# Set environment for reproducibility
ENV PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    DEBIAN_FRONTEND=noninteractive \
    KAGGLE_KERNEL_RUN_TYPE=Batch

# Install system dependencies (minimal for Kaggle)
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    && rm -rf /var/lib/apt/lists/*

# Create working directory
WORKDIR /kaggle/working

# Copy requirements (optimized for Kaggle)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY src/ src/
COPY *.py .
COPY configs/ configs/

# Create kaggle user (matches Kaggle environment)
RUN useradd -m -u 1000 kaggle
RUN chown -R kaggle:kaggle /kaggle
USER kaggle

# Set Python path
ENV PYTHONPATH=/kaggle/working/src:/kaggle/working

# Disable network access at application level
ENV KAGGLE_NO_INTERNET=1

# Entry point for ARC solver
ENTRYPOINT ["python", "kaggle_arc_solver.py"]
