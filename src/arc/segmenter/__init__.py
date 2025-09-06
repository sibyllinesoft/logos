"""
Object Segmentation and Feature Extraction for ARC

This package provides tools for segmenting ARC grids into meaningful objects
and extracting their geometric and topological features. These capabilities
support the DSL by providing object-level abstractions.

Key components:
- components: Connected component analysis and object detection
- features: Geometric features, symmetries, and spatial relationships
"""

from . import components
from . import features

__all__ = ["components", "features"]