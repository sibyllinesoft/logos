"""
Core DSL Primitives for ARC Grid Manipulation

This module implements the fundamental operations for working with ARC grids,
including object segmentation, geometric transformations, and spatial reasoning.
All primitives operate on integer grids where values 0-9 represent colors.
"""

from typing import List, Dict, Any, Tuple, Optional, Callable
import numpy as np
from ..segmenter.components import find_connected_components


def segment(grid: np.ndarray, method: str = 'color') -> List[Dict[str, Any]]:
    """
    Segment grid into distinct objects based on connectivity or other criteria.
    
    Args:
        grid: Input grid (2D numpy array of integers 0-9)
        method: Segmentation method ('color', 'shape', 'boundary')
        
    Returns:
        List of object dictionaries containing mask, bbox, properties
    """
    if method == 'color':
        return find_connected_components(grid)
    elif method == 'shape':
        # TODO: Implement shape-based segmentation
        return find_connected_components(grid)
    elif method == 'boundary':
        # TODO: Implement boundary-based segmentation  
        return find_connected_components(grid)
    else:
        raise ValueError(f"Unknown segmentation method: {method}")


def components(grid: np.ndarray, color: Optional[int] = None) -> List[Dict[str, Any]]:
    """
    Find connected components of specified color or all non-zero colors.
    
    Args:
        grid: Input grid
        color: Specific color to segment (None for all non-zero)
        
    Returns:
        List of component objects
    """
    if color is not None:
        # Filter grid to only the specified color
        filtered_grid = np.where(grid == color, color, 0)
        return find_connected_components(filtered_grid)
    else:
        return find_connected_components(grid)


def bbox(obj: Dict[str, Any]) -> Tuple[int, int, int, int]:
    """
    Get bounding box coordinates of an object.
    
    Args:
        obj: Object dictionary with 'mask' or 'points' key
        
    Returns:
        Tuple (min_row, min_col, max_row, max_col)
    """
    if 'bbox' in obj:
        return obj['bbox']
    elif 'points' in obj:
        points = obj['points']
        if len(points) == 0:
            return (0, 0, 0, 0)
        rows, cols = zip(*points)
        return (min(rows), min(cols), max(rows), max(cols))
    elif 'mask' in obj:
        mask = obj['mask']
        rows, cols = np.where(mask)
        if len(rows) == 0:
            return (0, 0, 0, 0)
        return (min(rows), min(cols), max(rows), max(cols))
    else:
        raise ValueError("Object must have 'mask', 'points', or 'bbox' key")


def centroid(obj: Dict[str, Any]) -> Tuple[float, float]:
    """
    Calculate the centroid (center of mass) of an object.
    
    Args:
        obj: Object dictionary
        
    Returns:
        Tuple (center_row, center_col) as floats
    """
    if 'centroid' in obj:
        return obj['centroid']
    elif 'points' in obj:
        points = obj['points']
        if len(points) == 0:
            return (0.0, 0.0)
        rows, cols = zip(*points)
        return (sum(rows) / len(rows), sum(cols) / len(cols))
    elif 'mask' in obj:
        mask = obj['mask']
        rows, cols = np.where(mask)
        if len(rows) == 0:
            return (0.0, 0.0)
        return (np.mean(rows), np.mean(cols))
    else:
        raise ValueError("Object must have 'mask' or 'points' key")


def size(obj: Dict[str, Any]) -> int:
    """
    Get the size (number of pixels) of an object.
    
    Args:
        obj: Object dictionary
        
    Returns:
        Number of pixels in the object
    """
    if 'size' in obj:
        return obj['size']
    elif 'points' in obj:
        return len(obj['points'])
    elif 'mask' in obj:
        return np.sum(obj['mask'])
    else:
        raise ValueError("Object must have 'mask' or 'points' key")


def argmax(objects: List[Dict[str, Any]], key: str) -> Dict[str, Any]:
    """
    Find object with maximum value for given property.
    
    Args:
        objects: List of object dictionaries
        key: Property to maximize ('size', 'area', etc.)
        
    Returns:
        Object with maximum value for the given key
    """
    if not objects:
        raise ValueError("Empty object list")
    
    if key == 'size':
        return max(objects, key=lambda obj: size(obj))
    elif key in ['area']:
        return max(objects, key=lambda obj: size(obj))  # Size and area are equivalent
    elif key in objects[0]:
        return max(objects, key=lambda obj: obj[key])
    else:
        raise ValueError(f"Unknown key: {key}")


def map_colors(grid: np.ndarray, color_map: Dict[int, int]) -> np.ndarray:
    """
    Apply color mapping to grid.
    
    Args:
        grid: Input grid
        color_map: Dictionary mapping old colors to new colors
        
    Returns:
        Grid with colors mapped according to color_map
    """
    result = grid.copy()
    for old_color, new_color in color_map.items():
        result[grid == old_color] = new_color
    return result


def mirror(grid: np.ndarray, axis: str) -> np.ndarray:
    """
    Mirror grid along specified axis.
    
    Args:
        grid: Input grid
        axis: 'horizontal', 'vertical', or 'both'
        
    Returns:
        Mirrored grid
    """
    if axis == 'horizontal':
        return np.fliplr(grid)
    elif axis == 'vertical':
        return np.flipud(grid)
    elif axis == 'both':
        return np.flipud(np.fliplr(grid))
    else:
        raise ValueError(f"Unknown axis: {axis}")


def rotate(grid: np.ndarray, angle: int) -> np.ndarray:
    """
    Rotate grid by specified angle.
    
    Args:
        grid: Input grid
        angle: Rotation angle (90, 180, 270 degrees)
        
    Returns:
        Rotated grid
    """
    if angle == 90:
        return np.rot90(grid, k=1)
    elif angle == 180:
        return np.rot90(grid, k=2)
    elif angle == 270:
        return np.rot90(grid, k=3)
    else:
        raise ValueError(f"Unsupported rotation angle: {angle}")


def translate(grid: np.ndarray, offset: Tuple[int, int], 
              fill_value: int = 0) -> np.ndarray:
    """
    Translate (shift) grid by given offset.
    
    Args:
        grid: Input grid
        offset: (row_offset, col_offset) tuple
        fill_value: Value to fill empty areas
        
    Returns:
        Translated grid
    """
    rows, cols = grid.shape
    row_offset, col_offset = offset
    
    result = np.full_like(grid, fill_value)
    
    # Calculate valid region bounds
    src_r_start = max(0, -row_offset)
    src_r_end = min(rows, rows - row_offset)
    src_c_start = max(0, -col_offset)
    src_c_end = min(cols, cols - col_offset)
    
    dst_r_start = max(0, row_offset)
    dst_r_end = dst_r_start + (src_r_end - src_r_start)
    dst_c_start = max(0, col_offset)
    dst_c_end = dst_c_start + (src_c_end - src_c_start)
    
    result[dst_r_start:dst_r_end, dst_c_start:dst_c_end] = \
        grid[src_r_start:src_r_end, src_c_start:src_c_end]
    
    return result


def grow(grid: np.ndarray, mask: np.ndarray, steps: int = 1) -> np.ndarray:
    """
    Grow/dilate regions specified by mask.
    
    Args:
        grid: Input grid
        mask: Boolean mask of regions to grow
        steps: Number of growth iterations
        
    Returns:
        Grid with grown regions
    """
    from scipy import ndimage
    
    grown_mask = mask.copy()
    for _ in range(steps):
        grown_mask = ndimage.binary_dilation(grown_mask)
    
    result = grid.copy()
    # TODO: Define how to assign colors to grown regions
    # For now, use the most common color from the original mask
    if np.any(mask):
        original_colors = grid[mask]
        most_common_color = np.bincount(original_colors).argmax()
        result[grown_mask & ~mask] = most_common_color
    
    return result


def fill(grid: np.ndarray, obj: Dict[str, Any], color: int) -> np.ndarray:
    """
    Fill object region with specified color.
    
    Args:
        grid: Input grid
        obj: Object to fill
        color: Color to fill with
        
    Returns:
        Grid with object filled
    """
    result = grid.copy()
    
    if 'mask' in obj:
        result[obj['mask']] = color
    elif 'points' in obj:
        for r, c in obj['points']:
            result[r, c] = color
    else:
        raise ValueError("Object must have 'mask' or 'points' key")
    
    return result


def rle_encode(grid: np.ndarray) -> List[Tuple[int, int]]:
    """
    Run-length encode a grid row-wise.
    
    Args:
        grid: Input grid
        
    Returns:
        List of (value, count) tuples
    """
    flat = grid.flatten()
    if len(flat) == 0:
        return []
    
    result = []
    current_val = flat[0]
    current_count = 1
    
    for val in flat[1:]:
        if val == current_val:
            current_count += 1
        else:
            result.append((current_val, current_count))
            current_val = val
            current_count = 1
    
    result.append((current_val, current_count))
    return result


def contour(obj: Dict[str, Any]) -> List[Tuple[int, int]]:
    """
    Extract contour points of an object.
    
    Args:
        obj: Object dictionary with mask
        
    Returns:
        List of (row, col) points on the object boundary
    """
    if 'mask' not in obj:
        raise ValueError("Object must have 'mask' key for contour extraction")
    
    from scipy import ndimage
    
    mask = obj['mask']
    # Find boundary by subtracting eroded mask from original
    eroded = ndimage.binary_erosion(mask)
    boundary = mask & ~eroded
    
    return list(zip(*np.where(boundary)))


def compose(*operations) -> Callable:
    """
    Compose multiple operations into a single function.
    
    Args:
        operations: Sequence of functions to compose
        
    Returns:
        Composed function that applies operations in sequence
    """
    def composed_fn(grid):
        result = grid
        for op in operations:
            result = op(result)
        return result
    
    return composed_fn


# Dictionary mapping operation names to functions for program execution
PRIMITIVES = {
    'segment': segment,
    'components': components,
    'bbox': bbox,
    'centroid': centroid,
    'size': size,
    'argmax': argmax,
    'map_colors': map_colors,
    'mirror': mirror,
    'rotate': rotate,
    'translate': translate,
    'grow': grow,
    'fill': fill,
    'rle_encode': rle_encode,
    'contour': contour,
    'compose': compose,
}


# Export all primitive functions
__all__ = [
    'segment', 'components', 'bbox', 'centroid', 'size', 'argmax',
    'map_colors', 'mirror', 'rotate', 'translate', 'grow', 'fill',
    'rle_encode', 'contour', 'compose', 'PRIMITIVES'
]