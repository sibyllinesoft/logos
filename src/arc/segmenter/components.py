"""
Connected Component Analysis for ARC Grids

This module provides object detection through connected component analysis,
identifying coherent regions in ARC grids based on color connectivity
and geometric properties.
"""

from typing import List, Dict, Any, Tuple, Optional
import numpy as np
from scipy import ndimage
from collections import deque


def find_connected_components(grid: np.ndarray, 
                            connectivity: int = 4,
                            background: int = 0) -> List[Dict[str, Any]]:
    """
    Find connected components in grid, treating background as empty space.
    
    Args:
        grid: Input grid (2D numpy array)
        connectivity: 4 or 8-connected neighborhood
        background: Background color to ignore (typically 0)
        
    Returns:
        List of object dictionaries with properties
    """
    if grid.size == 0:
        return []
    
    components = []
    visited = np.zeros_like(grid, dtype=bool)
    
    # Get connectivity structure
    if connectivity == 4:
        structure = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
    else:  # 8-connected
        structure = np.array([[1, 1, 1], [1, 1, 1], [1, 1, 1]], dtype=bool)
    
    # Process each unique color (except background)
    unique_colors = np.unique(grid)
    for color in unique_colors:
        if color == background:
            continue
            
        # Create binary mask for this color
        color_mask = (grid == color)
        
        # Find connected components for this color
        labeled, num_features = ndimage.label(color_mask, structure)
        
        for label in range(1, num_features + 1):
            component_mask = (labeled == label)
            
            # Extract object properties
            obj = extract_object_properties(grid, component_mask, color)
            components.append(obj)
    
    # Sort by size (largest first) for consistent ordering
    components.sort(key=lambda x: x['size'], reverse=True)
    
    return components


def extract_object_properties(grid: np.ndarray, mask: np.ndarray, 
                            color: int) -> Dict[str, Any]:
    """
    Extract comprehensive properties of a connected component.
    
    Args:
        grid: Original grid
        mask: Boolean mask of the component
        color: Color of the component
        
    Returns:
        Dictionary of object properties
    """
    # Get coordinates of all pixels in component
    rows, cols = np.where(mask)
    points = list(zip(rows.tolist(), cols.tolist()))
    
    if not points:
        return {
            'mask': mask,
            'points': points,
            'color': color,
            'size': 0,
            'bbox': (0, 0, 0, 0),
            'centroid': (0.0, 0.0),
        }
    
    # Basic properties
    size = len(points)
    bbox = (int(np.min(rows)), int(np.min(cols)), 
            int(np.max(rows)), int(np.max(cols)))
    centroid = (float(np.mean(rows)), float(np.mean(cols)))
    
    # Geometric properties
    width = bbox[3] - bbox[1] + 1
    height = bbox[2] - bbox[0] + 1
    aspect_ratio = width / height if height > 0 else 1.0
    
    # Density and compactness
    bounding_area = width * height
    density = size / bounding_area if bounding_area > 0 else 0.0
    
    # Perimeter (approximate using boundary pixels)
    boundary_mask = mask & ~ndimage.binary_erosion(mask)
    perimeter = np.sum(boundary_mask)
    compactness = (4 * np.pi * size) / (perimeter ** 2) if perimeter > 0 else 0.0
    
    return {
        'mask': mask,
        'points': points,
        'color': color,
        'size': size,
        'bbox': bbox,
        'centroid': centroid,
        'width': width,
        'height': height,
        'aspect_ratio': aspect_ratio,
        'density': density,
        'perimeter': perimeter,
        'compactness': compactness,
    }


def segment_by_color(grid: np.ndarray, 
                    connectivity: int = 4,
                    background: int = 0) -> Dict[int, List[Dict[str, Any]]]:
    """
    Segment grid by color, returning components grouped by color.
    
    Args:
        grid: Input grid
        connectivity: 4 or 8-connected neighborhood
        background: Background color to ignore
        
    Returns:
        Dictionary mapping colors to lists of components
    """
    components_by_color = {}
    
    unique_colors = np.unique(grid)
    for color in unique_colors:
        if color == background:
            continue
            
        color_mask = (grid == color)
        
        # Find components for this color
        if connectivity == 4:
            structure = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
        else:
            structure = np.array([[1, 1, 1], [1, 1, 1], [1, 1, 1]], dtype=bool)
            
        labeled, num_features = ndimage.label(color_mask, structure)
        
        color_components = []
        for label in range(1, num_features + 1):
            component_mask = (labeled == label)
            obj = extract_object_properties(grid, component_mask, color)
            color_components.append(obj)
        
        # Sort by size
        color_components.sort(key=lambda x: x['size'], reverse=True)
        components_by_color[color] = color_components
    
    return components_by_color


def merge_nearby_components(components: List[Dict[str, Any]], 
                          max_distance: float = 1.0) -> List[Dict[str, Any]]:
    """
    Merge components that are close to each other.
    
    Args:
        components: List of component objects
        max_distance: Maximum distance between centroids to merge
        
    Returns:
        List of merged components
    """
    if len(components) <= 1:
        return components
    
    merged = []
    used = set()
    
    for i, comp1 in enumerate(components):
        if i in used:
            continue
            
        # Start a new merged component
        merge_group = [comp1]
        used.add(i)
        
        # Find nearby components to merge
        for j, comp2 in enumerate(components[i+1:], i+1):
            if j in used:
                continue
                
            # Calculate distance between centroids
            c1 = comp1['centroid']
            c2 = comp2['centroid']
            distance = np.sqrt((c1[0] - c2[0])**2 + (c1[1] - c2[1])**2)
            
            if distance <= max_distance and comp1['color'] == comp2['color']:
                merge_group.append(comp2)
                used.add(j)
        
        # Merge components in group
        if len(merge_group) == 1:
            merged.append(comp1)
        else:
            merged_comp = merge_component_group(merge_group)
            merged.append(merged_comp)
    
    return merged


def merge_component_group(components: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Merge multiple components into a single component.
    
    Args:
        components: List of components to merge
        
    Returns:
        Merged component object
    """
    if not components:
        return {}
    
    if len(components) == 1:
        return components[0]
    
    # Combine all points and masks
    all_points = []
    combined_mask = None
    color = components[0]['color']
    
    for comp in components:
        all_points.extend(comp['points'])
        if combined_mask is None:
            combined_mask = comp['mask'].copy()
        else:
            combined_mask = combined_mask | comp['mask']
    
    # Recalculate properties for merged component
    if all_points:
        rows, cols = zip(*all_points)
        size = len(all_points)
        bbox = (int(min(rows)), int(min(cols)), 
                int(max(rows)), int(max(cols)))
        centroid = (float(np.mean(rows)), float(np.mean(cols)))
        
        # Other geometric properties
        width = bbox[3] - bbox[1] + 1
        height = bbox[2] - bbox[0] + 1
        aspect_ratio = width / height if height > 0 else 1.0
        
        return {
            'mask': combined_mask,
            'points': all_points,
            'color': color,
            'size': size,
            'bbox': bbox,
            'centroid': centroid,
            'width': width,
            'height': height,
            'aspect_ratio': aspect_ratio,
        }
    
    return components[0]  # Fallback


def filter_components(components: List[Dict[str, Any]], 
                     min_size: int = 1,
                     max_size: Optional[int] = None,
                     colors: Optional[List[int]] = None) -> List[Dict[str, Any]]:
    """
    Filter components by size and color criteria.
    
    Args:
        components: List of components
        min_size: Minimum component size
        max_size: Maximum component size (None for no limit)
        colors: Allowed colors (None for all colors)
        
    Returns:
        Filtered list of components
    """
    filtered = []
    
    for comp in components:
        # Size filter
        if comp['size'] < min_size:
            continue
        if max_size is not None and comp['size'] > max_size:
            continue
            
        # Color filter
        if colors is not None and comp['color'] not in colors:
            continue
            
        filtered.append(comp)
    
    return filtered


def get_largest_component(components: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Get the largest component by size."""
    if not components:
        return None
    return max(components, key=lambda x: x['size'])


def get_components_by_color(components: List[Dict[str, Any]], 
                          color: int) -> List[Dict[str, Any]]:
    """Get all components of specified color."""
    return [comp for comp in components if comp['color'] == color]


__all__ = [
    'find_connected_components', 'extract_object_properties', 
    'segment_by_color', 'merge_nearby_components', 'merge_component_group',
    'filter_components', 'get_largest_component', 'get_components_by_color'
]