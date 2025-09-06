"""
Geometric Features and Symmetry Analysis for ARC Objects

This module extracts high-level features from segmented objects including
symmetries, spatial relationships, and geometric properties that are
commonly relevant for ARC reasoning tasks.
"""

from typing import List, Dict, Any, Tuple, Optional, Set
import numpy as np
from scipy import ndimage
import math


def detect_symmetries(obj: Dict[str, Any]) -> Dict[str, bool]:
    """
    Detect symmetries in an object.
    
    Args:
        obj: Object dictionary with mask
        
    Returns:
        Dictionary of symmetry types and whether they exist
    """
    if 'mask' not in obj:
        return {}
    
    mask = obj['mask']
    symmetries = {}
    
    # Vertical symmetry (mirror across vertical axis)
    symmetries['vertical'] = has_vertical_symmetry(mask)
    
    # Horizontal symmetry (mirror across horizontal axis)  
    symmetries['horizontal'] = has_horizontal_symmetry(mask)
    
    # 90-degree rotational symmetry
    symmetries['rotational_90'] = has_rotational_symmetry(mask, 90)
    
    # 180-degree rotational symmetry
    symmetries['rotational_180'] = has_rotational_symmetry(mask, 180)
    
    # 4-fold rotational symmetry
    symmetries['rotational_4fold'] = has_rotational_symmetry(mask, 90) and \
                                    has_rotational_symmetry(mask, 180)
    
    # Point symmetry (combination of both mirror symmetries)
    symmetries['point'] = symmetries['vertical'] and symmetries['horizontal']
    
    return symmetries


def has_vertical_symmetry(mask: np.ndarray, tolerance: float = 0.1) -> bool:
    """Check if mask has vertical mirror symmetry."""
    if mask.shape[1] <= 1:
        return True
    
    # Get bounding box to focus on object region
    rows, cols = np.where(mask)
    if len(rows) == 0:
        return True
    
    min_row, max_row = min(rows), max(rows)
    min_col, max_col = min(cols), max(cols)
    
    # Extract object region
    obj_mask = mask[min_row:max_row+1, min_col:max_col+1]
    
    # Check symmetry around vertical center
    flipped = np.fliplr(obj_mask)
    
    # Allow some tolerance for imperfect symmetry
    diff_pixels = np.sum(obj_mask != flipped)
    total_pixels = np.sum(obj_mask)
    
    if total_pixels == 0:
        return True
    
    error_rate = diff_pixels / (2 * total_pixels)  # Divide by 2 since we count each diff twice
    return error_rate <= tolerance


def has_horizontal_symmetry(mask: np.ndarray, tolerance: float = 0.1) -> bool:
    """Check if mask has horizontal mirror symmetry."""
    if mask.shape[0] <= 1:
        return True
    
    # Get bounding box
    rows, cols = np.where(mask)
    if len(rows) == 0:
        return True
    
    min_row, max_row = min(rows), max(rows)
    min_col, max_col = min(cols), max(cols)
    
    # Extract object region
    obj_mask = mask[min_row:max_row+1, min_col:max_col+1]
    
    # Check symmetry around horizontal center
    flipped = np.flipud(obj_mask)
    
    # Allow some tolerance
    diff_pixels = np.sum(obj_mask != flipped)
    total_pixels = np.sum(obj_mask)
    
    if total_pixels == 0:
        return True
    
    error_rate = diff_pixels / (2 * total_pixels)
    return error_rate <= tolerance


def has_rotational_symmetry(mask: np.ndarray, angle: int, 
                          tolerance: float = 0.1) -> bool:
    """Check if mask has rotational symmetry at given angle."""
    if np.sum(mask) == 0:
        return True
    
    # Get object bounding box
    rows, cols = np.where(mask)
    min_row, max_row = min(rows), max(rows)
    min_col, max_col = min(cols), max(cols)
    
    # Extract square region around object center for rotation
    center_row = (min_row + max_row) // 2
    center_col = (min_col + max_col) // 2
    
    max_dim = max(max_row - min_row, max_col - min_col)
    pad = max_dim // 2 + 1
    
    # Create padded square region
    start_row = max(0, center_row - pad)
    end_row = min(mask.shape[0], center_row + pad + 1)
    start_col = max(0, center_col - pad)  
    end_col = min(mask.shape[1], center_col + pad + 1)
    
    square_mask = mask[start_row:end_row, start_col:end_col]
    
    # Rotate and compare
    if angle == 90:
        rotated = np.rot90(square_mask, k=1)
    elif angle == 180:
        rotated = np.rot90(square_mask, k=2)
    elif angle == 270:
        rotated = np.rot90(square_mask, k=3)
    else:
        return False  # Only support 90-degree multiples
    
    # Compare original and rotated
    diff_pixels = np.sum(square_mask != rotated)
    total_pixels = np.sum(square_mask)
    
    if total_pixels == 0:
        return True
    
    error_rate = diff_pixels / (2 * total_pixels)
    return error_rate <= tolerance


def extract_shape_features(obj: Dict[str, Any]) -> Dict[str, Any]:
    """
    Extract comprehensive shape features from an object.
    
    Args:
        obj: Object dictionary with mask and properties
        
    Returns:
        Dictionary of shape features
    """
    features = {}
    
    if 'mask' not in obj:
        return features
    
    mask = obj['mask']
    
    # Basic shape properties
    features.update(obj)  # Include existing properties
    
    # Symmetry features
    features['symmetries'] = detect_symmetries(obj)
    
    # Convexity
    features['convex_hull_area'], features['convexity'] = compute_convexity(mask)
    
    # Elongation and orientation
    features['elongation'], features['orientation'] = compute_elongation(mask)
    
    # Rectangularity
    features['rectangularity'] = compute_rectangularity(mask)
    
    # Circularity/roundness
    features['circularity'] = compute_circularity(mask)
    
    # Solidity (area / convex hull area)
    if features['convex_hull_area'] > 0:
        features['solidity'] = features['size'] / features['convex_hull_area']
    else:
        features['solidity'] = 0.0
    
    # Eccentricity
    features['eccentricity'] = compute_eccentricity(mask)
    
    return features


def compute_convexity(mask: np.ndarray) -> Tuple[float, float]:
    """Compute convex hull area and convexity ratio."""
    try:
        from scipy.spatial import ConvexHull
        
        # Get object points
        rows, cols = np.where(mask)
        if len(rows) < 3:
            return float(np.sum(mask)), 1.0
        
        points = np.column_stack((rows, cols))
        
        # Compute convex hull
        hull = ConvexHull(points)
        hull_area = hull.volume  # In 2D, volume gives area
        object_area = np.sum(mask)
        
        convexity = object_area / hull_area if hull_area > 0 else 1.0
        
        return hull_area, convexity
        
    except:
        # Fallback if ConvexHull fails
        object_area = float(np.sum(mask))
        return object_area, 1.0


def compute_elongation(mask: np.ndarray) -> Tuple[float, float]:
    """Compute elongation ratio and principal orientation."""
    # Get object points
    rows, cols = np.where(mask)
    if len(rows) < 2:
        return 1.0, 0.0
    
    # Center the coordinates
    center_row, center_col = np.mean(rows), np.mean(cols)
    centered_rows = rows - center_row
    centered_cols = cols - center_col
    
    # Compute covariance matrix
    cov_matrix = np.cov(centered_rows, centered_cols)
    
    # Get eigenvalues and eigenvectors
    eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
    
    # Sort by eigenvalue magnitude
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]
    
    # Elongation is ratio of major to minor axis
    if eigenvalues[1] > 0:
        elongation = eigenvalues[0] / eigenvalues[1]
    else:
        elongation = 1.0
    
    # Orientation is angle of principal eigenvector
    principal_vector = eigenvectors[:, 0]
    orientation = math.atan2(principal_vector[1], principal_vector[0])
    orientation = math.degrees(orientation)
    
    return elongation, orientation


def compute_rectangularity(mask: np.ndarray) -> float:
    """Compute how rectangular the object is."""
    # Get bounding box
    rows, cols = np.where(mask)
    if len(rows) == 0:
        return 0.0
    
    bbox_area = (max(rows) - min(rows) + 1) * (max(cols) - min(cols) + 1)
    object_area = np.sum(mask)
    
    return object_area / bbox_area if bbox_area > 0 else 0.0


def compute_circularity(mask: np.ndarray) -> float:
    """Compute circularity (4π * area / perimeter²)."""
    object_area = np.sum(mask)
    if object_area == 0:
        return 0.0
    
    # Approximate perimeter using boundary pixels
    boundary_mask = mask & ~ndimage.binary_erosion(mask)
    perimeter = np.sum(boundary_mask)
    
    if perimeter == 0:
        return 0.0
    
    circularity = (4 * math.pi * object_area) / (perimeter ** 2)
    return min(circularity, 1.0)  # Cap at 1.0


def compute_eccentricity(mask: np.ndarray) -> float:
    """Compute eccentricity of object's fitted ellipse."""
    # Get object points
    rows, cols = np.where(mask)
    if len(rows) < 5:  # Need at least 5 points for ellipse fitting
        return 0.0
    
    # Center coordinates
    center_row, center_col = np.mean(rows), np.mean(cols)
    centered_rows = rows - center_row
    centered_cols = cols - center_col
    
    # Compute covariance matrix
    cov_matrix = np.cov(centered_rows, centered_cols)
    
    # Get eigenvalues
    eigenvalues = np.linalg.eigvals(cov_matrix)
    eigenvalues = np.sort(eigenvalues)[::-1]  # Sort descending
    
    # Eccentricity from eigenvalues
    if eigenvalues[0] > 0:
        eccentricity = math.sqrt(1 - eigenvalues[1] / eigenvalues[0])
    else:
        eccentricity = 0.0
    
    return eccentricity


def analyze_spatial_relationships(components: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Analyze spatial relationships between components.
    
    Args:
        components: List of object components
        
    Returns:
        List of relationship dictionaries
    """
    relationships = []
    
    for i, obj1 in enumerate(components):
        for j, obj2 in enumerate(components[i+1:], i+1):
            rel = compute_pairwise_relationship(obj1, obj2)
            rel['object1_idx'] = i
            rel['object2_idx'] = j
            relationships.append(rel)
    
    return relationships


def compute_pairwise_relationship(obj1: Dict[str, Any], 
                                obj2: Dict[str, Any]) -> Dict[str, Any]:
    """Compute spatial relationship between two objects."""
    rel = {}
    
    # Centroids
    c1 = obj1['centroid']
    c2 = obj2['centroid']
    
    # Distance
    rel['distance'] = math.sqrt((c1[0] - c2[0])**2 + (c1[1] - c2[1])**2)
    
    # Relative direction
    rel['direction'] = compute_relative_direction(c1, c2)
    
    # Size relationship
    if obj2['size'] > 0:
        rel['size_ratio'] = obj1['size'] / obj2['size']
    else:
        rel['size_ratio'] = float('inf')
    
    # Bounding box overlap
    rel['bbox_overlap'] = compute_bbox_overlap(obj1['bbox'], obj2['bbox'])
    
    # Color similarity
    rel['same_color'] = (obj1['color'] == obj2['color'])
    
    # Shape similarity (using aspect ratio as proxy)
    rel['aspect_ratio_diff'] = abs(obj1.get('aspect_ratio', 1.0) - 
                                 obj2.get('aspect_ratio', 1.0))
    
    return rel


def compute_relative_direction(center1: Tuple[float, float], 
                             center2: Tuple[float, float]) -> str:
    """Compute relative direction from center1 to center2."""
    dr = center2[0] - center1[0]
    dc = center2[1] - center1[1]
    
    if abs(dr) < 0.5 and abs(dc) < 0.5:
        return 'same'
    
    angle = math.atan2(dr, dc)  # Note: row/col vs x/y
    angle_deg = math.degrees(angle)
    
    # Normalize to [0, 360)
    if angle_deg < 0:
        angle_deg += 360
    
    # Classify into 8 directions
    if angle_deg < 22.5 or angle_deg >= 337.5:
        return 'right'
    elif angle_deg < 67.5:
        return 'down-right'
    elif angle_deg < 112.5:
        return 'down' 
    elif angle_deg < 157.5:
        return 'down-left'
    elif angle_deg < 202.5:
        return 'left'
    elif angle_deg < 247.5:
        return 'up-left'
    elif angle_deg < 292.5:
        return 'up'
    else:
        return 'up-right'


def compute_bbox_overlap(bbox1: Tuple[int, int, int, int], 
                        bbox2: Tuple[int, int, int, int]) -> float:
    """Compute overlap ratio between two bounding boxes."""
    r1_min, c1_min, r1_max, c1_max = bbox1
    r2_min, c2_min, r2_max, c2_max = bbox2
    
    # Find intersection
    inter_r_min = max(r1_min, r2_min)
    inter_c_min = max(c1_min, c2_min)
    inter_r_max = min(r1_max, r2_max)
    inter_c_max = min(c1_max, c2_max)
    
    # Check if there's any overlap
    if inter_r_min > inter_r_max or inter_c_min > inter_c_max:
        return 0.0
    
    # Calculate areas
    inter_area = (inter_r_max - inter_r_min + 1) * (inter_c_max - inter_c_min + 1)
    area1 = (r1_max - r1_min + 1) * (c1_max - c1_min + 1)
    area2 = (r2_max - r2_min + 1) * (c2_max - c2_min + 1)
    
    # Return intersection over union (IoU)
    union_area = area1 + area2 - inter_area
    return inter_area / union_area if union_area > 0 else 0.0


def find_similar_objects(components: List[Dict[str, Any]], 
                        reference_obj: Dict[str, Any],
                        similarity_threshold: float = 0.8) -> List[Dict[str, Any]]:
    """Find objects similar to a reference object."""
    similar = []
    
    for obj in components:
        if obj is reference_obj:  # Skip self
            continue
            
        similarity = compute_object_similarity(reference_obj, obj)
        if similarity >= similarity_threshold:
            similar.append(obj)
    
    return similar


def compute_object_similarity(obj1: Dict[str, Any], obj2: Dict[str, Any]) -> float:
    """Compute similarity score between two objects (0-1)."""
    scores = []
    
    # Color similarity
    if obj1['color'] == obj2['color']:
        scores.append(1.0)
    else:
        scores.append(0.0)
    
    # Size similarity
    size1, size2 = obj1['size'], obj2['size']
    if size1 > 0 and size2 > 0:
        size_sim = min(size1, size2) / max(size1, size2)
        scores.append(size_sim)
    
    # Shape similarity (aspect ratio)
    ar1 = obj1.get('aspect_ratio', 1.0)
    ar2 = obj2.get('aspect_ratio', 1.0)
    ar_sim = min(ar1, ar2) / max(ar1, ar2)
    scores.append(ar_sim)
    
    # Symmetry similarity
    sym1 = obj1.get('symmetries', {})
    sym2 = obj2.get('symmetries', {})
    
    if sym1 and sym2:
        common_syms = 0
        total_syms = 0
        for sym_type in set(sym1.keys()) | set(sym2.keys()):
            total_syms += 1
            if sym1.get(sym_type, False) == sym2.get(sym_type, False):
                common_syms += 1
        
        if total_syms > 0:
            sym_sim = common_syms / total_syms
            scores.append(sym_sim)
    
    # Return average similarity
    return np.mean(scores) if scores else 0.0


__all__ = [
    'detect_symmetries', 'extract_shape_features', 'analyze_spatial_relationships',
    'compute_pairwise_relationship', 'find_similar_objects', 'compute_object_similarity',
    'has_vertical_symmetry', 'has_horizontal_symmetry', 'has_rotational_symmetry'
]