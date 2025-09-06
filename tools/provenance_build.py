#!/usr/bin/env python3
"""
Provenance Graph Builder for Contamination Protocol Step 6

Builds comprehensive provenance graph from XBOM/xrun files and manifests,
then classifies artifacts as tainted, unknown, or clean based on contamination rules.

Core functionality:
- Artifact discovery across entire repository
- Dependency graph construction from XBOM/xrun/manifest files
- Taint propagation algorithm following contamination protocol
- Classification export to CSV files with detailed reasoning
"""

import json
import csv
import os
import sys
import glob
from pathlib import Path
from typing import Dict, List, Set, Tuple, Optional, Any
from dataclasses import dataclass, field
from collections import defaultdict, deque
import hashlib
import logging
import networkx as nx
import yaml
import argparse
from datetime import datetime

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

@dataclass
class ArtifactNode:
    """Represents an artifact in the provenance graph"""
    path: str
    artifact_type: str  # 'dataset', 'model', 'metric', 'report', 'run', 'code'
    size: int = 0
    checksum: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_time: Optional[float] = None
    modified_time: Optional[float] = None

@dataclass 
class ProvenanceEdge:
    """Represents a dependency relationship in the graph"""
    source: str
    target: str
    edge_type: str  # 'produced_by', 'consumed', 'derived_from', 'imports'
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class ClassificationResult:
    """Classification result for an artifact"""
    artifact: str
    classification: str  # 'tainted', 'unknown', 'clean'
    reason: str
    confidence: float = 1.0
    taint_source: Optional[str] = None
    depth: int = 0  # Distance from original taint source

class ProvenanceGraphBuilder:
    """Main provenance graph builder and classifier"""
    
    def __init__(self, repo_root: str, denylist_path: str = ""):
        self.repo_root = Path(repo_root)
        self.graph = nx.DiGraph()
        self.artifacts: Dict[str, ArtifactNode] = {}
        self.classifications: Dict[str, ClassificationResult] = {}
        self.denylist_patterns = self._load_denylist(denylist_path)
        
        # Taint sources from protocol
        self.known_taint_sources = {
            'synthetic_generators', 'untrusted_imports', 'denylist_hits',
            'incomplete_lineage', 'external_sources'
        }
        
    def _load_denylist(self, denylist_path: str) -> Set[str]:
        """Load contamination denylist patterns"""
        patterns = set()
        if not denylist_path or not os.path.exists(denylist_path):
            # Default patterns from contamination protocol
            patterns = {
                'openai', 'anthropic', 'synthetic', 'generated', 'artificial',
                'gpt', 'claude', 'llm', 'language_model', 'chat', 'assistant'
            }
            logger.warning(f"Using default denylist patterns: {patterns}")
        else:
            try:
                with open(denylist_path) as f:
                    for line in f:
                        line = line.strip()
                        if line and not line.startswith('#'):
                            patterns.add(line.lower())
                logger.info(f"Loaded {len(patterns)} denylist patterns from {denylist_path}")
            except Exception as e:
                logger.error(f"Failed to load denylist: {e}")
                
        return patterns
    
    def discover_artifacts(self) -> Dict[str, ArtifactNode]:
        """Discover all artifacts in repository using comprehensive scanning"""
        logger.info(f"Discovering artifacts in {self.repo_root}")
        
        artifact_patterns = {
            'dataset': ['**/*.csv', '**/*.json', '**/*.jsonl', '**/*.parquet', '**/*.pkl', '**/*.npy'],
            'model': ['**/*.pt', '**/*.pth', '**/*.ckpt', '**/*.safetensors', '**/*.onnx', '**/*.h5'],
            'report': ['**/*.md', '**/*.html', '**/*.pdf', '**/report_*.txt'],
            'metric': ['**/metrics.json', '**/scores.json', '**/eval_*.json'],
            'run': ['**/run_*.json', '**/experiment_*.json', '**/logs/*.log'],
            'manifest': ['**/manifest.json', '**/*.xbom', '**/*.xrun'],
            'code': ['**/*.py', '**/*.sh', '**/*.yaml', '**/*.yml']
        }
        
        discovered = {}
        
        for artifact_type, patterns in artifact_patterns.items():
            for pattern in patterns:
                for path in self.repo_root.glob(pattern):
                    if path.is_file() and not self._should_skip_path(path):
                        rel_path = str(path.relative_to(self.repo_root))
                        
                        # Get file stats
                        stats = path.stat()
                        checksum = self._compute_checksum(path)
                        
                        artifact = ArtifactNode(
                            path=rel_path,
                            artifact_type=artifact_type,
                            size=stats.st_size,
                            checksum=checksum,
                            created_time=stats.st_ctime,
                            modified_time=stats.st_mtime,
                            metadata=self._extract_metadata(path, artifact_type)
                        )
                        
                        discovered[rel_path] = artifact
                        
        logger.info(f"Discovered {len(discovered)} artifacts")
        return discovered
    
    def _should_skip_path(self, path: Path) -> bool:
        """Check if path should be skipped during discovery"""
        skip_patterns = {
            '.git', '__pycache__', '.pytest_cache', 'node_modules',
            '.venv', 'venv', '.env', 'tmp', 'temp'
        }
        
        return any(pattern in str(path) for pattern in skip_patterns)
    
    def _compute_checksum(self, path: Path) -> str:
        """Compute SHA256 checksum of file"""
        try:
            hash_sha256 = hashlib.sha256()
            with open(path, "rb") as f:
                for chunk in iter(lambda: f.read(4096), b""):
                    hash_sha256.update(chunk)
            return hash_sha256.hexdigest()[:16]  # Shortened for readability
        except Exception as e:
            logger.warning(f"Failed to compute checksum for {path}: {e}")
            return ""
    
    def _extract_metadata(self, path: Path, artifact_type: str) -> Dict[str, Any]:
        """Extract metadata from artifact based on type"""
        metadata = {}
        
        try:
            if artifact_type in ['manifest', 'metric', 'run'] and path.suffix == '.json':
                with open(path) as f:
                    data = json.load(f)
                    metadata.update(data)
                    
            elif path.suffix in ['.yaml', '.yml']:
                with open(path) as f:
                    data = yaml.safe_load(f)
                    if isinstance(data, dict):
                        metadata.update(data)
                        
        except Exception as e:
            logger.debug(f"Failed to extract metadata from {path}: {e}")
            
        return metadata
    
    def build_dependency_graph(self):
        """Build dependency graph from XBOM/xrun files and manifests"""
        logger.info("Building dependency graph from manifests and logs")
        
        # First add all artifacts as nodes
        for artifact_path, artifact in self.artifacts.items():
            self.graph.add_node(artifact_path, **artifact.__dict__)
            
        # Process XBOM/xrun files for dependencies
        self._process_xbom_files()
        self._process_xrun_files()
        self._process_manifests()
        self._process_logs()
        self._infer_code_dependencies()
        
        logger.info(f"Built graph with {self.graph.number_of_nodes()} nodes and {self.graph.number_of_edges()} edges")
    
    def _process_xbom_files(self):
        """Process .xbom files for dependency information"""
        for xbom_path in self.repo_root.glob('**/*.xbom'):
            try:
                with open(xbom_path) as f:
                    data = json.load(f)
                    
                rel_path = str(xbom_path.relative_to(self.repo_root))
                
                # XBOM format dependencies
                if 'dependencies' in data:
                    for dep in data['dependencies']:
                        if isinstance(dep, dict) and 'path' in dep:
                            self.graph.add_edge(
                                dep['path'], rel_path,
                                edge_type='consumed',
                                metadata={'source': 'xbom', 'type': dep.get('type', 'unknown')}
                            )
                            
                if 'produces' in data:
                    for prod in data['produces']:
                        if isinstance(prod, str):
                            self.graph.add_edge(
                                rel_path, prod,
                                edge_type='produced_by',
                                metadata={'source': 'xbom'}
                            )
                            
            except Exception as e:
                logger.warning(f"Failed to process XBOM {xbom_path}: {e}")
    
    def _process_xrun_files(self):
        """Process .xrun files for execution dependencies"""
        for xrun_path in self.repo_root.glob('**/*.xrun'):
            try:
                with open(xrun_path) as f:
                    data = json.load(f)
                    
                rel_path = str(xrun_path.relative_to(self.repo_root))
                
                # Process inputs
                if 'inputs' in data:
                    for inp in data['inputs']:
                        if isinstance(inp, str):
                            self.graph.add_edge(
                                inp, rel_path,
                                edge_type='consumed',
                                metadata={'source': 'xrun', 'stage': 'input'}
                            )
                
                # Process outputs  
                if 'outputs' in data:
                    for out in data['outputs']:
                        if isinstance(out, str):
                            self.graph.add_edge(
                                rel_path, out,
                                edge_type='produced_by',
                                metadata={'source': 'xrun', 'stage': 'output'}
                            )
                            
                # Process command dependencies
                if 'command' in data:
                    command = data['command']
                    if isinstance(command, str):
                        self._extract_command_dependencies(command, rel_path)
                        
            except Exception as e:
                logger.warning(f"Failed to process xrun {xrun_path}: {e}")
    
    def _process_manifests(self):
        """Process manifest.json files for dependency information"""
        for manifest_path in self.repo_root.glob('**/manifest.json'):
            try:
                with open(manifest_path) as f:
                    data = json.load(f)
                    
                rel_path = str(manifest_path.relative_to(self.repo_root))
                
                # Standard manifest dependencies
                if 'files' in data:
                    for file_info in data['files']:
                        if isinstance(file_info, dict) and 'path' in file_info:
                            self.graph.add_edge(
                                file_info['path'], rel_path,
                                edge_type='consumed',
                                metadata={'source': 'manifest', 'type': file_info.get('type', 'file')}
                            )
                            
                # Process lineage information
                if 'lineage' in data:
                    lineage = data['lineage']
                    if 'sources' in lineage:
                        for source in lineage['sources']:
                            if isinstance(source, str):
                                self.graph.add_edge(
                                    source, rel_path,
                                    edge_type='derived_from',
                                    metadata={'source': 'manifest', 'lineage': True}
                                )
                                
            except Exception as e:
                logger.warning(f"Failed to process manifest {manifest_path}: {e}")
    
    def _process_logs(self):
        """Process log files for implicit dependencies"""
        log_patterns = ['**/*.log', '**/logs/*.txt']
        
        for pattern in log_patterns:
            for log_path in self.repo_root.glob(pattern):
                try:
                    rel_path = str(log_path.relative_to(self.repo_root))
                    
                    with open(log_path, 'r', encoding='utf-8', errors='ignore') as f:
                        content = f.read()
                        
                    # Extract file references from logs
                    file_refs = self._extract_file_references(content)
                    for ref in file_refs:
                        if ref in self.artifacts:
                            self.graph.add_edge(
                                ref, rel_path,
                                edge_type='consumed',
                                metadata={'source': 'log', 'inferred': True}
                            )
                            
                except Exception as e:
                    logger.debug(f"Failed to process log {log_path}: {e}")
    
    def _infer_code_dependencies(self):
        """Infer dependencies from code imports and references"""
        for artifact_path, artifact in self.artifacts.items():
            if artifact.artifact_type == 'code' and artifact_path.endswith('.py'):
                try:
                    full_path = self.repo_root / artifact_path
                    with open(full_path, 'r', encoding='utf-8') as f:
                        content = f.read()
                        
                    # Extract import statements and file references
                    imports = self._extract_python_imports(content)
                    file_refs = self._extract_file_references(content)
                    
                    # Add import edges
                    for imp in imports:
                        # Check against denylist
                        if any(pattern in imp.lower() for pattern in self.denylist_patterns):
                            self.graph.add_edge(
                                f"external_import:{imp}", artifact_path,
                                edge_type='imports',
                                metadata={'source': 'code', 'denylist_hit': True, 'import': imp}
                            )
                        else:
                            self.graph.add_edge(
                                f"external_import:{imp}", artifact_path,
                                edge_type='imports',
                                metadata={'source': 'code', 'import': imp}
                            )
                    
                    # Add file reference edges
                    for ref in file_refs:
                        if ref in self.artifacts:
                            self.graph.add_edge(
                                ref, artifact_path,
                                edge_type='consumed',
                                metadata={'source': 'code', 'inferred': True}
                            )
                            
                except Exception as e:
                    logger.debug(f"Failed to process code dependencies for {artifact_path}: {e}")
    
    def _extract_command_dependencies(self, command: str, source: str):
        """Extract file dependencies from command strings"""
        # Simple file reference extraction
        file_refs = self._extract_file_references(command)
        for ref in file_refs:
            if ref in self.artifacts:
                self.graph.add_edge(
                    ref, source,
                    edge_type='consumed',
                    metadata={'source': 'command', 'inferred': True}
                )
    
    def _extract_file_references(self, content: str) -> Set[str]:
        """Extract file path references from text content"""
        import re
        
        # Patterns for common file references
        patterns = [
            r'["\']([^"\']+\.[a-zA-Z0-9]{1,5})["\']',  # Quoted file paths
            r'(?:^|\s)([a-zA-Z0-9_./]+\.[a-zA-Z0-9]{1,5})(?:\s|$)',  # Unquoted paths
            r'(?:file|path)[:=]\s*["\']?([^"\'\\s]+)["\']?',  # Config-style paths
        ]
        
        refs = set()
        for pattern in patterns:
            matches = re.finditer(pattern, content, re.IGNORECASE | re.MULTILINE)
            for match in matches:
                path = match.group(1)
                # Normalize path
                if not path.startswith('/'):
                    # Try to resolve relative to repo root
                    normalized = str(Path(path).as_posix())
                    if normalized in self.artifacts:
                        refs.add(normalized)
                        
        return refs
    
    def _extract_python_imports(self, content: str) -> Set[str]:
        """Extract Python import statements"""
        import re
        
        imports = set()
        
        # Pattern for import statements
        import_patterns = [
            r'^\s*import\s+([a-zA-Z0-9_.]+)',
            r'^\s*from\s+([a-zA-Z0-9_.]+)\s+import',
        ]
        
        for pattern in import_patterns:
            matches = re.finditer(pattern, content, re.MULTILINE)
            for match in matches:
                module = match.group(1)
                imports.add(module)
                
        return imports
    
    def classify_artifacts(self):
        """Classify all artifacts using taint propagation algorithm"""
        logger.info("Classifying artifacts using taint propagation")
        
        # Initialize classifications
        for artifact_path in self.artifacts:
            self.classifications[artifact_path] = ClassificationResult(
                artifact=artifact_path,
                classification='unknown',
                reason='Not yet classified'
            )
        
        # Phase 1: Direct taint identification
        self._identify_direct_taints()
        
        # Phase 2: Taint propagation
        self._propagate_taint()
        
        # Phase 3: Clean classification
        self._classify_clean_artifacts()
        
        # Phase 4: Final unknown classification
        self._classify_unknown_artifacts()
        
        logger.info(f"Classification complete: {self._get_classification_summary()}")
    
    def _identify_direct_taints(self):
        """Identify directly tainted artifacts"""
        logger.info("Identifying directly tainted artifacts")
        
        for artifact_path, artifact in self.artifacts.items():
            taint_reasons = []
            
            # Check artifact metadata for taint markers
            metadata = artifact.metadata
            if any(key in str(metadata).lower() for key in ['synthetic', 'generated', 'artificial']):
                taint_reasons.append("Metadata indicates synthetic generation")
            
            # Check for denylist imports in code
            if artifact.artifact_type == 'code':
                for edge in self.graph.in_edges(artifact_path, data=True):
                    edge_data = edge[2]
                    if (edge_data.get('edge_type') == 'imports' and 
                        edge_data.get('denylist_hit', False)):
                        import_name = edge_data.get('metadata', {}).get('import', 'unknown')
                        taint_reasons.append(f"Imports denylist module: {import_name}")
            
            # Check for external synthetic sources
            for pred in self.graph.predecessors(artifact_path):
                if pred.startswith('external_import:'):
                    module = pred.replace('external_import:', '')
                    if any(pattern in module.lower() for pattern in self.denylist_patterns):
                        taint_reasons.append(f"Depends on denylist external module: {module}")
            
            # Mark as tainted if reasons found
            if taint_reasons:
                self.classifications[artifact_path] = ClassificationResult(
                    artifact=artifact_path,
                    classification='tainted',
                    reason='; '.join(taint_reasons),
                    taint_source=artifact_path,
                    depth=0
                )
    
    def _propagate_taint(self):
        """Propagate taint through dependency graph"""
        logger.info("Propagating taint through dependency graph")
        
        # Use BFS to propagate taint
        tainted_artifacts = {
            path for path, classification in self.classifications.items() 
            if classification.classification == 'tainted'
        }
        
        queue = deque([(path, 0) for path in tainted_artifacts])
        visited = set()
        
        while queue:
            current_artifact, depth = queue.popleft()
            
            if current_artifact in visited:
                continue
            visited.add(current_artifact)
            
            # Propagate to successors (things this artifact produces/influences)
            for successor in self.graph.successors(current_artifact):
                if successor not in visited and successor in self.artifacts:
                    current_classification = self.classifications[successor]
                    
                    if current_classification.classification != 'tainted':
                        # Find taint source
                        taint_source = self.classifications[current_artifact].taint_source
                        
                        self.classifications[successor] = ClassificationResult(
                            artifact=successor,
                            classification='tainted',
                            reason=f"Tainted by dependency: {current_artifact}",
                            taint_source=taint_source,
                            depth=depth + 1
                        )
                        
                        queue.append((successor, depth + 1))
    
    def _classify_clean_artifacts(self):
        """Classify artifacts as clean if they have complete safe lineage"""
        logger.info("Classifying clean artifacts")
        
        for artifact_path, classification in self.classifications.items():
            if classification.classification == 'unknown':
                # Check if all dependencies are clean or have safe lineage
                has_complete_lineage = True
                all_deps_safe = True
                
                dependencies = list(self.graph.predecessors(artifact_path))
                
                # If no dependencies, could be clean (primary source)
                if not dependencies:
                    # Check if it's a code file with external imports
                    artifact = self.artifacts[artifact_path]
                    if artifact.artifact_type == 'code':
                        # Has external imports - check if all are safe
                        external_imports = [
                            pred for pred in self.graph.predecessors(artifact_path)
                            if pred.startswith('external_import:')
                        ]
                        
                        if external_imports:
                            # Check if any imports hit denylist
                            for imp in external_imports:
                                edge_data = self.graph.get_edge_data(imp, artifact_path)
                                if edge_data and edge_data.get('metadata', {}).get('denylist_hit', False):
                                    all_deps_safe = False
                                    break
                        
                        if all_deps_safe:
                            self.classifications[artifact_path] = ClassificationResult(
                                artifact=artifact_path,
                                classification='clean',
                                reason='Code file with safe external imports or no imports'
                            )
                    else:
                        # Non-code primary source - likely clean
                        self.classifications[artifact_path] = ClassificationResult(
                            artifact=artifact_path,
                            classification='clean',
                            reason='Primary source with no dependencies'
                        )
                else:
                    # Check all dependencies
                    for dep in dependencies:
                        if dep.startswith('external_import:'):
                            # External import - check denylist
                            edge_data = self.graph.get_edge_data(dep, artifact_path)
                            if edge_data and edge_data.get('metadata', {}).get('denylist_hit', False):
                                all_deps_safe = False
                                break
                        elif dep in self.classifications:
                            # Internal dependency
                            dep_classification = self.classifications[dep]
                            if dep_classification.classification == 'tainted':
                                all_deps_safe = False
                                break
                            elif dep_classification.classification == 'unknown':
                                has_complete_lineage = False
                        else:
                            # Unknown dependency
                            has_complete_lineage = False
                    
                    # Classify as clean if all dependencies are safe and lineage complete
                    if has_complete_lineage and all_deps_safe:
                        self.classifications[artifact_path] = ClassificationResult(
                            artifact=artifact_path,
                            classification='clean',
                            reason='Complete safe lineage verified'
                        )
    
    def _classify_unknown_artifacts(self):
        """Classify remaining artifacts as unknown with specific reasons"""
        logger.info("Classifying remaining unknown artifacts")
        
        for artifact_path, classification in self.classifications.items():
            if classification.classification == 'unknown':
                reasons = []
                
                # Analyze why it's unknown
                dependencies = list(self.graph.predecessors(artifact_path))
                
                if not dependencies:
                    reasons.append("No lineage information available")
                else:
                    unknown_deps = [
                        dep for dep in dependencies 
                        if dep in self.classifications and 
                        self.classifications[dep].classification == 'unknown'
                    ]
                    
                    if unknown_deps:
                        reasons.append(f"Depends on {len(unknown_deps)} unknown artifacts")
                    
                    external_deps = [dep for dep in dependencies if dep.startswith('external_import:')]
                    if external_deps:
                        reasons.append(f"Has {len(external_deps)} external imports with unclear provenance")
                
                if not reasons:
                    reasons.append("Incomplete dependency analysis")
                
                self.classifications[artifact_path] = ClassificationResult(
                    artifact=artifact_path,
                    classification='unknown',
                    reason='; '.join(reasons)
                )
    
    def _get_classification_summary(self) -> str:
        """Get summary of classification results"""
        counts = defaultdict(int)
        for classification in self.classifications.values():
            counts[classification.classification] += 1
            
        total = len(self.classifications)
        summary = []
        for status in ['tainted', 'unknown', 'clean']:
            count = counts[status]
            pct = (count / total * 100) if total > 0 else 0
            summary.append(f"{status}: {count} ({pct:.1f}%)")
            
        return ', '.join(summary)
    
    def export_classifications(self, output_dir: str):
        """Export classification results to CSV files"""
        logger.info(f"Exporting classifications to {output_dir}")
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Group by classification
        by_classification = defaultdict(list)
        for classification in self.classifications.values():
            by_classification[classification.classification].append(classification)
        
        # Export each classification type
        for status in ['tainted', 'unknown', 'clean']:
            filename = f"{status}_artifacts.csv"
            filepath = os.path.join(output_dir, filename)
            
            artifacts = by_classification[status]
            
            with open(filepath, 'w', newline='') as csvfile:
                fieldnames = ['artifact_path', 'artifact_type', 'size', 'reason', 
                             'taint_source', 'depth', 'confidence', 'checksum']
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                
                writer.writeheader()
                for artifact in artifacts:
                    artifact_info = self.artifacts.get(artifact.artifact, {})
                    writer.writerow({
                        'artifact_path': artifact.artifact,
                        'artifact_type': getattr(artifact_info, 'artifact_type', 'unknown'),
                        'size': getattr(artifact_info, 'size', 0),
                        'reason': artifact.reason,
                        'taint_source': artifact.taint_source or '',
                        'depth': artifact.depth,
                        'confidence': artifact.confidence,
                        'checksum': getattr(artifact_info, 'checksum', '')
                    })
            
            logger.info(f"Exported {len(artifacts)} {status} artifacts to {filename}")
        
        # Export summary
        summary_path = os.path.join(output_dir, 'classification_summary.json')
        summary_data = {
            'timestamp': datetime.now().isoformat(),
            'total_artifacts': len(self.classifications),
            'classification_counts': {
                status: len(by_classification[status]) 
                for status in ['tainted', 'unknown', 'clean']
            },
            'graph_stats': {
                'nodes': self.graph.number_of_nodes(),
                'edges': self.graph.number_of_edges(),
                'connected_components': nx.number_weakly_connected_components(self.graph)
            }
        }
        
        with open(summary_path, 'w') as f:
            json.dump(summary_data, f, indent=2)
            
        logger.info(f"Exported summary to classification_summary.json")
    
    def visualize_graph(self, output_path: str, max_nodes: int = 100):
        """Create visualization of provenance graph (subset for readability)"""
        try:
            import matplotlib.pyplot as plt
            import numpy as np
        except ImportError:
            logger.warning("Matplotlib not available, skipping visualization")
            return
            
        logger.info(f"Creating graph visualization with up to {max_nodes} nodes")
        
        # Select subset of most connected nodes
        if self.graph.number_of_nodes() > max_nodes:
            # Get nodes with highest degree centrality
            centrality = nx.degree_centrality(self.graph)
            top_nodes = sorted(centrality, key=centrality.get, reverse=True)[:max_nodes]
            subgraph = self.graph.subgraph(top_nodes)
        else:
            subgraph = self.graph
        
        # Create layout
        plt.figure(figsize=(16, 12))
        pos = nx.spring_layout(subgraph, k=1, iterations=50)
        
        # Color nodes by classification
        node_colors = []
        for node in subgraph.nodes():
            if node in self.classifications:
                classification = self.classifications[node].classification
                if classification == 'tainted':
                    node_colors.append('red')
                elif classification == 'clean':
                    node_colors.append('green')
                else:
                    node_colors.append('yellow')
            else:
                node_colors.append('gray')
        
        # Draw graph
        nx.draw(subgraph, pos, 
                node_color=node_colors, 
                node_size=100,
                edge_color='gray',
                alpha=0.7,
                arrows=True,
                arrowsize=10,
                font_size=8)
        
        # Add legend
        import matplotlib.patches as mpatches
        red_patch = mpatches.Patch(color='red', label='Tainted')
        yellow_patch = mpatches.Patch(color='yellow', label='Unknown')  
        green_patch = mpatches.Patch(color='green', label='Clean')
        gray_patch = mpatches.Patch(color='gray', label='External')
        plt.legend(handles=[red_patch, yellow_patch, green_patch, gray_patch])
        
        plt.title(f"Provenance Graph ({subgraph.number_of_nodes()} nodes, {subgraph.number_of_edges()} edges)")
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Saved graph visualization to {output_path}")
    
    def run_full_analysis(self, output_dir: str):
        """Run complete provenance analysis pipeline"""
        logger.info("Starting full provenance analysis")
        
        # Step 1: Discover artifacts
        self.artifacts = self.discover_artifacts()
        
        # Step 2: Build dependency graph
        self.build_dependency_graph()
        
        # Step 3: Classify artifacts
        self.classify_artifacts()
        
        # Step 4: Export results
        self.export_classifications(output_dir)
        
        # Step 5: Create visualization
        viz_path = os.path.join(output_dir, 'provenance_graph.png')
        self.visualize_graph(viz_path)
        
        logger.info("Provenance analysis complete")
        
        return {
            'total_artifacts': len(self.artifacts),
            'graph_nodes': self.graph.number_of_nodes(),
            'graph_edges': self.graph.number_of_edges(),
            'classifications': {
                status: len([c for c in self.classifications.values() if c.classification == status])
                for status in ['tainted', 'unknown', 'clean']
            }
        }


def main():
    parser = argparse.ArgumentParser(description='Build provenance graph and classify artifacts')
    parser.add_argument('--repo-root', default='.', 
                       help='Repository root directory')
    parser.add_argument('--output-dir', default='artifacts/contamination/step6_provenance',
                       help='Output directory for results')
    parser.add_argument('--denylist', default='tools/contamination_denylist.txt',
                       help='Path to contamination denylist file')
    parser.add_argument('--max-viz-nodes', type=int, default=100,
                       help='Maximum nodes to include in visualization')
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Build provenance graph
    builder = ProvenanceGraphBuilder(args.repo_root, args.denylist)
    results = builder.run_full_analysis(args.output_dir)
    
    # Print summary
    print("\n" + "="*60)
    print("PROVENANCE ANALYSIS RESULTS")
    print("="*60)
    print(f"Total artifacts discovered: {results['total_artifacts']}")
    print(f"Graph nodes: {results['graph_nodes']}")
    print(f"Graph edges: {results['graph_edges']}")
    print("\nClassification Results:")
    for status, count in results['classifications'].items():
        print(f"  {status.title()}: {count}")
    
    print(f"\nResults exported to: {args.output_dir}")
    print("\nNext steps:")
    print("1. Review tainted_artifacts.csv for contamination sources")
    print("2. Review unknown_artifacts.csv for lineage gaps")
    print("3. Use clean_artifacts.csv for safe rebuild foundation")
    

if __name__ == '__main__':
    main()