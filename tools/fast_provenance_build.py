#!/usr/bin/env python3
"""
Fast Provenance Graph Builder for Step 6 - Optimized for large repositories

Focuses on key artifacts and existing manifests for efficient analysis.
"""

import json
import csv
import os
import sys
from pathlib import Path
from typing import Dict, List, Set, Tuple, Optional, Any
from dataclasses import dataclass, field
from collections import defaultdict
import hashlib
import logging
import networkx as nx
import argparse
from datetime import datetime

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

@dataclass
class ArtifactInfo:
    """Simplified artifact information"""
    path: str
    artifact_type: str
    size: int = 0
    checksum: str = ""

class FastProvenanceBuilder:
    """Efficient provenance builder focusing on key artifacts"""
    
    def __init__(self, repo_root: str, denylist_path: str = ""):
        self.repo_root = Path(repo_root)
        self.graph = nx.DiGraph()
        self.artifacts: Dict[str, ArtifactInfo] = {}
        self.classifications: Dict[str, str] = {}  # artifact -> classification
        self.classification_reasons: Dict[str, str] = {}  # artifact -> reason
        self.denylist_patterns = self._load_denylist(denylist_path)
        
    def _load_denylist(self, denylist_path: str) -> Set[str]:
        """Load contamination denylist patterns"""
        patterns = set()
        if denylist_path and os.path.exists(denylist_path):
            try:
                with open(denylist_path) as f:
                    for line in f:
                        line = line.strip()
                        if line and not line.startswith('#'):
                            patterns.add(line.lower())
            except Exception as e:
                logger.warning(f"Failed to load denylist: {e}")
        
        # Add default patterns
        default_patterns = {
            'openai', 'anthropic', 'synthetic', 'generated', 'artificial',
            'gpt', 'claude', 'llm', 'language_model'
        }
        patterns.update(default_patterns)
        
        logger.info(f"Loaded {len(patterns)} contamination patterns")
        return patterns
    
    def discover_key_artifacts(self) -> Dict[str, ArtifactInfo]:
        """Discover key artifacts efficiently - focus on likely important files"""
        logger.info("Discovering key artifacts")
        
        artifacts = {}
        
        # Define focused search patterns
        key_patterns = {
            'dataset': [
                'data/**/*.csv', 'data/**/*.json', 'data/**/*.jsonl',
                'datasets/**/*.csv', 'datasets/**/*.json',
                '**/train*.csv', '**/test*.csv', '**/val*.csv'
            ],
            'model': [
                'models/**/*.pt', 'models/**/*.pth', 'models/**/*.ckpt',
                'checkpoints/**/*.pt', 'checkpoints/**/*.pth',
                '**/model*.pt', '**/checkpoint*.pt'
            ],
            'report': [
                'reports/**/*.md', 'reports/**/*.html',
                'results/**/*.md', 'results/**/*.html',
                '**/report*.md', '**/analysis*.md'
            ],
            'manifest': [
                '**/*.xbom', '**/*.xrun', '**/manifest.json',
                '**/lineage.json', '**/provenance.json'
            ],
            'config': [
                'configs/**/*.yaml', 'configs/**/*.yml', 'configs/**/*.json',
                'config/**/*.yaml', 'config/**/*.yml'
            ],
            'code': [
                'src/**/*.py', 'lrm/**/*.py', 'simulator/**/*.py',
                'tools/**/*.py', 'scripts/**/*.py',
                # Limit to avoid huge scan
                '*.py'  # Top level only
            ]
        }
        
        # Discover artifacts with limits
        total_found = 0
        max_per_type = 200  # Limit per type to avoid overwhelm
        
        for artifact_type, patterns in key_patterns.items():
            type_count = 0
            
            for pattern in patterns:
                if type_count >= max_per_type:
                    break
                    
                try:
                    for path in self.repo_root.glob(pattern):
                        if type_count >= max_per_type:
                            break
                            
                        if path.is_file() and not self._should_skip(path):
                            rel_path = str(path.relative_to(self.repo_root))
                            
                            if rel_path not in artifacts:  # Avoid duplicates
                                try:
                                    size = path.stat().st_size
                                    # Skip very large files
                                    if size > 100 * 1024 * 1024:  # 100MB
                                        continue
                                        
                                    artifacts[rel_path] = ArtifactInfo(
                                        path=rel_path,
                                        artifact_type=artifact_type,
                                        size=size,
                                        checksum=self._quick_checksum(path)
                                    )
                                    type_count += 1
                                    total_found += 1
                                    
                                except Exception as e:
                                    logger.debug(f"Skip {path}: {e}")
                                    continue
                                    
                except Exception as e:
                    logger.debug(f"Pattern {pattern} failed: {e}")
                    continue
            
            logger.info(f"Found {type_count} {artifact_type} artifacts")
        
        logger.info(f"Total artifacts discovered: {total_found}")
        return artifacts
    
    def _should_skip(self, path: Path) -> bool:
        """Check if path should be skipped"""
        skip_parts = {
            '.git', '__pycache__', '.pytest_cache', 'node_modules',
            '.venv', 'venv', '.env', 'tmp', 'temp', '.DS_Store'
        }
        
        path_str = str(path)
        return any(part in path_str for part in skip_parts)
    
    def _quick_checksum(self, path: Path) -> str:
        """Compute quick checksum for smaller files"""
        try:
            if path.stat().st_size > 10 * 1024 * 1024:  # 10MB
                return f"large_file_{path.stat().st_size}"
                
            hash_md5 = hashlib.md5()
            with open(path, "rb") as f:
                chunk = f.read(8192)  # Read first 8KB only
                hash_md5.update(chunk)
            return hash_md5.hexdigest()[:12]
        except Exception:
            return ""
    
    def build_dependency_graph(self):
        """Build dependency graph from available manifest files"""
        logger.info("Building dependency graph")
        
        # Add all artifacts as nodes
        for artifact_path, artifact in self.artifacts.items():
            self.graph.add_node(artifact_path, **artifact.__dict__)
        
        # Process manifest files
        self._process_manifests()
        
        # Process Python imports for code files
        self._process_code_dependencies()
        
        logger.info(f"Graph: {self.graph.number_of_nodes()} nodes, {self.graph.number_of_edges()} edges")
    
    def _process_manifests(self):
        """Process available manifest files"""
        manifest_files = [a for a in self.artifacts.keys() if a.endswith(('.xbom', '.xrun', 'manifest.json'))]
        
        for manifest_path in manifest_files:
            try:
                full_path = self.repo_root / manifest_path
                
                if not full_path.exists():
                    continue
                    
                with open(full_path) as f:
                    data = json.load(f)
                
                # Process different manifest formats
                if manifest_path.endswith('.xbom'):
                    self._process_xbom_data(data, manifest_path)
                elif manifest_path.endswith('.xrun'):
                    self._process_xrun_data(data, manifest_path)
                elif 'manifest.json' in manifest_path:
                    self._process_manifest_data(data, manifest_path)
                    
            except Exception as e:
                logger.debug(f"Failed to process {manifest_path}: {e}")
    
    def _process_xbom_data(self, data: dict, manifest_path: str):
        """Process XBOM format data"""
        if 'dependencies' in data:
            for dep in data['dependencies']:
                if isinstance(dep, dict) and 'path' in dep:
                    dep_path = dep['path']
                    if dep_path in self.artifacts:
                        self.graph.add_edge(dep_path, manifest_path, edge_type='consumed')
                        
        if 'produces' in data:
            for prod in data['produces']:
                if isinstance(prod, str) and prod in self.artifacts:
                    self.graph.add_edge(manifest_path, prod, edge_type='produced_by')
    
    def _process_xrun_data(self, data: dict, manifest_path: str):
        """Process XRUN format data"""
        if 'inputs' in data:
            for inp in data['inputs']:
                if isinstance(inp, str) and inp in self.artifacts:
                    self.graph.add_edge(inp, manifest_path, edge_type='consumed')
                    
        if 'outputs' in data:
            for out in data['outputs']:
                if isinstance(out, str) and out in self.artifacts:
                    self.graph.add_edge(manifest_path, out, edge_type='produced_by')
    
    def _process_manifest_data(self, data: dict, manifest_path: str):
        """Process manifest.json format data"""
        if 'files' in data:
            for file_info in data['files']:
                if isinstance(file_info, dict) and 'path' in file_info:
                    file_path = file_info['path']
                    if file_path in self.artifacts:
                        self.graph.add_edge(file_path, manifest_path, edge_type='consumed')
    
    def _process_code_dependencies(self):
        """Process Python imports for taint detection"""
        code_files = [path for path, artifact in self.artifacts.items() 
                     if artifact.artifact_type == 'code' and path.endswith('.py')]
        
        for code_path in code_files:
            try:
                full_path = self.repo_root / code_path
                with open(full_path, 'r', encoding='utf-8', errors='ignore') as f:
                    content = f.read(2048)  # Read first 2KB only
                
                # Extract imports
                imports = self._extract_imports(content)
                
                for imp in imports:
                    # Check against denylist
                    if any(pattern in imp.lower() for pattern in self.denylist_patterns):
                        # Add tainted import edge
                        ext_node = f"external_import:{imp}"
                        self.graph.add_node(ext_node, artifact_type='external', tainted=True)
                        self.graph.add_edge(ext_node, code_path, edge_type='imports', tainted=True)
                        
            except Exception as e:
                logger.debug(f"Failed to process code {code_path}: {e}")
    
    def _extract_imports(self, content: str) -> Set[str]:
        """Extract Python import statements"""
        import re
        
        imports = set()
        
        # Simple regex for imports
        patterns = [
            r'^\s*import\s+([a-zA-Z0-9_.]+)',
            r'^\s*from\s+([a-zA-Z0-9_.]+)\s+import',
        ]
        
        for pattern in patterns:
            matches = re.finditer(pattern, content, re.MULTILINE)
            for match in matches:
                imports.add(match.group(1))
                
        return imports
    
    def classify_artifacts(self):
        """Classify artifacts using simplified taint propagation"""
        logger.info("Classifying artifacts")
        
        # Initialize all as unknown
        for artifact_path in self.artifacts:
            self.classifications[artifact_path] = 'unknown'
            self.classification_reasons[artifact_path] = 'Not yet classified'
        
        # Step 1: Identify direct taints
        self._identify_direct_taints()
        
        # Step 2: Simple propagation
        self._propagate_taint()
        
        # Step 3: Clean classification
        self._classify_clean()
        
        # Get summary
        counts = defaultdict(int)
        for classification in self.classifications.values():
            counts[classification] += 1
            
        logger.info(f"Classification: tainted={counts['tainted']}, unknown={counts['unknown']}, clean={counts['clean']}")
    
    def _identify_direct_taints(self):
        """Identify directly tainted artifacts"""
        for artifact_path, artifact in self.artifacts.items():
            
            # Check filename for taint indicators
            path_lower = artifact_path.lower()
            if any(pattern in path_lower for pattern in self.denylist_patterns):
                self.classifications[artifact_path] = 'tainted'
                self.classification_reasons[artifact_path] = f"Filename contains denylist pattern"
                continue
            
            # Check for tainted imports
            tainted_imports = [
                pred for pred in self.graph.predecessors(artifact_path)
                if pred.startswith('external_import:') and 
                self.graph.get_edge_data(pred, artifact_path, {}).get('tainted', False)
            ]
            
            if tainted_imports:
                self.classifications[artifact_path] = 'tainted'
                self.classification_reasons[artifact_path] = f"Has tainted imports: {', '.join(tainted_imports)}"
    
    def _propagate_taint(self):
        """Simple taint propagation"""
        changed = True
        iterations = 0
        max_iterations = 10
        
        while changed and iterations < max_iterations:
            changed = False
            iterations += 1
            
            for artifact_path in self.artifacts:
                if self.classifications[artifact_path] != 'unknown':
                    continue
                
                # Check if any dependencies are tainted
                tainted_deps = []
                for pred in self.graph.predecessors(artifact_path):
                    if pred in self.classifications and self.classifications[pred] == 'tainted':
                        tainted_deps.append(pred)
                
                if tainted_deps:
                    self.classifications[artifact_path] = 'tainted'
                    self.classification_reasons[artifact_path] = f"Tainted by dependencies: {', '.join(tainted_deps[:3])}"
                    changed = True
    
    def _classify_clean(self):
        """Classify remaining artifacts as clean if they have clear safe lineage"""
        for artifact_path in self.artifacts:
            if self.classifications[artifact_path] == 'unknown':
                
                # Check if it has any dependencies
                dependencies = list(self.graph.predecessors(artifact_path))
                
                if not dependencies:
                    # No dependencies - likely a primary source
                    self.classifications[artifact_path] = 'clean'
                    self.classification_reasons[artifact_path] = 'Primary source with no dependencies'
                else:
                    # Check if all known dependencies are clean
                    all_clean = True
                    for dep in dependencies:
                        if dep in self.classifications:
                            if self.classifications[dep] == 'tainted':
                                all_clean = False
                                break
                            elif self.classifications[dep] == 'unknown':
                                all_clean = False  # Conservative approach
                                break
                    
                    if all_clean:
                        self.classifications[artifact_path] = 'clean'
                        self.classification_reasons[artifact_path] = 'All dependencies are clean'
                    else:
                        self.classification_reasons[artifact_path] = 'Has unknown or tainted dependencies'
    
    def export_results(self, output_dir: str):
        """Export classification results"""
        logger.info(f"Exporting results to {output_dir}")
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Group by classification
        by_classification = defaultdict(list)
        for artifact_path, classification in self.classifications.items():
            by_classification[classification].append(artifact_path)
        
        # Export CSV files
        for status in ['tainted', 'unknown', 'clean']:
            filename = f"{status}_artifacts.csv"
            filepath = os.path.join(output_dir, filename)
            
            artifacts = by_classification[status]
            
            with open(filepath, 'w', newline='') as csvfile:
                fieldnames = ['artifact_path', 'artifact_type', 'size', 'reason', 'checksum']
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                
                writer.writeheader()
                for artifact_path in artifacts:
                    artifact = self.artifacts.get(artifact_path)
                    writer.writerow({
                        'artifact_path': artifact_path,
                        'artifact_type': artifact.artifact_type if artifact else 'unknown',
                        'size': artifact.size if artifact else 0,
                        'reason': self.classification_reasons.get(artifact_path, ''),
                        'checksum': artifact.checksum if artifact else ''
                    })
            
            logger.info(f"Exported {len(artifacts)} {status} artifacts")
        
        # Export summary
        summary = {
            'timestamp': datetime.now().isoformat(),
            'total_artifacts': len(self.artifacts),
            'classification_counts': {
                status: len(by_classification[status]) 
                for status in ['tainted', 'unknown', 'clean']
            },
            'graph_stats': {
                'nodes': self.graph.number_of_nodes(),
                'edges': self.graph.number_of_edges()
            },
            'denylist_patterns': len(self.denylist_patterns)
        }
        
        summary_path = os.path.join(output_dir, 'classification_summary.json')
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        
        logger.info("Export complete")
        return summary
    
    def run_analysis(self, output_dir: str):
        """Run complete fast analysis"""
        logger.info("Starting fast provenance analysis")
        
        # Step 1: Discover artifacts
        self.artifacts = self.discover_key_artifacts()
        
        # Step 2: Build graph
        self.build_dependency_graph()
        
        # Step 3: Classify
        self.classify_artifacts()
        
        # Step 4: Export
        summary = self.export_results(output_dir)
        
        logger.info("Analysis complete")
        return summary


def main():
    parser = argparse.ArgumentParser(description='Fast provenance analysis for Step 6')
    parser.add_argument('--repo-root', default='.', help='Repository root')
    parser.add_argument('--output-dir', default='artifacts/contamination/step6_provenance',
                       help='Output directory')
    parser.add_argument('--denylist', default='tools/contamination_denylist.txt',
                       help='Contamination denylist file')
    
    args = parser.parse_args()
    
    # Run analysis
    builder = FastProvenanceBuilder(args.repo_root, args.denylist)
    summary = builder.run_analysis(args.output_dir)
    
    # Print results
    print("\n" + "="*60)
    print("FAST PROVENANCE ANALYSIS RESULTS")
    print("="*60)
    print(f"Total artifacts: {summary['total_artifacts']}")
    print(f"Graph: {summary['graph_stats']['nodes']} nodes, {summary['graph_stats']['edges']} edges")
    print("\nClassification:")
    for status, count in summary['classification_counts'].items():
        print(f"  {status.title()}: {count}")
    
    print(f"\nResults in: {args.output_dir}/")
    print("\nFiles created:")
    print("  • tainted_artifacts.csv")
    print("  • unknown_artifacts.csv")
    print("  • clean_artifacts.csv")
    print("  • classification_summary.json")


if __name__ == '__main__':
    main()