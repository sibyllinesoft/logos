#!/usr/bin/env python3
"""
Minimal Step 6 Implementation: Provenance Graph & Classification

Creates provenance graph and classification for contamination protocol Step 6.
Focuses on efficiency and getting concrete results quickly.
"""

import json
import csv
import os
import sys
from pathlib import Path
from typing import Dict, List, Set
from collections import defaultdict
import logging
from datetime import datetime

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class MinimalProvenanceBuilder:
    """Minimal provenance builder for Step 6"""
    
    def __init__(self, repo_root: str, denylist_path: str = ""):
        self.repo_root = Path(repo_root)
        self.artifacts: Dict[str, Dict] = {}
        self.dependencies: List[Dict] = []  # Simple edge list
        self.classifications: Dict[str, str] = {}
        self.reasons: Dict[str, str] = {}
        
        # Load denylist
        self.denylist = self._load_denylist(denylist_path)
        logger.info(f"Loaded {len(self.denylist)} denylist patterns")
    
    def _load_denylist(self, path: str) -> Set[str]:
        """Load denylist patterns"""
        patterns = {
            'openai', 'anthropic', 'claude', 'gpt', 'synthetic', 
            'generated', 'artificial', 'llm', 'language_model'
        }
        
        if path and os.path.exists(path):
            try:
                with open(path) as f:
                    for line in f:
                        line = line.strip().lower()
                        if line and not line.startswith('#'):
                            patterns.add(line)
            except Exception as e:
                logger.warning(f"Failed to load denylist: {e}")
        
        return patterns
    
    def discover_artifacts(self):
        """Discover artifacts using focused approach"""
        logger.info("Discovering critical artifacts")
        
        # Key directories to scan
        key_dirs = ['src', 'simulator', 'lrm', 'tools', 'scripts', 'configs', 'artifacts']
        
        # Critical file patterns
        patterns = {
            '*.py': 'code',
            '*.yaml': 'config', 
            '*.yml': 'config',
            '*.json': 'data',
            '*.csv': 'dataset',
            '*.md': 'report',
            '*.xbom': 'manifest',
            '*.xrun': 'manifest'
        }
        
        count = 0
        max_files = 500  # Limit for speed
        
        # Scan key directories
        for key_dir in key_dirs:
            dir_path = self.repo_root / key_dir
            if not dir_path.exists():
                continue
                
            logger.info(f"Scanning {key_dir}/")
            
            for pattern, artifact_type in patterns.items():
                if count >= max_files:
                    break
                    
                try:
                    for file_path in dir_path.glob(f"**/{pattern}"):
                        if count >= max_files:
                            break
                            
                        if file_path.is_file() and not self._should_skip(file_path):
                            rel_path = str(file_path.relative_to(self.repo_root))
                            
                            self.artifacts[rel_path] = {
                                'type': artifact_type,
                                'size': file_path.stat().st_size,
                                'path': rel_path
                            }
                            count += 1
                            
                except Exception as e:
                    logger.debug(f"Pattern {pattern} in {key_dir} failed: {e}")
        
        # Add some top-level files
        for pattern, artifact_type in patterns.items():
            if count >= max_files:
                break
                
            try:
                for file_path in self.repo_root.glob(pattern):
                    if count >= max_files:
                        break
                        
                    if file_path.is_file() and not self._should_skip(file_path):
                        rel_path = str(file_path.relative_to(self.repo_root))
                        
                        if rel_path not in self.artifacts:
                            self.artifacts[rel_path] = {
                                'type': artifact_type,
                                'size': file_path.stat().st_size,
                                'path': rel_path
                            }
                            count += 1
                            
            except Exception as e:
                logger.debug(f"Top-level pattern {pattern} failed: {e}")
        
        logger.info(f"Discovered {len(self.artifacts)} artifacts")
        
        # Log breakdown by type
        type_counts = defaultdict(int)
        for artifact in self.artifacts.values():
            type_counts[artifact['type']] += 1
        
        for artifact_type, count in type_counts.items():
            logger.info(f"  {artifact_type}: {count}")
    
    def _should_skip(self, path: Path) -> bool:
        """Check if path should be skipped"""
        skip_parts = {'.git', '__pycache__', '.pytest_cache', 'node_modules', '.venv', 'venv'}
        path_str = str(path)
        
        # Skip if contains skip parts
        if any(part in path_str for part in skip_parts):
            return True
        
        # Skip very large files
        try:
            if path.stat().st_size > 10 * 1024 * 1024:  # 10MB
                return True
        except:
            pass
        
        return False
    
    def build_dependencies(self):
        """Build simple dependency relationships"""
        logger.info("Building dependencies")
        
        # Process manifest files
        manifest_files = [path for path, info in self.artifacts.items() 
                         if info['type'] == 'manifest']
        
        for manifest_path in manifest_files:
            try:
                full_path = self.repo_root / manifest_path
                with open(full_path) as f:
                    data = json.load(f)
                
                # Simple dependency extraction
                inputs = data.get('inputs', []) + data.get('dependencies', [])
                outputs = data.get('outputs', []) + data.get('produces', [])
                
                # Add input dependencies
                for inp in inputs:
                    if isinstance(inp, str) and inp in self.artifacts:
                        self.dependencies.append({
                            'source': inp,
                            'target': manifest_path,
                            'type': 'consumed'
                        })
                    elif isinstance(inp, dict) and 'path' in inp:
                        path = inp['path']
                        if path in self.artifacts:
                            self.dependencies.append({
                                'source': path,
                                'target': manifest_path,
                                'type': 'consumed'
                            })
                
                # Add output dependencies  
                for out in outputs:
                    if isinstance(out, str) and out in self.artifacts:
                        self.dependencies.append({
                            'source': manifest_path,
                            'target': out,
                            'type': 'produced_by'
                        })
                        
            except Exception as e:
                logger.debug(f"Failed to process manifest {manifest_path}: {e}")
        
        # Process code imports
        self._process_code_imports()
        
        logger.info(f"Built {len(self.dependencies)} dependency relationships")
    
    def _process_code_imports(self):
        """Process Python imports for taint detection"""
        code_files = [path for path, info in self.artifacts.items() 
                     if info['type'] == 'code' and path.endswith('.py')]
        
        import re
        
        for code_path in code_files:
            try:
                full_path = self.repo_root / code_path
                with open(full_path, 'r', encoding='utf-8', errors='ignore') as f:
                    # Read first 1KB only for efficiency
                    content = f.read(1024)
                
                # Extract imports
                import_pattern = r'^\s*(?:import\s+|from\s+)([a-zA-Z0-9_.]+)'
                matches = re.finditer(import_pattern, content, re.MULTILINE)
                
                for match in matches:
                    module = match.group(1).lower()
                    
                    # Check against denylist
                    if any(pattern in module for pattern in self.denylist):
                        # Create external dependency
                        ext_source = f"external_import:{module}"
                        
                        self.dependencies.append({
                            'source': ext_source,
                            'target': code_path,
                            'type': 'imports',
                            'tainted': True
                        })
                        
            except Exception as e:
                logger.debug(f"Failed to process code {code_path}: {e}")
    
    def classify_artifacts(self):
        """Classify all artifacts as tainted, unknown, or clean"""
        logger.info("Classifying artifacts")
        
        # Initialize all as unknown
        for path in self.artifacts:
            self.classifications[path] = 'unknown'
            self.reasons[path] = 'Not yet classified'
        
        # Step 1: Direct taint identification
        tainted_count = 0
        
        for path, artifact in self.artifacts.items():
            # Check filename for denylist patterns
            path_lower = path.lower()
            if any(pattern in path_lower for pattern in self.denylist):
                self.classifications[path] = 'tainted'
                self.reasons[path] = f"Filename contains denylist pattern"
                tainted_count += 1
                continue
            
            # Check for tainted imports
            tainted_imports = [
                dep['source'] for dep in self.dependencies 
                if dep['target'] == path and dep.get('tainted', False)
            ]
            
            if tainted_imports:
                self.classifications[path] = 'tainted'
                self.reasons[path] = f"Has tainted imports: {', '.join(tainted_imports[:2])}"
                tainted_count += 1
        
        logger.info(f"Identified {tainted_count} directly tainted artifacts")
        
        # Step 2: Taint propagation (simple)
        propagated = 0
        for _ in range(5):  # Max 5 iterations
            changed = False
            
            for dep in self.dependencies:
                source, target = dep['source'], dep['target']
                
                # Skip external sources
                if source.startswith('external_'):
                    continue
                
                # If source is tainted and target is unknown, propagate
                if (source in self.classifications and 
                    target in self.classifications and
                    self.classifications[source] == 'tainted' and 
                    self.classifications[target] == 'unknown'):
                    
                    self.classifications[target] = 'tainted'
                    self.reasons[target] = f"Tainted by dependency: {source}"
                    propagated += 1
                    changed = True
            
            if not changed:
                break
        
        logger.info(f"Propagated taint to {propagated} additional artifacts")
        
        # Step 3: Clean classification
        clean_count = 0
        for path in self.artifacts:
            if self.classifications[path] == 'unknown':
                
                # Check if it has any dependencies
                deps = [dep['source'] for dep in self.dependencies if dep['target'] == path]
                
                if not deps:
                    # No dependencies - primary source
                    self.classifications[path] = 'clean'
                    self.reasons[path] = 'Primary source with no dependencies'
                    clean_count += 1
                else:
                    # Check if all deps are clean
                    all_clean = True
                    for dep_source in deps:
                        if dep_source.startswith('external_'):
                            continue  # Skip external
                        if dep_source in self.classifications:
                            if self.classifications[dep_source] != 'clean':
                                all_clean = False
                                break
                    
                    if all_clean:
                        self.classifications[path] = 'clean'
                        self.reasons[path] = 'All dependencies are clean'
                        clean_count += 1
                    else:
                        self.reasons[path] = 'Has unknown or tainted dependencies'
        
        logger.info(f"Classified {clean_count} artifacts as clean")
        
        # Final counts
        counts = defaultdict(int)
        for classification in self.classifications.values():
            counts[classification] += 1
        
        logger.info(f"Final: tainted={counts['tainted']}, unknown={counts['unknown']}, clean={counts['clean']}")
    
    def export_results(self, output_dir: str):
        """Export classification results to CSV files"""
        logger.info(f"Exporting results to {output_dir}")
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Group by classification
        by_status = defaultdict(list)
        for path, status in self.classifications.items():
            by_status[status].append(path)
        
        # Export CSV files for each classification
        for status in ['tainted', 'unknown', 'clean']:
            filename = f"{status}_artifacts.csv"
            filepath = os.path.join(output_dir, filename)
            
            artifacts = by_status[status]
            
            with open(filepath, 'w', newline='') as csvfile:
                fieldnames = ['artifact_path', 'artifact_type', 'size', 'reason']
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                
                writer.writeheader()
                for artifact_path in artifacts:
                    artifact_info = self.artifacts.get(artifact_path, {})
                    writer.writerow({
                        'artifact_path': artifact_path,
                        'artifact_type': artifact_info.get('type', 'unknown'),
                        'size': artifact_info.get('size', 0),
                        'reason': self.reasons.get(artifact_path, '')
                    })
            
            logger.info(f"Exported {len(artifacts)} {status} artifacts to {filename}")
        
        # Export summary
        summary = {
            'timestamp': datetime.now().isoformat(),
            'step': 'Step 6: Provenance Graph & Classification',
            'total_artifacts': len(self.artifacts),
            'total_dependencies': len(self.dependencies),
            'classification_counts': {
                status: len(by_status[status]) 
                for status in ['tainted', 'unknown', 'clean']
            },
            'artifact_types': {
                artifact_type: len([a for a in self.artifacts.values() if a['type'] == artifact_type])
                for artifact_type in set(a['type'] for a in self.artifacts.values())
            },
            'denylist_patterns': len(self.denylist)
        }
        
        summary_path = os.path.join(output_dir, 'classification_summary.json')
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        
        # Export simple provenance graph
        graph_data = {
            'artifacts': list(self.artifacts.keys()),
            'dependencies': self.dependencies,
            'classifications': self.classifications
        }
        
        graph_path = os.path.join(output_dir, 'provenance_graph.json')
        with open(graph_path, 'w') as f:
            json.dump(graph_data, f, indent=2)
        
        logger.info("Export complete")
        return summary
    
    def run_analysis(self, output_dir: str):
        """Run complete Step 6 analysis"""
        logger.info("=== CONTAMINATION PROTOCOL STEP 6 ===")
        logger.info("Provenance Graph & Classification")
        
        # Execute steps
        self.discover_artifacts()
        self.build_dependencies()
        self.classify_artifacts()
        summary = self.export_results(output_dir)
        
        logger.info("Step 6 complete!")
        return summary


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Contamination Protocol Step 6: Provenance Graph & Classification')
    parser.add_argument('--repo-root', default='.', help='Repository root directory')
    parser.add_argument('--output-dir', default='artifacts/contamination/step6_provenance', help='Output directory')
    parser.add_argument('--denylist', default='tools/contamination_denylist.txt', help='Denylist file')
    
    args = parser.parse_args()
    
    # Run analysis
    builder = MinimalProvenanceBuilder(args.repo_root, args.denylist)
    summary = builder.run_analysis(args.output_dir)
    
    # Display results
    print("\n" + "="*60)
    print("STEP 6 RESULTS: PROVENANCE GRAPH & CLASSIFICATION")
    print("="*60)
    print(f"Total artifacts analyzed: {summary['total_artifacts']}")
    print(f"Dependencies identified: {summary['total_dependencies']}")
    print()
    print("CLASSIFICATION RESULTS:")
    for status, count in summary['classification_counts'].items():
        emoji = "🔴" if status == 'tainted' else "🟡" if status == 'unknown' else "🟢"
        print(f"  {emoji} {status.upper()}: {count} artifacts")
    print()
    print("ARTIFACT TYPES:")
    for artifact_type, count in summary['artifact_types'].items():
        print(f"  • {artifact_type}: {count}")
    print()
    print(f"Results exported to: {args.output_dir}/")
    print("Files created:")
    print("  📄 tainted_artifacts.csv   - Contaminated artifacts requiring remediation")
    print("  📄 unknown_artifacts.csv   - Artifacts with incomplete lineage")
    print("  📄 clean_artifacts.csv     - Safe artifacts for rebuild foundation")
    print("  📄 classification_summary.json - Complete analysis summary")
    print("  📄 provenance_graph.json   - Dependency graph data")
    print()
    print("NEXT STEPS:")
    print("  1. Review tainted_artifacts.csv to understand contamination sources")
    print("  2. Investigate unknown_artifacts.csv for lineage gaps") 
    print("  3. Use clean_artifacts.csv as foundation for system rebuild")
    print("  4. Proceed to Step 7: Targeted remediation")


if __name__ == '__main__':
    main()