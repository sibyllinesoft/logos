#!/usr/bin/env python3
"""
XBOM Static Scanner - AST-based Experiment Bill of Materials Generator

Implements Step 4 of the contamination protocol: comprehensive provenance tracking
for experiments through static analysis of Python experiment scripts.

Key Features:
- AST-based static analysis of experiment scripts
- Comprehensive dependency extraction (imports, datasets, configs)
- Cryptographic signatures for tamper detection
- Complete provenance tracking for contamination prevention
"""

import ast
import os
import sys
import json
import hashlib
import subprocess
import argparse
import logging
from pathlib import Path
from typing import Dict, List, Set, Optional, Any, Tuple
from dataclasses import dataclass, asdict
import cryptography.hazmat.primitives.hashes as hashes
from cryptography.hazmat.primitives.asymmetric import rsa, padding
from cryptography.hazmat.primitives import serialization
import time


# XBOM Schema Components
@dataclass
class XBOMImport:
    """Represents a single import dependency"""
    module: str
    alias: Optional[str]
    from_module: Optional[str]
    level: int  # For relative imports
    line_number: int

@dataclass 
class XBOMDatasetReference:
    """Represents a dataset file/path reference"""
    path: str
    access_type: str  # 'read', 'write', 'append'
    line_number: int
    context: str  # Code context where found

@dataclass
class XBOMConfigReference:
    """Represents a configuration file reference"""
    path: str
    hash_sha256: Optional[str]
    size_bytes: Optional[int]
    line_number: int

@dataclass
class XBOMEnvironmentVar:
    """Represents environment variable usage"""
    var_name: str
    default_value: Optional[str]
    line_number: int

@dataclass
class XBOMSeedDeclaration:
    """Represents seed/random state declarations"""
    seed_type: str  # 'random', 'numpy', 'torch', 'manual'
    seed_value: Optional[Any]
    line_number: int

@dataclass
class XBOMEntrypoint:
    """Represents script entrypoint and arguments"""
    function_name: Optional[str]
    expected_args: List[str]
    cli_parser_type: Optional[str]  # 'argparse', 'click', etc.

@dataclass
class XBOMMetadata:
    """Core XBOM metadata"""
    git_sha: str
    script_path: str
    script_sha256: str
    script_size_bytes: int
    scan_timestamp: float
    scanner_version: str

@dataclass
class XBOM:
    """Complete Experiment Bill of Materials"""
    metadata: XBOMMetadata
    imports: List[XBOMImport]
    dataset_paths: List[XBOMDatasetReference]
    config_files: List[XBOMConfigReference]
    environment_vars: List[XBOMEnvironmentVar]
    seeds: List[XBOMSeedDeclaration]
    entrypoint: XBOMEntrypoint
    signature: Optional[str] = None


class ASTAnalyzer(ast.NodeVisitor):
    """AST visitor for extracting XBOM components from Python scripts"""
    
    def __init__(self, source_code: str):
        self.source_code = source_code
        self.lines = source_code.split('\n')
        
        # Collection containers
        self.imports: List[XBOMImport] = []
        self.dataset_paths: List[XBOMDatasetReference] = []
        self.config_files: List[XBOMConfigReference] = []
        self.environment_vars: List[XBOMEnvironmentVar] = []
        self.seeds: List[XBOMSeedDeclaration] = []
        
        # Entrypoint detection
        self.main_function: Optional[str] = None
        self.cli_args: List[str] = []
        self.cli_parser_type: Optional[str] = None
        
        # Context tracking
        self.current_function: Optional[str] = None
        self.in_main_block = False
        
    def visit_Import(self, node: ast.Import):
        """Extract import statements"""
        for alias in node.names:
            self.imports.append(XBOMImport(
                module=alias.name,
                alias=alias.asname,
                from_module=None,
                level=0,
                line_number=node.lineno
            ))
        self.generic_visit(node)
        
    def visit_ImportFrom(self, node: ast.ImportFrom):
        """Extract from...import statements"""
        module = node.module or ""
        for alias in node.names:
            self.imports.append(XBOMImport(
                module=alias.name,
                alias=alias.asname,
                from_module=module,
                level=node.level,
                line_number=node.lineno
            ))
        self.generic_visit(node)
        
    def visit_Call(self, node: ast.Call):
        """Extract function calls for datasets, seeds, environment vars"""
        
        # Extract file operations (dataset paths)
        if self._is_file_operation(node):
            file_path, access_type = self._extract_file_info(node)
            if file_path:
                context = self.lines[node.lineno - 1].strip()
                self.dataset_paths.append(XBOMDatasetReference(
                    path=file_path,
                    access_type=access_type,
                    line_number=node.lineno,
                    context=context
                ))
        
        # Extract environment variable access
        if self._is_env_access(node):
            var_name, default = self._extract_env_info(node)
            if var_name:
                self.environment_vars.append(XBOMEnvironmentVar(
                    var_name=var_name,
                    default_value=default,
                    line_number=node.lineno
                ))
        
        # Extract seed declarations
        seed_info = self._extract_seed_info(node)
        if seed_info:
            self.seeds.append(seed_info)
            
        # Extract config file references
        config_info = self._extract_config_info(node)
        if config_info:
            self.config_files.append(config_info)
            
        # Detect CLI argument parsing
        if self._is_cli_parser(node):
            self.cli_parser_type = self._get_cli_parser_type(node)
            
        self.generic_visit(node)
        
    def visit_FunctionDef(self, node: ast.FunctionDef):
        """Track function definitions for entrypoint detection"""
        old_function = self.current_function
        self.current_function = node.name
        
        if node.name == "main":
            self.main_function = "main"
            self._extract_function_args(node)
            
        self.generic_visit(node)
        self.current_function = old_function
        
    def visit_If(self, node: ast.If):
        """Detect if __name__ == '__main__' blocks"""
        if self._is_main_block(node):
            self.in_main_block = True
            self.generic_visit(node)
            self.in_main_block = False
        else:
            self.generic_visit(node)
            
    def _is_file_operation(self, node: ast.Call) -> bool:
        """Check if call is a file operation"""
        if isinstance(node.func, ast.Name):
            return node.func.id in ['open', 'read', 'write', 'load', 'save']
        elif isinstance(node.func, ast.Attribute):
            # pandas.read_csv, numpy.load, etc.
            return node.func.attr in ['read_csv', 'read_json', 'load', 'save', 
                                     'loadtxt', 'savetxt', 'pickle', 'dump']
        return False
        
    def _extract_file_info(self, node: ast.Call) -> Tuple[Optional[str], str]:
        """Extract file path and access type from file operation"""
        if not node.args:
            return None, "unknown"
            
        # Try to extract string literal path
        if isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
            path = node.args[0].value
        elif hasattr(ast, 'Str') and isinstance(node.args[0], ast.Str):
            path = node.args[0].s
        else:
            # Dynamic path - extract variable name if possible
            if isinstance(node.args[0], ast.Name):
                path = f"${{{node.args[0].id}}}"  # Mark as variable
            else:
                path = "<dynamic_path>"
                
        # Determine access type
        access_type = "read"  # default
        if isinstance(node.func, ast.Name):
            if "write" in node.func.id or "save" in node.func.id:
                access_type = "write"
        elif isinstance(node.func, ast.Attribute):
            if "write" in node.func.attr or "save" in node.func.attr or "dump" in node.func.attr:
                access_type = "write"
                
        return path, access_type
        
    def _is_env_access(self, node: ast.Call) -> bool:
        """Check if call accesses environment variables"""
        if isinstance(node.func, ast.Attribute):
            if (isinstance(node.func.value, ast.Name) and 
                node.func.value.id == 'os' and 
                node.func.attr in ['getenv', 'environ']):
                return True
        return False
        
    def _extract_env_info(self, node: ast.Call) -> Tuple[Optional[str], Optional[str]]:
        """Extract environment variable name and default value"""
        if not node.args:
            return None, None
            
        # Get variable name
        if isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
            var_name = node.args[0].value
        elif hasattr(ast, 'Str') and isinstance(node.args[0], ast.Str):
            var_name = node.args[0].s
        else:
            return None, None
            
        # Get default value if present
        default = None
        if len(node.args) > 1:
            if isinstance(node.args[1], ast.Constant):
                default = node.args[1].value
            elif hasattr(ast, 'Str') and isinstance(node.args[1], ast.Str):
                default = node.args[1].s
                
        return var_name, default
        
    def _extract_seed_info(self, node: ast.Call) -> Optional[XBOMSeedDeclaration]:
        """Extract seed/random state information"""
        seed_patterns = {
            'random.seed': 'random',
            'np.random.seed': 'numpy',
            'numpy.random.seed': 'numpy', 
            'torch.manual_seed': 'torch',
            'tf.random.set_seed': 'tensorflow'
        }
        
        call_name = self._get_call_name(node)
        if call_name in seed_patterns:
            seed_value = None
            if node.args:
                if isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, (int, float)):
                    seed_value = node.args[0].value
                elif hasattr(ast, 'Num') and isinstance(node.args[0], ast.Num):
                    seed_value = node.args[0].n
                    
            return XBOMSeedDeclaration(
                seed_type=seed_patterns[call_name],
                seed_value=seed_value,
                line_number=node.lineno
            )
        return None
        
    def _extract_config_info(self, node: ast.Call) -> Optional[XBOMConfigReference]:
        """Extract configuration file references"""
        config_patterns = ['load_config', 'read_config', 'yaml.load', 'json.load', 'configparser']
        
        call_name = self._get_call_name(node)
        if any(pattern in call_name for pattern in config_patterns):
            if node.args:
                config_path = None
                if isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                    config_path = node.args[0].value
                elif hasattr(ast, 'Str') and isinstance(node.args[0], ast.Str):
                    config_path = node.args[0].s
                    
                if config_path:
                    return XBOMConfigReference(
                        path=config_path,
                        hash_sha256=None,  # Will be computed later
                        size_bytes=None,   # Will be computed later
                        line_number=node.lineno
                    )
        return None
        
    def _is_cli_parser(self, node: ast.Call) -> bool:
        """Check if call creates CLI argument parser"""
        call_name = self._get_call_name(node)
        return 'ArgumentParser' in call_name or 'click' in call_name
        
    def _get_cli_parser_type(self, node: ast.Call) -> str:
        """Determine CLI parser type"""
        call_name = self._get_call_name(node)
        if 'ArgumentParser' in call_name:
            return 'argparse'
        elif 'click' in call_name:
            return 'click'
        return 'unknown'
        
    def _get_call_name(self, node: ast.Call) -> str:
        """Get full name of function call"""
        if isinstance(node.func, ast.Name):
            return node.func.id
        elif isinstance(node.func, ast.Attribute):
            if isinstance(node.func.value, ast.Name):
                return f"{node.func.value.id}.{node.func.attr}"
            else:
                return node.func.attr
        return ""
        
    def _is_main_block(self, node: ast.If) -> bool:
        """Check if this is a if __name__ == '__main__' block"""
        if isinstance(node.test, ast.Compare):
            if (isinstance(node.test.left, ast.Name) and 
                node.test.left.id == '__name__' and
                len(node.test.ops) == 1 and 
                isinstance(node.test.ops[0], ast.Eq) and
                len(node.test.comparators) == 1):
                
                comp = node.test.comparators[0]
                if isinstance(comp, ast.Constant) and comp.value == '__main__':
                    return True
                elif hasattr(ast, 'Str') and isinstance(comp, ast.Str) and comp.s == '__main__':
                    return True
        return False
        
    def _extract_function_args(self, node: ast.FunctionDef):
        """Extract function arguments for main function"""
        for arg in node.args.args:
            self.cli_args.append(arg.arg)


class XBOMSigner:
    """Cryptographic signing for XBOM files"""
    
    def __init__(self, key_path: Optional[Path] = None):
        self.key_path = key_path or Path("provenance/xbom_signing_key.pem")
        self.private_key = self._load_or_create_key()
        
    def _load_or_create_key(self) -> rsa.RSAPrivateKey:
        """Load existing signing key or create new one"""
        if self.key_path.exists():
            with open(self.key_path, 'rb') as f:
                return serialization.load_pem_private_key(f.read(), password=None)
        else:
            # Create new key
            key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
            
            # Ensure directory exists
            self.key_path.parent.mkdir(parents=True, exist_ok=True)
            
            # Save private key
            with open(self.key_path, 'wb') as f:
                f.write(key.private_bytes(
                    encoding=serialization.Encoding.PEM,
                    format=serialization.PrivateFormat.PKCS8,
                    encryption_algorithm=serialization.NoEncryption()
                ))
                
            # Save public key
            public_key_path = self.key_path.with_suffix('.pub')
            with open(public_key_path, 'wb') as f:
                f.write(key.public_key().public_bytes(
                    encoding=serialization.Encoding.PEM,
                    format=serialization.PublicFormat.SubjectPublicKeyInfo
                ))
                
            logging.info(f"Created new XBOM signing key pair: {self.key_path}")
            return key
            
    def sign_xbom(self, xbom: XBOM) -> str:
        """Create cryptographic signature for XBOM"""
        # Serialize XBOM without signature field
        xbom_copy = XBOM(**asdict(xbom))
        xbom_copy.signature = None
        xbom_json = json.dumps(asdict(xbom_copy), sort_keys=True, separators=(',', ':'))
        
        # Create signature
        signature = self.private_key.sign(
            xbom_json.encode('utf-8'),
            padding.PSS(
                mgf=padding.MGF1(hashes.SHA256()),
                salt_length=padding.PSS.MAX_LENGTH
            ),
            hashes.SHA256()
        )
        
        # Return base64 encoded signature
        import base64
        return base64.b64encode(signature).decode('utf-8')
        
    def verify_signature(self, xbom: XBOM) -> bool:
        """Verify XBOM signature"""
        if not xbom.signature:
            return False
            
        try:
            # Recreate canonical form
            xbom_copy = XBOM(**asdict(xbom))
            xbom_copy.signature = None
            xbom_json = json.dumps(asdict(xbom_copy), sort_keys=True, separators=(',', ':'))
            
            # Decode signature
            import base64
            signature_bytes = base64.b64decode(xbom.signature.encode('utf-8'))
            
            # Verify with public key
            public_key = self.private_key.public_key()
            public_key.verify(
                signature_bytes,
                xbom_json.encode('utf-8'),
                padding.PSS(
                    mgf=padding.MGF1(hashes.SHA256()),
                    salt_length=padding.PSS.MAX_LENGTH
                ),
                hashes.SHA256()
            )
            return True
        except Exception as e:
            logging.error(f"Signature verification failed: {e}")
            return False


class XBOMScanner:
    """Main XBOM static scanner"""
    
    def __init__(self, repo_root: Path):
        self.repo_root = repo_root
        self.signer = XBOMSigner(repo_root / "provenance" / "xbom_signing_key.pem")
        
    def scan_experiment(self, script_path: Path) -> XBOM:
        """Scan a single experiment script and generate XBOM"""
        logging.info(f"Scanning experiment: {script_path}")
        
        # Read source code
        with open(script_path, 'r', encoding='utf-8') as f:
            source_code = f.read()
            
        # Parse AST and analyze
        try:
            tree = ast.parse(source_code, filename=str(script_path))
            analyzer = ASTAnalyzer(source_code)
            analyzer.visit(tree)
        except SyntaxError as e:
            logging.error(f"Syntax error in {script_path}: {e}")
            raise
            
        # Generate metadata
        metadata = self._generate_metadata(script_path, source_code)
        
        # Post-process config file references
        for config_ref in analyzer.config_files:
            self._enrich_config_reference(config_ref)
            
        # Create entrypoint info
        entrypoint = XBOMEntrypoint(
            function_name=analyzer.main_function,
            expected_args=analyzer.cli_args,
            cli_parser_type=analyzer.cli_parser_type
        )
        
        # Create XBOM
        xbom = XBOM(
            metadata=metadata,
            imports=analyzer.imports,
            dataset_paths=analyzer.dataset_paths,
            config_files=analyzer.config_files,
            environment_vars=analyzer.environment_vars,
            seeds=analyzer.seeds,
            entrypoint=entrypoint
        )
        
        # Sign XBOM
        xbom.signature = self.signer.sign_xbom(xbom)
        
        return xbom
        
    def _generate_metadata(self, script_path: Path, source_code: str) -> XBOMMetadata:
        """Generate XBOM metadata"""
        
        # Get git SHA
        git_sha = self._get_git_sha()
        
        # Calculate script hash
        script_hash = hashlib.sha256(source_code.encode('utf-8')).hexdigest()
        
        # Make script path absolute and resolve relative to repo root
        script_abs_path = script_path.resolve()
        repo_abs_path = self.repo_root.resolve()
        
        try:
            relative_path = script_abs_path.relative_to(repo_abs_path)
        except ValueError:
            # If script is outside repo, use absolute path
            relative_path = script_abs_path
            
        return XBOMMetadata(
            git_sha=git_sha,
            script_path=str(relative_path),
            script_sha256=script_hash,
            script_size_bytes=len(source_code.encode('utf-8')),
            scan_timestamp=time.time(),
            scanner_version="1.0.0"
        )
        
    def _get_git_sha(self) -> str:
        """Get current git commit SHA"""
        try:
            result = subprocess.run(
                ['git', 'rev-parse', 'HEAD'],
                cwd=self.repo_root,
                capture_output=True,
                text=True,
                check=True
            )
            return result.stdout.strip()
        except subprocess.CalledProcessError:
            logging.warning("Could not get git SHA - using placeholder")
            return "unknown"
            
    def _enrich_config_reference(self, config_ref: XBOMConfigReference):
        """Add hash and size info to config file reference"""
        config_path = self.repo_root / config_ref.path
        if config_path.exists():
            with open(config_path, 'rb') as f:
                content = f.read()
                config_ref.hash_sha256 = hashlib.sha256(content).hexdigest()
                config_ref.size_bytes = len(content)
        else:
            logging.warning(f"Config file not found: {config_ref.path}")
            
    def save_xbom(self, xbom: XBOM, output_path: Path):
        """Save XBOM to JSON file"""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(asdict(xbom), f, indent=2, sort_keys=True)
            
        logging.info(f"XBOM saved to: {output_path}")
        
    def scan_experiments_directory(self, experiments_dir: Path, output_dir: Path):
        """Scan all experiments in directory"""
        if not experiments_dir.exists():
            logging.error(f"Experiments directory not found: {experiments_dir}")
            return
            
        python_files = list(experiments_dir.glob("**/*.py"))
        logging.info(f"Found {len(python_files)} Python files to scan")
        
        for script_path in python_files:
            try:
                # Generate XBOM
                xbom = self.scan_experiment(script_path)
                
                # Save XBOM
                output_name = script_path.stem + ".json"
                output_path = output_dir / output_name
                self.save_xbom(xbom, output_path)
                
                logging.info(f"✓ Processed: {script_path.name}")
                
            except Exception as e:
                logging.error(f"✗ Failed to process {script_path}: {e}")
                
    def validate_xbom(self, xbom_path: Path) -> bool:
        """Validate XBOM file signature and completeness"""
        try:
            with open(xbom_path) as f:
                xbom_data = json.load(f)
                
            # Reconstruct XBOM object with proper nested structure
            metadata = XBOMMetadata(**xbom_data["metadata"])
            imports = [XBOMImport(**imp) for imp in xbom_data["imports"]]
            dataset_paths = [XBOMDatasetReference(**ds) for ds in xbom_data["dataset_paths"]]
            config_files = [XBOMConfigReference(**cfg) for cfg in xbom_data["config_files"]]
            environment_vars = [XBOMEnvironmentVar(**env) for env in xbom_data["environment_vars"]]
            seeds = [XBOMSeedDeclaration(**seed) for seed in xbom_data["seeds"]]
            entrypoint = XBOMEntrypoint(**xbom_data["entrypoint"])
            
            xbom = XBOM(
                metadata=metadata,
                imports=imports,
                dataset_paths=dataset_paths,
                config_files=config_files,
                environment_vars=environment_vars,
                seeds=seeds,
                entrypoint=entrypoint,
                signature=xbom_data.get("signature")
            )
            
            # Verify signature
            if not self.signer.verify_signature(xbom):
                logging.error(f"Invalid signature: {xbom_path}")
                return False
                
            # Basic completeness check
            if not xbom.metadata.git_sha or not xbom.metadata.script_sha256:
                logging.error(f"Incomplete metadata: {xbom_path}")
                return False
                
            logging.info(f"✓ XBOM validation passed: {xbom_path}")
            return True
            
        except Exception as e:
            logging.error(f"XBOM validation failed: {xbom_path} - {e}")
            return False


def main():
    """Main CLI interface"""
    parser = argparse.ArgumentParser(
        description="XBOM Static Scanner - Generate Experiment Bills of Materials"
    )
    parser.add_argument("--experiments-dir", type=Path, default="experiments",
                       help="Directory containing experiment scripts")
    parser.add_argument("--output-dir", type=Path, default="provenance/xbom",
                       help="Output directory for XBOM files")
    parser.add_argument("--single-file", type=Path,
                       help="Scan single experiment file instead of directory")
    parser.add_argument("--validate", type=Path,
                       help="Validate existing XBOM file")
    parser.add_argument("--repo-root", type=Path, default=".",
                       help="Repository root directory")
    parser.add_argument("-v", "--verbose", action="store_true",
                       help="Enable verbose logging")
    
    args = parser.parse_args()
    
    # Configure logging
    level = logging.INFO if args.verbose else logging.WARNING
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    # Initialize scanner
    scanner = XBOMScanner(args.repo_root.resolve())
    
    if args.validate:
        # Validate single XBOM
        valid = scanner.validate_xbom(args.validate)
        sys.exit(0 if valid else 1)
        
    elif args.single_file:
        # Scan single file
        xbom = scanner.scan_experiment(args.single_file)
        output_name = args.single_file.stem + ".json"
        output_path = args.output_dir / output_name
        scanner.save_xbom(xbom, output_path)
        
    else:
        # Scan experiments directory
        scanner.scan_experiments_directory(args.experiments_dir, args.output_dir)
        
    logging.info("XBOM scanning completed")


if __name__ == "__main__":
    main()