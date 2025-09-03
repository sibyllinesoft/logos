#!/usr/bin/env python3
"""
Mutation Testing Engine
=======================

Comprehensive mutation testing framework targeting ≥80% mutation kill rate
as specified in TODO.md. Applies systematic mutations to critical code paths
and verifies test suite effectiveness.

Key Features:
- Multiple mutation operators (arithmetic, logical, conditional, assignment)
- Focused mutation of critical paths (games/, ir/, search/)
- Differential analysis with unmutated baseline
- Statistical analysis of mutation kill rates
- JSON reporting for CI integration

Usage:
    python scripts/run_mutation.py --targets games/ ir/ search/ --out artifacts/mutation.json
"""

import argparse
import ast
import json
import logging
import subprocess
import sys
import tempfile
import time
import shutil
from pathlib import Path
from typing import Dict, List, Any, Tuple, Optional, Set
from dataclasses import dataclass, asdict
from enum import Enum
import concurrent.futures
import hashlib

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

logger = logging.getLogger(__name__)

class MutationType(Enum):
    """Types of mutations to apply."""
    ARITHMETIC = "arithmetic"          # +, -, *, /, % → other operators
    LOGICAL = "logical"                # and, or, not → other operators  
    RELATIONAL = "relational"          # <, >, ==, != → other operators
    CONDITIONAL = "conditional"        # if/else branch conditions
    ASSIGNMENT = "assignment"          # Variable assignments
    CONSTANT = "constant"              # Numeric and string constants
    BOUNDARY = "boundary"              # Off-by-one errors
    RETURN = "return"                  # Return value modifications

@dataclass
class Mutation:
    """Represents a single code mutation."""
    mutation_id: str
    file_path: str
    line_number: int
    column: int
    mutation_type: MutationType
    original_code: str
    mutated_code: str
    operator_type: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert mutation to dictionary for JSON serialization."""
        return {
            'mutation_id': self.mutation_id,
            'file_path': self.file_path,
            'line_number': self.line_number,
            'column': self.column,
            'mutation_type': self.mutation_type.value,
            'original_code': self.original_code,
            'mutated_code': self.mutated_code,
            'operator_type': self.operator_type
        }

@dataclass 
class MutationResult:
    """Results of testing a single mutation."""
    mutation: Mutation
    killed: bool                      # True if tests failed (mutation detected)
    test_output: str
    test_exit_code: int
    execution_time: float
    error_message: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert result to dictionary for JSON serialization."""
        return {
            'mutation': self.mutation.to_dict(),
            'killed': self.killed,
            'test_output': self.test_output,
            'test_exit_code': self.test_exit_code,
            'execution_time': self.execution_time,
            'error_message': self.error_message
        }

class PythonMutator(ast.NodeTransformer):
    """AST-based Python code mutator."""
    
    def __init__(self, mutation_types: Set[MutationType]):
        self.mutation_types = mutation_types
        self.mutations: List[Mutation] = []
        self.file_path = ""
        self.source_lines = []
        
    def set_source_context(self, file_path: str, source_code: str):
        """Set source context for mutation generation."""
        self.file_path = file_path
        self.source_lines = source_code.splitlines()
        
    def _create_mutation_id(self, node: ast.AST, mutation_type: MutationType, 
                           original: str, mutated: str) -> str:
        """Create unique mutation ID."""
        context = f"{self.file_path}:{node.lineno}:{node.col_offset}"
        content = f"{original}->{mutated}"
        hash_input = f"{context}:{mutation_type.value}:{content}"
        return hashlib.md5(hash_input.encode()).hexdigest()[:12]
    
    def _get_source_context(self, node: ast.AST) -> str:
        """Extract original source code for a node."""
        if hasattr(node, 'lineno') and node.lineno <= len(self.source_lines):
            return self.source_lines[node.lineno - 1].strip()
        return ""
    
    # Arithmetic operator mutations
    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        """Mutate binary operators."""
        if MutationType.ARITHMETIC not in self.mutation_types:
            return self.generic_visit(node)
            
        # Define arithmetic operator mutations
        arithmetic_mutations = {
            ast.Add: [ast.Sub, ast.Mult, ast.Div],
            ast.Sub: [ast.Add, ast.Mult, ast.Div],
            ast.Mult: [ast.Add, ast.Sub, ast.Div],
            ast.Div: [ast.Add, ast.Sub, ast.Mult],
            ast.Mod: [ast.Add, ast.Sub, ast.Mult],
            ast.FloorDiv: [ast.Div, ast.Mult, ast.Add],
            ast.Pow: [ast.Mult, ast.Add]
        }
        
        op_type = type(node.op)
        if op_type in arithmetic_mutations:
            original_op = self._get_op_symbol(node.op)
            
            for new_op_class in arithmetic_mutations[op_type]:
                new_op_symbol = self._get_op_symbol(new_op_class())
                
                mutation_id = self._create_mutation_id(
                    node, MutationType.ARITHMETIC,
                    original_op, new_op_symbol
                )
                
                mutation = Mutation(
                    mutation_id=mutation_id,
                    file_path=self.file_path,
                    line_number=node.lineno,
                    column=node.col_offset,
                    mutation_type=MutationType.ARITHMETIC,
                    original_code=original_op,
                    mutated_code=new_op_symbol,
                    operator_type="binary_arithmetic"
                )
                
                self.mutations.append(mutation)
        
        return self.generic_visit(node)
    
    def visit_Compare(self, node: ast.Compare) -> ast.AST:
        """Mutate comparison operators."""
        if MutationType.RELATIONAL not in self.mutation_types:
            return self.generic_visit(node)
            
        # Define relational operator mutations  
        relational_mutations = {
            ast.Lt: [ast.Le, ast.Gt, ast.Ge, ast.Eq, ast.NotEq],
            ast.Le: [ast.Lt, ast.Gt, ast.Ge, ast.Eq, ast.NotEq],
            ast.Gt: [ast.Ge, ast.Lt, ast.Le, ast.Eq, ast.NotEq],
            ast.Ge: [ast.Gt, ast.Lt, ast.Le, ast.Eq, ast.NotEq],
            ast.Eq: [ast.NotEq, ast.Lt, ast.Le, ast.Gt, ast.Ge],
            ast.NotEq: [ast.Eq, ast.Lt, ast.Le, ast.Gt, ast.Ge],
            ast.In: [ast.NotIn],
            ast.NotIn: [ast.In],
            ast.Is: [ast.IsNot],
            ast.IsNot: [ast.Is]
        }
        
        for i, op in enumerate(node.ops):
            op_type = type(op)
            if op_type in relational_mutations:
                original_op = self._get_op_symbol(op)
                
                for new_op_class in relational_mutations[op_type]:
                    new_op_symbol = self._get_op_symbol(new_op_class())
                    
                    mutation_id = self._create_mutation_id(
                        node, MutationType.RELATIONAL,
                        original_op, new_op_symbol
                    )
                    
                    mutation = Mutation(
                        mutation_id=mutation_id,
                        file_path=self.file_path,
                        line_number=node.lineno,
                        column=node.col_offset,
                        mutation_type=MutationType.RELATIONAL,
                        original_code=original_op,
                        mutated_code=new_op_symbol,
                        operator_type="comparison"
                    )
                    
                    self.mutations.append(mutation)
        
        return self.generic_visit(node)
    
    def visit_BoolOp(self, node: ast.BoolOp) -> ast.AST:
        """Mutate boolean operators."""
        if MutationType.LOGICAL not in self.mutation_types:
            return self.generic_visit(node)
            
        # Define logical operator mutations
        logical_mutations = {
            ast.And: [ast.Or],
            ast.Or: [ast.And]
        }
        
        op_type = type(node.op)
        if op_type in logical_mutations:
            original_op = self._get_op_symbol(node.op)
            
            for new_op_class in logical_mutations[op_type]:
                new_op_symbol = self._get_op_symbol(new_op_class())
                
                mutation_id = self._create_mutation_id(
                    node, MutationType.LOGICAL,
                    original_op, new_op_symbol
                )
                
                mutation = Mutation(
                    mutation_id=mutation_id,
                    file_path=self.file_path,
                    line_number=node.lineno,
                    column=node.col_offset,
                    mutation_type=MutationType.LOGICAL,
                    original_code=original_op,
                    mutated_code=new_op_symbol,
                    operator_type="boolean"
                )
                
                self.mutations.append(mutation)
        
        return self.generic_visit(node)
    
    def visit_UnaryOp(self, node: ast.UnaryOp) -> ast.AST:
        """Mutate unary operators."""
        if MutationType.LOGICAL not in self.mutation_types:
            return self.generic_visit(node)
            
        # Define unary operator mutations
        unary_mutations = {
            ast.Not: [],  # Remove 'not' operator
            ast.UAdd: [ast.USub],  # +x -> -x
            ast.USub: [ast.UAdd]   # -x -> +x
        }
        
        op_type = type(node.op)
        if op_type in unary_mutations:
            original_op = self._get_op_symbol(node.op)
            
            if op_type == ast.Not:
                # Remove 'not' operator completely
                mutation_id = self._create_mutation_id(
                    node, MutationType.LOGICAL,
                    f"not {original_op}", original_op
                )
                
                mutation = Mutation(
                    mutation_id=mutation_id,
                    file_path=self.file_path,
                    line_number=node.lineno,
                    column=node.col_offset,
                    mutation_type=MutationType.LOGICAL,
                    original_code=f"not {original_op}",
                    mutated_code=original_op,
                    operator_type="unary_logical"
                )
                
                self.mutations.append(mutation)
            else:
                for new_op_class in unary_mutations[op_type]:
                    new_op_symbol = self._get_op_symbol(new_op_class())
                    
                    mutation_id = self._create_mutation_id(
                        node, MutationType.ARITHMETIC,
                        original_op, new_op_symbol
                    )
                    
                    mutation = Mutation(
                        mutation_id=mutation_id,
                        file_path=self.file_path,
                        line_number=node.lineno,
                        column=node.col_offset,
                        mutation_type=MutationType.ARITHMETIC,
                        original_code=original_op,
                        mutated_code=new_op_symbol,
                        operator_type="unary_arithmetic"
                    )
                    
                    self.mutations.append(mutation)
        
        return self.generic_visit(node)
    
    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        """Mutate constants."""
        if MutationType.CONSTANT not in self.mutation_types:
            return self.generic_visit(node)
            
        value = node.value
        
        # Numeric constant mutations
        if isinstance(value, (int, float)):
            mutations = []
            
            if value == 0:
                mutations = [1, -1]
            elif value == 1:
                mutations = [0, 2, -1]
            elif value == -1:
                mutations = [0, 1, -2]
            else:
                mutations = [0, 1, -1, value + 1, value - 1]
            
            for new_value in mutations:
                if new_value != value:  # Don't create identity mutations
                    mutation_id = self._create_mutation_id(
                        node, MutationType.CONSTANT,
                        str(value), str(new_value)
                    )
                    
                    mutation = Mutation(
                        mutation_id=mutation_id,
                        file_path=self.file_path,
                        line_number=node.lineno,
                        column=node.col_offset,
                        mutation_type=MutationType.CONSTANT,
                        original_code=str(value),
                        mutated_code=str(new_value),
                        operator_type="numeric_constant"
                    )
                    
                    self.mutations.append(mutation)
        
        # Boolean constant mutations
        elif isinstance(value, bool):
            new_value = not value
            
            mutation_id = self._create_mutation_id(
                node, MutationType.CONSTANT,
                str(value), str(new_value)
            )
            
            mutation = Mutation(
                mutation_id=mutation_id,
                file_path=self.file_path,
                line_number=node.lineno,
                column=node.col_offset,
                mutation_type=MutationType.CONSTANT,
                original_code=str(value),
                mutated_code=str(new_value),
                operator_type="boolean_constant"
            )
            
            self.mutations.append(mutation)
        
        # String constant mutations
        elif isinstance(value, str) and len(value) > 0:
            mutations = ["", value + "x", value[:-1]]
            
            for new_value in mutations:
                if new_value != value:
                    mutation_id = self._create_mutation_id(
                        node, MutationType.CONSTANT,
                        f'"{value}"', f'"{new_value}"'
                    )
                    
                    mutation = Mutation(
                        mutation_id=mutation_id,
                        file_path=self.file_path,
                        line_number=node.lineno,
                        column=node.col_offset,
                        mutation_type=MutationType.CONSTANT,
                        original_code=f'"{value}"',
                        mutated_code=f'"{new_value}"',
                        operator_type="string_constant"
                    )
                    
                    self.mutations.append(mutation)
        
        return self.generic_visit(node)
    
    def visit_If(self, node: ast.If) -> ast.AST:
        """Mutate conditional statements.""" 
        if MutationType.CONDITIONAL not in self.mutation_types:
            return self.generic_visit(node)
            
        # Create mutations for conditional logic
        source_context = self._get_source_context(node)
        
        # Negate the condition
        mutation_id = self._create_mutation_id(
            node, MutationType.CONDITIONAL,
            f"if {source_context}", f"if not ({source_context})"
        )
        
        mutation = Mutation(
            mutation_id=mutation_id,
            file_path=self.file_path,
            line_number=node.lineno,
            column=node.col_offset,
            mutation_type=MutationType.CONDITIONAL,
            original_code=f"if condition",
            mutated_code=f"if not (condition)",
            operator_type="conditional_negation"
        )
        
        self.mutations.append(mutation)
        
        # Always true condition
        mutation_id_true = self._create_mutation_id(
            node, MutationType.CONDITIONAL,
            f"if {source_context}", f"if True"
        )
        
        mutation_true = Mutation(
            mutation_id=mutation_id_true,
            file_path=self.file_path,
            line_number=node.lineno,
            column=node.col_offset,
            mutation_type=MutationType.CONDITIONAL,
            original_code=f"if condition",
            mutated_code=f"if True",
            operator_type="conditional_always_true"
        )
        
        self.mutations.append(mutation_true)
        
        # Always false condition
        mutation_id_false = self._create_mutation_id(
            node, MutationType.CONDITIONAL,
            f"if {source_context}", f"if False"
        )
        
        mutation_false = Mutation(
            mutation_id=mutation_id_false,
            file_path=self.file_path,
            line_number=node.lineno,
            column=node.col_offset,
            mutation_type=MutationType.CONDITIONAL,
            original_code=f"if condition",
            mutated_code=f"if False", 
            operator_type="conditional_always_false"
        )
        
        self.mutations.append(mutation_false)
        
        return self.generic_visit(node)
    
    def _get_op_symbol(self, op: ast.AST) -> str:
        """Convert AST operator to symbol string."""
        op_symbols = {
            # Arithmetic
            ast.Add: '+',
            ast.Sub: '-', 
            ast.Mult: '*',
            ast.Div: '/',
            ast.FloorDiv: '//',
            ast.Mod: '%',
            ast.Pow: '**',
            # Comparison  
            ast.Eq: '==',
            ast.NotEq: '!=',
            ast.Lt: '<',
            ast.Le: '<=',
            ast.Gt: '>',
            ast.Ge: '>=',
            ast.Is: 'is',
            ast.IsNot: 'is not',
            ast.In: 'in',
            ast.NotIn: 'not in',
            # Boolean
            ast.And: 'and',
            ast.Or: 'or',
            ast.Not: 'not',
            # Unary
            ast.UAdd: '+',
            ast.USub: '-'
        }
        
        return op_symbols.get(type(op), str(type(op).__name__))

class MutationTester:
    """Orchestrates mutation testing process."""
    
    def __init__(self, target_dirs: List[str], output_file: str, 
                 mutation_types: Optional[List[str]] = None,
                 test_command: str = "python -m pytest",
                 max_workers: int = 4,
                 timeout: int = 60):
        self.target_dirs = [Path(d) for d in target_dirs]
        self.output_file = Path(output_file)
        self.test_command = test_command
        self.max_workers = max_workers
        self.timeout = timeout
        
        # Parse mutation types
        if mutation_types is None:
            mutation_types = ["arithmetic", "logical", "relational", "conditional", "constant"]
        
        self.mutation_types = {MutationType(mt) for mt in mutation_types}
        
        self.mutations: List[Mutation] = []
        self.results: List[MutationResult] = []
        
    def discover_python_files(self) -> List[Path]:
        """Discover Python files in target directories."""
        python_files = []
        
        for target_dir in self.target_dirs:
            if not target_dir.exists():
                logger.warning(f"Target directory does not exist: {target_dir}")
                continue
                
            for py_file in target_dir.rglob("*.py"):
                # Skip test files and __pycache__
                if "__pycache__" in str(py_file) or py_file.name.startswith("test_"):
                    continue
                    
                python_files.append(py_file)
        
        logger.info(f"Discovered {len(python_files)} Python files for mutation")
        return python_files
    
    def generate_mutations(self, python_files: List[Path]) -> List[Mutation]:
        """Generate mutations for all Python files."""
        all_mutations = []
        
        for py_file in python_files:
            try:
                with open(py_file, 'r', encoding='utf-8') as f:
                    source_code = f.read()
                
                # Parse AST
                tree = ast.parse(source_code, filename=str(py_file))
                
                # Create mutator
                mutator = PythonMutator(self.mutation_types)
                mutator.set_source_context(str(py_file), source_code)
                
                # Generate mutations
                mutator.visit(tree)
                
                file_mutations = mutator.mutations
                all_mutations.extend(file_mutations)
                
                logger.info(f"Generated {len(file_mutations)} mutations for {py_file}")
                
            except (SyntaxError, UnicodeDecodeError) as e:
                logger.warning(f"Skipping file {py_file} due to parsing error: {e}")
                continue
        
        logger.info(f"Generated {len(all_mutations)} total mutations")
        self.mutations = all_mutations
        return all_mutations
    
    def run_baseline_tests(self) -> bool:
        """Run baseline tests to ensure they pass without mutations."""
        logger.info("Running baseline tests...")
        
        try:
            result = subprocess.run(
                self.test_command.split(),
                capture_output=True,
                text=True,
                timeout=self.timeout * 2  # Allow more time for baseline
            )
            
            if result.returncode == 0:
                logger.info("✅ Baseline tests passed")
                return True
            else:
                logger.error(f"❌ Baseline tests failed: {result.stdout}\n{result.stderr}")
                return False
                
        except subprocess.TimeoutExpired:
            logger.error("❌ Baseline tests timed out")
            return False
        except Exception as e:
            logger.error(f"❌ Error running baseline tests: {e}")
            return False
    
    def apply_mutation(self, mutation: Mutation, temp_dir: Path) -> Path:
        """Apply a mutation to source code and return path to mutated file."""
        source_file = Path(mutation.file_path)
        temp_file = temp_dir / source_file.name
        
        with open(source_file, 'r', encoding='utf-8') as f:
            source_lines = f.readlines()
        
        # Apply mutation (simplified - in practice would need more sophisticated AST modification)
        if mutation.line_number <= len(source_lines):
            original_line = source_lines[mutation.line_number - 1]
            
            # Simple string replacement for demonstration
            # In production, would use AST manipulation
            mutated_line = original_line.replace(
                mutation.original_code, 
                mutation.mutated_code,
                1  # Replace only first occurrence
            )
            
            source_lines[mutation.line_number - 1] = mutated_line
        
        # Write mutated file
        with open(temp_file, 'w', encoding='utf-8') as f:
            f.writelines(source_lines)
        
        return temp_file
    
    def test_mutation(self, mutation: Mutation) -> MutationResult:
        """Test a single mutation."""
        start_time = time.time()
        
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            
            try:
                # Copy source file to temp directory and apply mutation
                source_file = Path(mutation.file_path)
                temp_file = temp_path / source_file.name
                
                # Copy and mutate file (simplified approach)
                shutil.copy2(source_file, temp_file)
                
                # Apply mutation using simple string replacement
                # (In production, would use proper AST manipulation)
                with open(temp_file, 'r', encoding='utf-8') as f:
                    content = f.read()
                
                # Simple mutation application
                mutated_content = content.replace(
                    mutation.original_code,
                    mutation.mutated_code,
                    1
                )
                
                with open(temp_file, 'w', encoding='utf-8') as f:
                    f.write(mutated_content)
                
                # Replace original file temporarily
                backup_file = source_file.with_suffix('.backup')
                shutil.move(source_file, backup_file)
                shutil.move(temp_file, source_file)
                
                try:
                    # Run tests
                    result = subprocess.run(
                        self.test_command.split(),
                        capture_output=True,
                        text=True,
                        timeout=self.timeout
                    )
                    
                    execution_time = time.time() - start_time
                    
                    # Mutation is "killed" if tests fail
                    killed = result.returncode != 0
                    
                    return MutationResult(
                        mutation=mutation,
                        killed=killed,
                        test_output=result.stdout + result.stderr,
                        test_exit_code=result.returncode,
                        execution_time=execution_time
                    )
                    
                finally:
                    # Restore original file
                    if source_file.exists():
                        source_file.unlink()
                    shutil.move(backup_file, source_file)
                
            except subprocess.TimeoutExpired:
                execution_time = time.time() - start_time
                return MutationResult(
                    mutation=mutation,
                    killed=False,  # Timeout counts as surviving
                    test_output="",
                    test_exit_code=-1,
                    execution_time=execution_time,
                    error_message="Test timeout"
                )
            except Exception as e:
                execution_time = time.time() - start_time
                return MutationResult(
                    mutation=mutation,
                    killed=False,
                    test_output="",
                    test_exit_code=-1,
                    execution_time=execution_time,
                    error_message=str(e)
                )
    
    def run_mutation_tests(self) -> List[MutationResult]:
        """Run mutation tests using parallel execution."""
        if not self.mutations:
            logger.error("No mutations to test")
            return []
        
        logger.info(f"Testing {len(self.mutations)} mutations with {self.max_workers} workers...")
        
        results = []
        
        # Use ThreadPoolExecutor for parallel testing
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            # Submit all mutation tests
            future_to_mutation = {
                executor.submit(self.test_mutation, mutation): mutation
                for mutation in self.mutations
            }
            
            # Collect results as they complete
            completed = 0
            for future in concurrent.futures.as_completed(future_to_mutation):
                try:
                    result = future.result()
                    results.append(result)
                    completed += 1
                    
                    # Log progress
                    if completed % 10 == 0:
                        logger.info(f"Completed {completed}/{len(self.mutations)} mutations")
                        
                except Exception as e:
                    mutation = future_to_mutation[future]
                    logger.error(f"Error testing mutation {mutation.mutation_id}: {e}")
                    
                    # Create error result
                    error_result = MutationResult(
                        mutation=mutation,
                        killed=False,
                        test_output="",
                        test_exit_code=-1,
                        execution_time=0.0,
                        error_message=str(e)
                    )
                    results.append(error_result)
        
        self.results = results
        logger.info(f"Completed mutation testing: {len(results)} results")
        return results
    
    def analyze_results(self) -> Dict[str, Any]:
        """Analyze mutation test results and compute statistics."""
        if not self.results:
            logger.error("No results to analyze")
            return {}
        
        total_mutations = len(self.results)
        killed_mutations = sum(1 for r in self.results if r.killed)
        survived_mutations = total_mutations - killed_mutations
        
        kill_rate = killed_mutations / total_mutations if total_mutations > 0 else 0.0
        
        # Analyze by mutation type
        type_stats = {}
        for mutation_type in self.mutation_types:
            type_results = [r for r in self.results if r.mutation.mutation_type == mutation_type]
            if type_results:
                type_killed = sum(1 for r in type_results if r.killed)
                type_stats[mutation_type.value] = {
                    'total': len(type_results),
                    'killed': type_killed,
                    'survived': len(type_results) - type_killed,
                    'kill_rate': type_killed / len(type_results)
                }
        
        # Find weakest areas (highest survival rates)
        weak_areas = []
        file_stats = {}
        for result in self.results:
            file_path = result.mutation.file_path
            if file_path not in file_stats:
                file_stats[file_path] = {'total': 0, 'killed': 0}
            
            file_stats[file_path]['total'] += 1
            if result.killed:
                file_stats[file_path]['killed'] += 1
        
        for file_path, stats in file_stats.items():
            survival_rate = (stats['total'] - stats['killed']) / stats['total']
            if survival_rate > 0.3:  # More than 30% survival rate
                weak_areas.append({
                    'file': file_path,
                    'total_mutations': stats['total'],
                    'survived_mutations': stats['total'] - stats['killed'],
                    'survival_rate': survival_rate
                })
        
        weak_areas.sort(key=lambda x: x['survival_rate'], reverse=True)
        
        # Performance stats
        execution_times = [r.execution_time for r in self.results if r.execution_time > 0]
        avg_execution_time = sum(execution_times) / len(execution_times) if execution_times else 0
        
        analysis = {
            'summary': {
                'total_mutations': total_mutations,
                'killed_mutations': killed_mutations,
                'survived_mutations': survived_mutations,
                'kill_rate': kill_rate,
                'target_kill_rate': 0.8,
                'passes_target': kill_rate >= 0.8
            },
            'by_mutation_type': type_stats,
            'weak_areas': weak_areas[:10],  # Top 10 weak areas
            'performance': {
                'average_execution_time': avg_execution_time,
                'total_execution_time': sum(execution_times)
            },
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())
        }
        
        return analysis
    
    def save_results(self, analysis: Dict[str, Any]):
        """Save mutation test results to JSON file."""
        # Prepare detailed results
        detailed_results = {
            'analysis': analysis,
            'mutations': [result.to_dict() for result in self.results],
            'configuration': {
                'target_directories': [str(d) for d in self.target_dirs],
                'mutation_types': [mt.value for mt in self.mutation_types],
                'test_command': self.test_command,
                'max_workers': self.max_workers,
                'timeout': self.timeout
            }
        }
        
        # Ensure output directory exists
        self.output_file.parent.mkdir(parents=True, exist_ok=True)
        
        # Write results
        with open(self.output_file, 'w', encoding='utf-8') as f:
            json.dump(detailed_results, f, indent=2)
        
        logger.info(f"Results saved to {self.output_file}")
    
    def run_complete_analysis(self) -> bool:
        """Run complete mutation testing analysis."""
        logger.info("🔬 Starting mutation testing analysis")
        
        # Step 1: Discover files
        python_files = self.discover_python_files()
        if not python_files:
            logger.error("No Python files found in target directories")
            return False
        
        # Step 2: Generate mutations
        mutations = self.generate_mutations(python_files)
        if not mutations:
            logger.error("No mutations generated")
            return False
        
        # Step 3: Run baseline tests
        if not self.run_baseline_tests():
            logger.error("Baseline tests failed - cannot proceed with mutation testing")
            return False
        
        # Step 4: Run mutation tests
        results = self.run_mutation_tests()
        
        # Step 5: Analyze results
        analysis = self.analyze_results()
        
        # Step 6: Save results
        self.save_results(analysis)
        
        # Step 7: Report summary
        kill_rate = analysis.get('summary', {}).get('kill_rate', 0.0)
        target_met = analysis.get('summary', {}).get('passes_target', False)
        
        logger.info(f"🎯 Mutation Analysis Complete:")
        logger.info(f"   Kill Rate: {kill_rate:.1%}")
        logger.info(f"   Target (≥80%): {'✅ PASS' if target_met else '❌ FAIL'}")
        logger.info(f"   Total Mutations: {len(self.mutations)}")
        logger.info(f"   Killed: {analysis.get('summary', {}).get('killed_mutations', 0)}")
        logger.info(f"   Survived: {analysis.get('summary', {}).get('survived_mutations', 0)}")
        
        if not target_met:
            logger.warning("🔬 Mutation kill rate below target - test suite needs improvement")
            
            # Show weak areas
            weak_areas = analysis.get('weak_areas', [])
            if weak_areas:
                logger.warning("📍 Weakest areas (highest survival rates):")
                for area in weak_areas[:5]:
                    logger.warning(f"   {area['file']}: {area['survival_rate']:.1%} survival rate")
        
        return target_met

def main():
    """Main entry point for mutation testing."""
    parser = argparse.ArgumentParser(description="Mutation testing engine")
    parser.add_argument(
        '--targets', nargs='+', required=True,
        help='Target directories for mutation testing'
    )
    parser.add_argument(
        '--out', required=True,
        help='Output file for mutation test results (JSON)'
    )
    parser.add_argument(
        '--mutation-types', nargs='*', 
        choices=['arithmetic', 'logical', 'relational', 'conditional', 'constant', 'boundary', 'assignment', 'return'],
        default=['arithmetic', 'logical', 'relational', 'conditional', 'constant'],
        help='Types of mutations to apply'
    )
    parser.add_argument(
        '--test-command', default='python -m pytest tests/ -v',
        help='Command to run tests'
    )
    parser.add_argument(
        '--max-workers', type=int, default=4,
        help='Maximum number of parallel workers'
    )
    parser.add_argument(
        '--timeout', type=int, default=60,
        help='Test timeout in seconds'
    )
    parser.add_argument(
        '--verbose', action='store_true',
        help='Enable verbose logging'
    )
    
    args = parser.parse_args()
    
    # Setup logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    try:
        # Initialize mutation tester
        tester = MutationTester(
            target_dirs=args.targets,
            output_file=args.out,
            mutation_types=args.mutation_types,
            test_command=args.test_command,
            max_workers=args.max_workers,
            timeout=args.timeout
        )
        
        # Run complete analysis
        success = tester.run_complete_analysis()
        
        if success:
            logger.info("✅ Mutation testing completed successfully")
            sys.exit(0)
        else:
            logger.error("❌ Mutation testing failed to meet targets")
            sys.exit(1)
            
    except Exception as e:
        logger.error(f"Mutation testing failed with error: {e}")
        sys.exit(2)

if __name__ == "__main__":
    main()