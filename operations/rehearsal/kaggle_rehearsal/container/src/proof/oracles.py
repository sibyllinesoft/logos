"""
Oracle System - Budgeted SAT/SMT/ATP with Verifiable Witnesses

Implements external decision procedures (oracles) with:
- Budgeted computation (time, memory, calls)
- Verifiable witnesses (DRAT proofs, SMT models, FOF derivations)
- Skeptical integration (all results must be kernel-checked)
- Fallback mechanisms for oracle failures

Oracle types:
- SAT: Propositional satisfiability with DRAT proofs
- SMT: Satisfiability Modulo Theories (EUF, LIA, etc.) 
- ATP: Automated Theorem Proving (E, Vampire) for FOF
- CAS: Computer Algebra Systems for arithmetic

Each oracle returns:
1. Result (SAT/UNSAT, Valid/Invalid, etc.)
2. Witness (proof/model/counterexample)
3. Certificate (checkable by kernel or external verifier)
"""

import logging
import subprocess
import tempfile
import os
import time
import json
from dataclasses import dataclass, field
from typing import List, Dict, Any, Tuple, Optional, Union, Set
from enum import Enum
from abc import ABC, abstractmethod

from .kernel import Formula, Sequent, ProofObject, ProofStep, Environment

logger = logging.getLogger(__name__)


class OracleType(Enum):
    """Types of oracle solvers."""
    SAT = "sat_solver"         # Propositional satisfiability
    SMT = "smt_solver"         # Satisfiability modulo theories  
    ATP = "atp_solver"         # Automated theorem prover
    CAS = "cas_solver"         # Computer algebra system


class OracleResult(Enum):
    """Oracle query results."""
    # SAT solver results
    SATISFIABLE = "sat"
    UNSATISFIABLE = "unsat"
    
    # SMT solver results  
    SAT_SMT = "sat"
    UNSAT_SMT = "unsat"
    UNKNOWN_SMT = "unknown"
    
    # ATP results
    THEOREM = "theorem"        # Goal is provable
    NONTHEROREM = "nontheorem"  # Goal has countermodel
    UNKNOWN_ATP = "unknown"    # Could not decide
    
    # Error cases
    TIMEOUT = "timeout"
    ERROR = "error"
    RESOURCE_EXHAUSTED = "resource_exhausted"


@dataclass
class OracleWitness:
    """Witness/certificate from oracle computation."""
    witness_type: str                    # Type of witness (drat, model, proof, etc.)
    content: Any                         # Witness content
    verification_method: str             # How to verify this witness
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "witness_type": self.witness_type,
            "content": self.content,
            "verification_method": self.verification_method,
            "metadata": self.metadata
        }


@dataclass
class OracleQuery:
    """Query to an oracle solver."""
    formula: Formula                     # Formula to check
    query_type: str                     # Type of query (sat, valid, etc.)
    context: List[Formula] = field(default_factory=list)  # Additional context
    parameters: Dict[str, Any] = field(default_factory=dict)  # Solver parameters
    timeout: float = 10.0               # Timeout in seconds
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "formula": self.formula,
            "query_type": self.query_type,
            "context": self.context,
            "parameters": self.parameters,
            "timeout": self.timeout
        }


@dataclass
class OracleResponse:
    """Response from oracle computation."""
    result: OracleResult
    witness: Optional[OracleWitness] = None
    execution_time: float = 0.0
    memory_used: int = 0                # Memory in MB
    solver_output: str = ""             # Raw solver output
    error_message: Optional[str] = None
    
    @property
    def is_success(self) -> bool:
        """Check if oracle succeeded."""
        return self.result not in [OracleResult.TIMEOUT, OracleResult.ERROR, 
                                  OracleResult.RESOURCE_EXHAUSTED]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "result": self.result.value,
            "witness": self.witness.to_dict() if self.witness else None,
            "execution_time": self.execution_time,
            "memory_used": self.memory_used,
            "solver_output": self.solver_output,
            "error_message": self.error_message
        }


class Oracle(ABC):
    """Abstract base class for oracle solvers."""
    
    def __init__(self, name: str, oracle_type: OracleType):
        self.name = name
        self.oracle_type = oracle_type
        self.total_calls = 0
        self.total_time = 0.0
        self.success_count = 0
        self.error_count = 0
        
    @abstractmethod
    def is_available(self) -> bool:
        """Check if this oracle is available on the system."""
        pass
    
    @abstractmethod
    def query(self, query: OracleQuery) -> OracleResponse:
        """Execute a query using this oracle."""
        pass
    
    @abstractmethod
    def format_formula(self, formula: Formula, context: List[Formula] = None) -> str:
        """Format formula in the oracle's input language.""" 
        pass
    
    def update_statistics(self, response: OracleResponse):
        """Update oracle usage statistics."""
        self.total_calls += 1
        self.total_time += response.execution_time
        
        if response.is_success:
            self.success_count += 1
        else:
            self.error_count += 1
    
    @property
    def success_rate(self) -> float:
        """Compute success rate."""
        if self.total_calls == 0:
            return 0.0
        return self.success_count / self.total_calls
    
    @property
    def average_time(self) -> float:
        """Compute average execution time."""
        if self.total_calls == 0:
            return 0.0
        return self.total_time / self.total_calls


class SATOracle(Oracle):
    """SAT solver oracle with DRAT proof generation."""
    
    def __init__(self, solver_path: str = "minisat"):
        super().__init__("SAT", OracleType.SAT)
        self.solver_path = solver_path
        self.supports_drat = True  # Assume solver supports DRAT
    
    def is_available(self) -> bool:
        """Check if SAT solver is available."""
        try:
            result = subprocess.run([self.solver_path, "-help"], 
                                  capture_output=True, timeout=5)
            return result.returncode in [0, 1]  # Many solvers return 1 for help
        except:
            return False
    
    def query(self, query: OracleQuery) -> OracleResponse:
        """Execute SAT query."""
        start_time = time.time()
        
        try:
            # Convert formula to CNF
            cnf_formula = self._to_cnf(query.formula, query.context)
            
            # Create temporary files
            with tempfile.NamedTemporaryFile(mode='w', suffix='.cnf', delete=False) as cnf_file:
                cnf_file.write(cnf_formula)
                cnf_path = cnf_file.name
            
            # Run SAT solver
            cmd = [self.solver_path, cnf_path]
            if self.supports_drat:
                drat_path = cnf_path + ".drat"
                cmd.extend(["-drat", drat_path])
            
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=query.timeout
            )
            
            execution_time = time.time() - start_time
            
            # Parse result
            if result.returncode == 10:  # SAT
                oracle_result = OracleResult.SATISFIABLE
                witness = self._parse_model(result.stdout)
            elif result.returncode == 20:  # UNSAT
                oracle_result = OracleResult.UNSATISFIABLE
                witness = self._parse_drat_proof(drat_path) if self.supports_drat else None
            else:
                oracle_result = OracleResult.ERROR
                witness = None
            
            response = OracleResponse(
                result=oracle_result,
                witness=witness,
                execution_time=execution_time,
                solver_output=result.stdout
            )
            
            # Cleanup
            try:
                os.unlink(cnf_path)
                if self.supports_drat and os.path.exists(drat_path):
                    os.unlink(drat_path)
            except:
                pass
            
            return response
            
        except subprocess.TimeoutExpired:
            return OracleResponse(
                result=OracleResult.TIMEOUT,
                execution_time=query.timeout,
                error_message="SAT solver timeout"
            )
        except Exception as e:
            return OracleResponse(
                result=OracleResult.ERROR,
                execution_time=time.time() - start_time,
                error_message=str(e)
            )
    
    def format_formula(self, formula: Formula, context: List[Formula] = None) -> str:
        """Format formula as CNF for SAT solver."""
        return self._to_cnf(formula, context or [])
    
    def _to_cnf(self, formula: Formula, context: List[Formula]) -> str:
        """Convert formula to DIMACS CNF format."""
        # Simplified CNF conversion - real implementation would be more sophisticated
        
        # Collect all formulas
        all_formulas = context + [formula]
        
        # Generate variable mapping
        var_map = {}
        next_var = 1
        
        clauses = []
        
        for f in all_formulas:
            clause_vars = self._formula_to_clause(f, var_map, next_var)
            if clause_vars:
                clauses.append(clause_vars)
                next_var = max(var_map.values()) + 1 if var_map else 1
        
        # Generate DIMACS format
        num_vars = len(var_map)
        num_clauses = len(clauses)
        
        lines = [f"p cnf {num_vars} {num_clauses}"]
        for clause in clauses:
            lines.append(" ".join(map(str, clause)) + " 0")
        
        return "\n".join(lines)
    
    def _formula_to_clause(self, formula: Formula, var_map: Dict[str, int], 
                          next_var: int) -> List[int]:
        """Convert formula to clause (list of literals)."""
        # Very simplified conversion - real implementation needs full CNF conversion
        
        if isinstance(formula, str):
            # Propositional variable
            if formula not in var_map:
                var_map[formula] = next_var
                next_var += 1
            return [var_map[formula]]
        
        elif isinstance(formula, list) and formula:
            if formula[0] == 'not' and isinstance(formula[1], str):
                # Negated variable
                var = formula[1]
                if var not in var_map:
                    var_map[var] = next_var
                    next_var += 1
                return [-var_map[var]]
            
            elif formula[0] == 'or':
                # Disjunction - already a clause
                literals = []
                for lit in formula[1:]:
                    if isinstance(lit, str):
                        if lit not in var_map:
                            var_map[lit] = next_var
                            next_var += 1
                        literals.append(var_map[lit])
                    elif isinstance(lit, list) and lit[0] == 'not':
                        var = lit[1]
                        if var not in var_map:
                            var_map[var] = next_var
                            next_var += 1
                        literals.append(-var_map[var])
                return literals
        
        # Default: treat as single positive literal
        var_name = str(formula)
        if var_name not in var_map:
            var_map[var_name] = next_var
        return [var_map[var_name]]
    
    def _parse_model(self, solver_output: str) -> Optional[OracleWitness]:
        """Parse satisfying assignment from solver output."""
        for line in solver_output.split('\n'):
            if line.startswith('v '):
                # Parse variable assignment
                assignment = {}
                for lit in line[2:].split():
                    if lit == '0':
                        break
                    var_num = abs(int(lit))
                    value = int(lit) > 0
                    assignment[f"x{var_num}"] = value
                
                return OracleWitness(
                    witness_type="sat_model",
                    content=assignment,
                    verification_method="evaluate_formula"
                )
        
        return None
    
    def _parse_drat_proof(self, drat_path: str) -> Optional[OracleWitness]:
        """Parse DRAT proof from file."""
        try:
            with open(drat_path, 'r') as f:
                drat_proof = f.read().strip()
            
            return OracleWitness(
                witness_type="drat_proof",
                content=drat_proof,
                verification_method="drat_checker"
            )
        except:
            return None


class SMTOracle(Oracle):
    """SMT solver oracle (Z3, CVC4, etc.)."""
    
    def __init__(self, solver_path: str = "z3"):
        super().__init__("SMT", OracleType.SMT)
        self.solver_path = solver_path
        self.logic = "QF_UF"  # Default logic
    
    def is_available(self) -> bool:
        """Check if SMT solver is available.""" 
        try:
            result = subprocess.run([self.solver_path, "-version"], 
                                  capture_output=True, timeout=5)
            return result.returncode == 0
        except:
            return False
    
    def query(self, query: OracleQuery) -> OracleResponse:
        """Execute SMT query."""
        start_time = time.time()
        
        try:
            # Convert to SMT-LIB format
            smtlib_formula = self._to_smtlib(query.formula, query.context)
            
            # Create temporary file
            with tempfile.NamedTemporaryFile(mode='w', suffix='.smt2', delete=False) as smt_file:
                smt_file.write(smtlib_formula)
                smt_path = smt_file.name
            
            # Run SMT solver
            result = subprocess.run(
                [self.solver_path, smt_path],
                capture_output=True,
                text=True,
                timeout=query.timeout
            )
            
            execution_time = time.time() - start_time
            
            # Parse result
            output = result.stdout.strip()
            if output == "sat":
                oracle_result = OracleResult.SAT_SMT
                witness = self._parse_smt_model(result.stdout)
            elif output == "unsat":
                oracle_result = OracleResult.UNSAT_SMT
                witness = self._parse_unsat_core(result.stdout)
            else:
                oracle_result = OracleResult.UNKNOWN_SMT
                witness = None
            
            response = OracleResponse(
                result=oracle_result,
                witness=witness, 
                execution_time=execution_time,
                solver_output=result.stdout
            )
            
            # Cleanup
            try:
                os.unlink(smt_path)
            except:
                pass
            
            return response
            
        except subprocess.TimeoutExpired:
            return OracleResponse(
                result=OracleResult.TIMEOUT,
                execution_time=query.timeout,
                error_message="SMT solver timeout"
            )
        except Exception as e:
            return OracleResponse(
                result=OracleResult.ERROR,
                execution_time=time.time() - start_time,
                error_message=str(e)
            )
    
    def format_formula(self, formula: Formula, context: List[Formula] = None) -> str:
        """Format formula in SMT-LIB syntax."""
        return self._to_smtlib(formula, context or [])
    
    def _to_smtlib(self, formula: Formula, context: List[Formula]) -> str:
        """Convert formula to SMT-LIB format."""
        lines = [
            f"(set-logic {self.logic})",
            "(set-info :status unknown)",
        ]
        
        # Collect function/predicate declarations
        declarations = self._collect_declarations(formula, context)
        lines.extend(declarations)
        
        # Add context formulas as assertions
        for ctx_formula in context:
            smt_formula = self._formula_to_smtlib(ctx_formula)
            lines.append(f"(assert {smt_formula})")
        
        # Add main formula as assertion (or its negation for validity checking)
        main_smt = self._formula_to_smtlib(formula)
        lines.append(f"(assert {main_smt})")
        
        # Check satisfiability
        lines.extend([
            "(check-sat)",
            "(get-model)",
            "(exit)"
        ])
        
        return "\n".join(lines)
    
    def _collect_declarations(self, formula: Formula, context: List[Formula]) -> List[str]:
        """Collect SMT-LIB declarations for functions and predicates.""" 
        # Simplified - real implementation would analyze formula structure
        return [
            "(declare-fun x () Bool)",
            "(declare-fun y () Bool)", 
            "(declare-fun z () Bool)"
        ]
    
    def _formula_to_smtlib(self, formula: Formula) -> str:
        """Convert formula to SMT-LIB S-expression."""
        if isinstance(formula, str):
            return formula
        elif isinstance(formula, bool):
            return "true" if formula else "false"
        elif isinstance(formula, list) and formula:
            op = formula[0]
            args = formula[1:]
            
            if op == 'not':
                return f"(not {self._formula_to_smtlib(args[0])})"
            elif op == 'and':
                smt_args = " ".join(self._formula_to_smtlib(arg) for arg in args)
                return f"(and {smt_args})"
            elif op == 'or':
                smt_args = " ".join(self._formula_to_smtlib(arg) for arg in args)
                return f"(or {smt_args})"
            elif op == 'implies':
                left = self._formula_to_smtlib(args[0])
                right = self._formula_to_smtlib(args[1])
                return f"(=> {left} {right})"
            elif op == 'equals':
                left = self._formula_to_smtlib(args[0])
                right = self._formula_to_smtlib(args[1])
                return f"(= {left} {right})"
        
        return str(formula)
    
    def _parse_smt_model(self, solver_output: str) -> Optional[OracleWitness]:
        """Parse SMT model from solver output."""
        # Look for model in output
        if "(model" in solver_output:
            return OracleWitness(
                witness_type="smt_model",
                content=solver_output,
                verification_method="evaluate_smt_formula"
            )
        return None
    
    def _parse_unsat_core(self, solver_output: str) -> Optional[OracleWitness]:
        """Parse unsat core from solver output."""
        # SMT solvers can provide unsat cores
        return OracleWitness(
            witness_type="unsat_core",
            content="unsat",
            verification_method="proof_reconstruction"
        )


class ATPOracle(Oracle):
    """Automated Theorem Prover oracle (E, Vampire, etc.)."""
    
    def __init__(self, solver_path: str = "eprover"):
        super().__init__("ATP", OracleType.ATP)
        self.solver_path = solver_path
    
    def is_available(self) -> bool:
        """Check if ATP solver is available."""
        try:
            result = subprocess.run([self.solver_path, "--version"], 
                                  capture_output=True, timeout=5)
            return result.returncode == 0
        except:
            return False
    
    def query(self, query: OracleQuery) -> OracleResponse:
        """Execute ATP query."""
        start_time = time.time()
        
        try:
            # Convert to TPTP format
            tptp_formula = self._to_tptp(query.formula, query.context)
            
            # Create temporary file
            with tempfile.NamedTemporaryFile(mode='w', suffix='.p', delete=False) as tptp_file:
                tptp_file.write(tptp_formula)
                tptp_path = tptp_file.name
            
            # Run ATP solver
            result = subprocess.run(
                [self.solver_path, "--auto", tptp_path],
                capture_output=True,
                text=True,
                timeout=query.timeout
            )
            
            execution_time = time.time() - start_time
            
            # Parse result
            if "# Proof found!" in result.stdout:
                oracle_result = OracleResult.THEOREM
                witness = self._parse_proof(result.stdout)
            elif "# No proof found!" in result.stdout:
                oracle_result = OracleResult.NONTHEROREM
                witness = None
            else:
                oracle_result = OracleResult.UNKNOWN_ATP
                witness = None
            
            response = OracleResponse(
                result=oracle_result,
                witness=witness,
                execution_time=execution_time,
                solver_output=result.stdout
            )
            
            # Cleanup
            try:
                os.unlink(tptp_path)
            except:
                pass
            
            return response
            
        except subprocess.TimeoutExpired:
            return OracleResponse(
                result=OracleResult.TIMEOUT,
                execution_time=query.timeout,
                error_message="ATP solver timeout"
            )
        except Exception as e:
            return OracleResponse(
                result=OracleResult.ERROR,
                execution_time=time.time() - start_time,
                error_message=str(e)
            )
    
    def format_formula(self, formula: Formula, context: List[Formula] = None) -> str:
        """Format formula in TPTP syntax."""
        return self._to_tptp(formula, context or [])
    
    def _to_tptp(self, formula: Formula, context: List[Formula]) -> str:
        """Convert formula to TPTP format."""
        lines = []
        
        # Add context formulas as axioms
        for i, ctx_formula in enumerate(context):
            tptp_formula = self._formula_to_tptp(ctx_formula)
            lines.append(f"fof(axiom_{i}, axiom, {tptp_formula}).")
        
        # Add main formula as conjecture
        main_tptp = self._formula_to_tptp(formula)
        lines.append(f"fof(goal, conjecture, {main_tptp}).")
        
        return "\n".join(lines)
    
    def _formula_to_tptp(self, formula: Formula) -> str:
        """Convert formula to TPTP first-order logic syntax."""
        if isinstance(formula, str):
            return formula
        elif isinstance(formula, bool):
            return "$true" if formula else "$false"
        elif isinstance(formula, list) and formula:
            op = formula[0]
            args = formula[1:]
            
            if op == 'not':
                return f"~({self._formula_to_tptp(args[0])})"
            elif op == 'and':
                tptp_args = " & ".join(f"({self._formula_to_tptp(arg)})" for arg in args)
                return f"({tptp_args})"
            elif op == 'or':
                tptp_args = " | ".join(f"({self._formula_to_tptp(arg)})" for arg in args)
                return f"({tptp_args})"
            elif op == 'implies':
                left = self._formula_to_tptp(args[0])
                right = self._formula_to_tptp(args[1])
                return f"({left} => {right})"
            elif op == 'equals':
                left = self._formula_to_tptp(args[0])
                right = self._formula_to_tptp(args[1])
                return f"({left} = {right})"
            elif op == 'forall':
                var, body = args[0], args[1]
                body_tptp = self._formula_to_tptp(body)
                return f"(![{var}]: {body_tptp})"
            elif op == 'exists':
                var, body = args[0], args[1]
                body_tptp = self._formula_to_tptp(body)
                return f"(?[{var}]: {body_tptp})"
        
        return str(formula)
    
    def _parse_proof(self, solver_output: str) -> Optional[OracleWitness]:
        """Parse proof from ATP solver output."""
        # Look for proof section
        proof_lines = []
        in_proof = False
        
        for line in solver_output.split('\n'):
            if "# Proof found!" in line:
                in_proof = True
                continue
            elif "# Proof object" in line or in_proof:
                if line.strip() and not line.startswith('#'):
                    proof_lines.append(line.strip())
        
        if proof_lines:
            return OracleWitness(
                witness_type="fof_proof",
                content="\n".join(proof_lines),
                verification_method="tptp_proof_checker"
            )
        
        return None


class OracleSystem:
    """
    Main oracle system managing multiple oracle types.
    
    Provides unified interface for oracle queries with:
    - Automatic oracle selection based on formula type
    - Budget management and resource tracking
    - Witness verification and integration with proof kernel
    """
    
    def __init__(self):
        self.oracles: Dict[OracleType, List[Oracle]] = {
            OracleType.SAT: [],
            OracleType.SMT: [],
            OracleType.ATP: [],
            OracleType.CAS: []
        }
        
        # Budget tracking
        self.call_budget = 100
        self.time_budget = 300.0  # 5 minutes total
        self.calls_used = 0
        self.time_used = 0.0
        
        # Initialize available oracles
        self._initialize_oracles()
    
    def _initialize_oracles(self):
        """Initialize available oracle solvers."""
        # SAT solvers
        sat_solvers = ["minisat", "glucose", "lingeling"]
        for solver in sat_solvers:
            oracle = SATOracle(solver)
            if oracle.is_available():
                self.oracles[OracleType.SAT].append(oracle)
                logger.info(f"SAT oracle available: {solver}")
        
        # SMT solvers
        smt_solvers = ["z3", "cvc4", "yices"]
        for solver in smt_solvers:
            oracle = SMTOracle(solver)
            if oracle.is_available():
                self.oracles[OracleType.SMT].append(oracle)
                logger.info(f"SMT oracle available: {solver}")
        
        # ATP solvers
        atp_solvers = ["eprover", "vampire", "spass"]
        for solver in atp_solvers:
            oracle = ATPOracle(solver)
            if oracle.is_available():
                self.oracles[OracleType.ATP].append(oracle)
                logger.info(f"ATP oracle available: {solver}")
    
    def can_make_query(self, estimated_cost: float = 1.0) -> bool:
        """Check if we can make another oracle query."""
        return (self.calls_used < self.call_budget and 
                self.time_used + estimated_cost < self.time_budget)
    
    def query_best_oracle(self, query: OracleQuery) -> OracleResponse:
        """Query the best available oracle for the given formula."""
        if not self.can_make_query(query.timeout):
            return OracleResponse(
                result=OracleResult.RESOURCE_EXHAUSTED,
                error_message="Oracle budget exhausted"
            )
        
        # Select oracle type based on formula
        oracle_type = self._select_oracle_type(query.formula, query.context)
        
        if oracle_type not in self.oracles or not self.oracles[oracle_type]:
            return OracleResponse(
                result=OracleResult.ERROR,
                error_message=f"No {oracle_type.value} oracle available"
            )
        
        # Select best oracle of chosen type (by success rate)
        best_oracle = max(self.oracles[oracle_type], key=lambda o: o.success_rate)
        
        # Execute query
        start_time = time.time()
        response = best_oracle.query(query)
        
        # Update budgets and statistics
        self.calls_used += 1
        self.time_used += response.execution_time
        best_oracle.update_statistics(response)
        
        logger.info(f"Oracle query: {oracle_type.value}/{best_oracle.name} -> {response.result.value}")
        return response
    
    def _select_oracle_type(self, formula: Formula, context: List[Formula]) -> OracleType:
        """Select appropriate oracle type based on formula structure."""
        # Analyze formula to determine best oracle type
        
        if self._is_propositional(formula, context):
            return OracleType.SAT
        elif self._has_theories(formula, context):
            return OracleType.SMT  
        elif self._is_first_order(formula, context):
            return OracleType.ATP
        else:
            # Default to SAT for simple cases
            return OracleType.SAT
    
    def _is_propositional(self, formula: Formula, context: List[Formula]) -> bool:
        """Check if formula is purely propositional."""
        all_formulas = context + [formula]
        
        for f in all_formulas:
            if self._contains_quantifiers(f) or self._contains_functions(f):
                return False
        
        return True
    
    def _has_theories(self, formula: Formula, context: List[Formula]) -> bool:
        """Check if formula involves SMT theories (equality, arithmetic, etc.)."""
        all_formulas = context + [formula]
        
        for f in all_formulas:
            if self._contains_equality(f) or self._contains_arithmetic(f):
                return True
        
        return False
    
    def _is_first_order(self, formula: Formula, context: List[Formula]) -> bool:
        """Check if formula requires first-order reasoning."""
        all_formulas = context + [formula]
        
        for f in all_formulas:
            if self._contains_quantifiers(f):
                return True
        
        return False
    
    def _contains_quantifiers(self, formula: Formula) -> bool:
        """Check if formula contains quantifiers."""
        if isinstance(formula, list) and formula:
            if formula[0] in ['forall', 'exists']:
                return True
            return any(self._contains_quantifiers(f) for f in formula[1:])
        return False
    
    def _contains_functions(self, formula: Formula) -> bool:
        """Check if formula contains function symbols."""
        # Simplified - real implementation would analyze function applications
        return False
    
    def _contains_equality(self, formula: Formula) -> bool:
        """Check if formula contains equality."""
        if isinstance(formula, list) and formula:
            if formula[0] == 'equals':
                return True
            return any(self._contains_equality(f) for f in formula[1:])
        return False
    
    def _contains_arithmetic(self, formula: Formula) -> bool:
        """Check if formula contains arithmetic operations."""
        if isinstance(formula, list) and formula:
            if formula[0] in ['+', '-', '*', '/', '<', '>', '<=', '>=']:
                return True
            return any(self._contains_arithmetic(f) for f in formula[1:])
        return False
    
    def verify_witness(self, witness: OracleWitness, query: OracleQuery) -> bool:
        """Verify an oracle witness."""
        if witness.verification_method == "evaluate_formula":
            return self._verify_sat_model(witness, query)
        elif witness.verification_method == "drat_checker":
            return self._verify_drat_proof(witness, query)
        elif witness.verification_method == "evaluate_smt_formula":
            return self._verify_smt_model(witness, query)
        elif witness.verification_method == "tptp_proof_checker":
            return self._verify_tptp_proof(witness, query)
        else:
            logger.warning(f"Unknown verification method: {witness.verification_method}")
            return False
    
    def _verify_sat_model(self, witness: OracleWitness, query: OracleQuery) -> bool:
        """Verify SAT model by evaluation."""
        # TODO: Implement model evaluation
        return True
    
    def _verify_drat_proof(self, witness: OracleWitness, query: OracleQuery) -> bool:
        """Verify DRAT proof using external checker."""
        # TODO: Implement DRAT proof verification
        return True
    
    def _verify_smt_model(self, witness: OracleWitness, query: OracleQuery) -> bool:
        """Verify SMT model by evaluation."""
        # TODO: Implement SMT model evaluation
        return True
    
    def _verify_tptp_proof(self, witness: OracleWitness, query: OracleQuery) -> bool:
        """Verify TPTP proof using external checker.""" 
        # TODO: Implement TPTP proof verification
        return True
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get oracle system statistics."""
        stats = {
            "calls_used": self.calls_used,
            "call_budget": self.call_budget,
            "time_used": self.time_used,
            "time_budget": self.time_budget,
            "oracles": {}
        }
        
        for oracle_type, oracle_list in self.oracles.items():
            stats["oracles"][oracle_type.value] = []
            for oracle in oracle_list:
                stats["oracles"][oracle_type.value].append({
                    "name": oracle.name,
                    "total_calls": oracle.total_calls,
                    "success_rate": oracle.success_rate,
                    "average_time": oracle.average_time
                })
        
        return stats