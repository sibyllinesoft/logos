# Project Overview: Constrained S-Expression Agent (Logos)

## Purpose
A Bayesian POMDP system implementing budgeted epistemic reasoning through:
- Typed S-expression intermediate representation (IR)
- Grammar-constrained decoding for Language Reasoning Model (LRM)
- Value of Information (VOI) scheduling with surrogate models
- Multi-dimensional cost tracking and budget enforcement
- Blackwell dominance validation for epistemic actions

## Technical Context
- **Domain**: AI agent reasoning with uncertainty quantification
- **Core Problem**: Balancing exploration/exploitation under resource constraints
- **Key Innovation**: S-expression based reasoning with strict budget enforcement

## System Variants (V1-V7 progression)
- V1: 300M point-estimate baseline (≥75% success)
- V2: +Bayesian cells with uncertainty quantification
- V3: +Myopic VOI with learned surrogate
- V4: +Oracle integration (200ms cap)
- V5: +Unlock curriculum system
- V6: +Cost vectors with learned Lagrangian multipliers
- V7: Scale to 1B + non-myopic research features

## Current Status
Based on file analysis, this appears to be an advanced ML research project with:
- Comprehensive test infrastructure
- Quality gates and CI integration
- Multiple implementation variants
- Focus on reproducibility and validation