#!/usr/bin/env python3
"""
Floor Validation Script for LRM V5 - Quality Gates
Validates generated floor datasets against V5 requirements.
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, Any, List, Tuple

logger = logging.getLogger(__name__)


class FloorValidator:
    """Validates floor datasets against V5 quality requirements."""

    def __init__(self):
        self.validation_errors = []
        self.validation_warnings = []

    def validate_floors(self, input_files: List[str]) -> Tuple[bool, Dict[str, Any]]:
        """Validate all floor files and return results."""
        logger.info(f"Validating {len(input_files)} floor files")

        all_floors = []
        file_stats = {}

        # Load and validate each file
        for input_file in input_files:
            file_path = Path(input_file)
            if not file_path.exists():
                self.validation_errors.append(f"File not found: {input_file}")
                continue

            logger.info(f"Validating {input_file}")
            floors, stats = self._validate_file(file_path)
            all_floors.extend(floors)
            file_stats[input_file] = stats

        # Validate overall requirements
        overall_stats = self._validate_overall_requirements(all_floors)

        # Compile results
        results = {
            "files_processed": len(input_files),
            "total_floors": len(all_floors),
            "file_stats": file_stats,
            "overall_stats": overall_stats,
            "validation_errors": self.validation_errors,
            "validation_warnings": self.validation_warnings,
            "valid": len(self.validation_errors) == 0,
        }

        return results["valid"], results

    def _validate_file(self, file_path: Path) -> Tuple[List[Dict], Dict[str, Any]]:
        """Validate a single floor file."""
        floors = []
        parse_errors = 0

        try:
            with open(file_path, "r") as f:
                for line_num, line in enumerate(f, 1):
                    if not line.strip():
                        continue

                    try:
                        floor = json.loads(line)
                        # Validate floor schema
                        if self._validate_floor_record(floor, file_path.name, line_num):
                            floors.append(floor)
                    except json.JSONDecodeError as e:
                        parse_errors += 1
                        self.validation_errors.append(
                            f"{file_path.name}:{line_num} - JSON parse error: {e}"
                        )
        except Exception as e:
            self.validation_errors.append(f"Failed to read {file_path}: {e}")
            return [], {}

        # Validate template consistency
        template_name = self._extract_template_from_filename(file_path.name)
        template_consistency = self._validate_template_consistency(
            floors, template_name
        )

        stats = {
            "floors_count": len(floors),
            "parse_errors": parse_errors,
            "template_name": template_name,
            "template_consistent": template_consistency,
            "avg_puzzles_per_floor": sum(len(f["puzzles"]) for f in floors)
            / max(len(floors), 1),
        }

        logger.info(
            f"{file_path.name} - {len(floors)} floors, {parse_errors} parse errors"
        )
        return floors, stats

    def _validate_floor_record(
        self, floor: Dict[str, Any], filename: str, line_num: int
    ) -> bool:
        """Validate a single floor record against schema."""
        required_fields = [
            "floor_id",
            "template",
            "seed",
            "complexity",
            "latent",
            "budget",
            "puzzles",
            "teacher_probe_plan",
            "noise_regime",
            "metadata",
        ]

        # Check required fields
        for field in required_fields:
            if field not in floor:
                self.validation_errors.append(
                    f"{filename}:{line_num} - Missing field: {field}"
                )
                return False

        # Validate puzzles count (K ∈ [5,10])
        puzzles = floor.get("puzzles", [])
        if not (5 <= len(puzzles) <= 10):
            self.validation_errors.append(
                f"{filename}:{line_num} - Invalid puzzles count: {len(puzzles)} (must be 5-10)"
            )
            return False

        # Validate each puzzle
        for i, puzzle in enumerate(puzzles):
            if not self._validate_puzzle(puzzle, filename, line_num, i):
                return False

        # Validate latent structure
        if not self._validate_latent(floor["latent"], filename, line_num):
            return False

        # Validate teacher probe plan
        if not self._validate_probe_plan(
            floor["teacher_probe_plan"], filename, line_num
        ):
            return False

        # Validate budget
        budget = floor.get("budget", {})
        if not isinstance(budget.get("dt_ms"), (int, float)) or budget["dt_ms"] <= 0:
            self.validation_errors.append(
                f"{filename}:{line_num} - Invalid budget dt_ms"
            )
            return False

        if (
            not isinstance(budget.get("dollars"), (int, float))
            or budget["dollars"] <= 0
        ):
            self.validation_errors.append(
                f"{filename}:{line_num} - Invalid budget dollars"
            )
            return False

        return True

    def _validate_puzzle(
        self, puzzle: Dict[str, Any], filename: str, line_num: int, puzzle_idx: int
    ) -> bool:
        """Validate a single puzzle within a floor."""
        required_fields = [
            "puzzle_id",
            "domain",
            "state_ir",
            "goal_ir",
            "teacher_actions",
            "teacher_risk",
        ]

        for field in required_fields:
            if field not in puzzle:
                self.validation_errors.append(
                    f"{filename}:{line_num} - Puzzle {puzzle_idx} missing field: {field}"
                )
                return False

        # Validate domain
        valid_domains = ["arith", "hanoi", "blocks"]
        if puzzle.get("domain") not in valid_domains:
            self.validation_errors.append(
                f"{filename}:{line_num} - Puzzle {puzzle_idx} invalid domain: {puzzle.get('domain')}"
            )
            return False

        # Validate teacher_risk is decreasing
        teacher_risk = puzzle.get("teacher_risk", [])
        if not isinstance(teacher_risk, list) or len(teacher_risk) < 2:
            self.validation_errors.append(
                f"{filename}:{line_num} - Puzzle {puzzle_idx} invalid teacher_risk"
            )
            return False

        for i in range(1, len(teacher_risk)):
            if teacher_risk[i] > teacher_risk[i - 1]:
                self.validation_warnings.append(
                    f"{filename}:{line_num} - Puzzle {puzzle_idx} teacher_risk not decreasing at step {i}"
                )

        return True

    def _validate_latent(
        self, latent: Dict[str, Any], filename: str, line_num: int
    ) -> bool:
        """Validate latent variable structure."""
        required_fields = ["type", "name", "support", "true_value", "prior"]

        for field in required_fields:
            if field not in latent:
                self.validation_errors.append(
                    f"{filename}:{line_num} - Latent missing field: {field}"
                )
                return False

        # Validate type
        valid_types = ["real", "categorical", "iso", "combo"]
        if latent.get("type") not in valid_types:
            self.validation_errors.append(
                f"{filename}:{line_num} - Invalid latent type: {latent.get('type')}"
            )
            return False

        return True

    def _validate_probe_plan(
        self, probe_plan: Dict[str, Any], filename: str, line_num: int
    ) -> bool:
        """Validate teacher probe plan structure."""
        required_fields = [
            "probes",
            "probe_cost_ms",
            "posterior_after_probes",
            "counterfactual",
        ]

        for field in required_fields:
            if field not in probe_plan:
                self.validation_errors.append(
                    f"{filename}:{line_num} - Probe plan missing field: {field}"
                )
                return False

        # Validate probe cost limit (≤ 10ms)
        probe_cost = probe_plan.get("probe_cost_ms", 0)
        if not isinstance(probe_cost, (int, float)) or probe_cost > 10:
            self.validation_errors.append(
                f"{filename}:{line_num} - Probe cost {probe_cost} exceeds 10ms limit"
            )
            return False

        # Validate counterfactual advantage (≥ 0.05)
        counterfactual = probe_plan.get("counterfactual", {})
        risk_without = counterfactual.get("risk_without_probe", 0)
        risk_with = counterfactual.get("risk_with_probe", 0)

        if (risk_without - risk_with) < 0.05:
            self.validation_errors.append(
                f"{filename}:{line_num} - Insufficient probe advantage: {risk_without - risk_with:.3f} < 0.05"
            )
            return False

        return True

    def _validate_template_consistency(
        self, floors: List[Dict], expected_template: str
    ) -> bool:
        """Validate that all floors match expected template."""
        for floor in floors:
            if floor.get("template") != expected_template:
                self.validation_errors.append(
                    f"Template mismatch: expected {expected_template}, got {floor.get('template')}"
                )
                return False
        return True

    def _validate_overall_requirements(self, all_floors: List[Dict]) -> Dict[str, Any]:
        """Validate overall dataset requirements."""
        stats = {
            "total_floors": len(all_floors),
            "templates": {},
            "meets_minimum_requirements": False,
        }

        # Count floors by template
        template_counts = {}
        for floor in all_floors:
            template = floor.get("template", "unknown")
            template_counts[template] = template_counts.get(template, 0) + 1

        stats["templates"] = template_counts

        # Validate minimum requirements
        total_requirement_met = len(all_floors) >= 600
        template_requirements_met = all(
            count >= 120 for count in template_counts.values()
        )

        if not total_requirement_met:
            self.validation_errors.append(
                f"Total floors {len(all_floors)} < 600 minimum"
            )

        for template, count in template_counts.items():
            if count < 120:
                self.validation_errors.append(
                    f"Template {template} has {count} floors < 120 minimum"
                )

        stats["meets_minimum_requirements"] = (
            total_requirement_met and template_requirements_met
        )

        return stats

    def _extract_template_from_filename(self, filename: str) -> str:
        """Extract template name from filename."""
        if "numeric" in filename:
            return "numeric"
        elif "symbolic" in filename:
            return "symbolic"
        elif "blocks" in filename:
            return "blocks"
        elif "combo" in filename:
            return "combo"
        else:
            return "unknown"


def main():
    """Main entry point for floor validation."""
    parser = argparse.ArgumentParser(description="Validate LRM V5 floor datasets")
    parser.add_argument(
        "--inputs", nargs="+", required=True, help="Input floor JSONL files"
    )
    parser.add_argument("--out", required=True, help="Output log file")
    parser.add_argument(
        "--fail_on_error",
        action="store_true",
        help="Exit with error code if validation fails",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")

    args = parser.parse_args()

    # Setup logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[logging.FileHandler(args.out), logging.StreamHandler()],
    )

    logger.info("🔍 Starting V5 floor validation")
    logger.info(f"Input files: {args.inputs}")
    logger.info(f"Output log: {args.out}")

    try:
        validator = FloorValidator()
        valid, results = validator.validate_floors(args.inputs)

        # Log results
        logger.info(f"Validation complete: {'PASSED' if valid else 'FAILED'}")
        logger.info(f"Total floors: {results['total_floors']}")

        for filename, stats in results["file_stats"].items():
            logger.info(
                f"{filename}: {stats['floors_count']} floors, {stats['parse_errors']} errors"
            )

        if results["validation_errors"]:
            logger.error("Validation errors:")
            for error in results["validation_errors"]:
                logger.error(f"  {error}")

        if results["validation_warnings"]:
            logger.warning("Validation warnings:")
            for warning in results["validation_warnings"]:
                logger.warning(f"  {warning}")

        # Overall summary
        overall_stats = results["overall_stats"]
        logger.info("Template distribution:")
        for template, count in overall_stats["templates"].items():
            logger.info(f"  {template}: {count} floors")

        if valid:
            print("✅ All floor validation gates PASSED")
        else:
            print("❌ Floor validation FAILED")
            if args.fail_on_error:
                return 1

    except Exception as e:
        logger.error(f"Floor validation failed: {e}")
        print(f"💥 Floor validation error: {e}")
        return 1

    return 0


if __name__ == "__main__":
    exit(main())
