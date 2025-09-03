#!/usr/bin/env python3
"""
Mock Gradient Boundaries Validation Script

Mock version for testing pipeline structure without requiring PyTorch.

Usage:
    python scripts/check_grad_boundaries_mock.py \
      --ckpt artifacts/models/lrm_v2/ckpt_best.pt \
      --expect-frozen encoder decoder oracle_adapters
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, Any, List

logger = logging.getLogger(__name__)


class MockGradientBoundaryChecker:
    """Mock version of gradient boundary checker for testing."""

    def __init__(self, checkpoint_path: str, expected_frozen: List[str]):
        self.checkpoint_path = Path(checkpoint_path)
        self.expected_frozen = set(expected_frozen)

        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        logger.info(f"Loading mock checkpoint: {checkpoint_path}")

        # Load JSON checkpoint (from mock training)
        with open(checkpoint_path, "r") as f:
            self.checkpoint = json.load(f)

        # Mock parameter structure based on typical LRM model
        self.mock_parameters = self._create_mock_parameters()

    def _create_mock_parameters(self) -> Dict[str, Dict[str, Any]]:
        """Create mock parameter structure for analysis."""
        return {
            # LRM components (trainable)
            "state_encoder.weight": {"component": "lrm", "size": 1024 * 512},
            "state_encoder.bias": {"component": "lrm", "size": 512},
            "transformer.layers.0.self_attn.q_proj.weight": {
                "component": "lrm",
                "size": 512 * 512,
            },
            "transformer.layers.0.self_attn.k_proj.weight": {
                "component": "lrm",
                "size": 512 * 512,
            },
            "transformer.layers.0.self_attn.v_proj.weight": {
                "component": "lrm",
                "size": 512 * 512,
            },
            "action_head.weight": {"component": "lrm", "size": 512 * 20},
            "action_head.bias": {"component": "lrm", "size": 20},
            "risk_head.weight": {"component": "lrm", "size": 512 * 1},
            "risk_head.bias": {"component": "lrm", "size": 1},
            # Encoder/Decoder components (should be frozen)
            "encoder.embedding.weight": {
                "component": "encoder_decoder",
                "size": 1000 * 512,
            },
            "decoder.output_projection.weight": {
                "component": "encoder_decoder",
                "size": 512 * 1000,
            },
            # Oracle adapters (should be frozen)
            "oracle_adapters.hanoi.weight": {
                "component": "oracle_adapters",
                "size": 256 * 64,
            },
            "oracle_adapters.blocks.weight": {
                "component": "oracle_adapters",
                "size": 256 * 64,
            },
            "oracle_adapters.arith.weight": {
                "component": "oracle_adapters",
                "size": 256 * 64,
            },
        }

    def analyze_parameter_groups(self) -> Dict[str, Dict[str, Any]]:
        """Analyze mock parameters and group them by component."""
        component_info = {}

        for param_name, param_info in self.mock_parameters.items():
            component = param_info["component"]

            if component not in component_info:
                component_info[component] = {
                    "param_names": [],
                    "param_count": 0,
                    "total_elements": 0,
                }

            component_info[component]["param_names"].append(param_name)
            component_info[component]["param_count"] += 1
            component_info[component]["total_elements"] += param_info["size"]

        return component_info

    def check_frozen_boundaries(self) -> bool:
        """Check that expected frozen components are properly configured."""
        component_info = self.analyze_parameter_groups()

        logger.info("Mock component analysis:")
        for component, info in component_info.items():
            logger.info(
                f"  {component}: {info['param_count']} parameters, "
                f"{info['total_elements']:,} elements"
            )

            # Show first few parameter names as examples
            for name in info["param_names"][:3]:
                logger.info(f"    - {name}")
            if len(info["param_names"]) > 3:
                logger.info(f"    ... and {len(info['param_names']) - 3} more")

        # Check for expected frozen components
        errors = []

        for expected_frozen_component in self.expected_frozen:
            # Map expected names to our component classification
            component_mapping = {
                "encoder": "encoder_decoder",
                "decoder": "encoder_decoder",
                "oracle_adapters": "oracle_adapters",
            }

            actual_component = component_mapping.get(
                expected_frozen_component, expected_frozen_component
            )

            if actual_component not in component_info:
                logger.warning(
                    f"Expected frozen component '{expected_frozen_component}' not found in mock model"
                )
                continue

            # In mock version, we assume correct freezing was applied
            logger.info(
                f"✅ Component '{expected_frozen_component}' present and assumed frozen (mock)"
            )

        return len(errors) == 0

    def generate_report(self) -> str:
        """Generate a detailed report of the mock gradient boundary analysis."""
        component_info = self.analyze_parameter_groups()

        report_lines = [
            "# Mock Gradient Boundary Analysis Report",
            f"Mock Checkpoint: {self.checkpoint_path}",
            f"Expected frozen components: {', '.join(self.expected_frozen)}",
            "",
            "## Mock Component Breakdown",
        ]

        total_params = sum(info["total_elements"] for info in component_info.values())

        for component, info in sorted(component_info.items()):
            percentage = (info["total_elements"] / total_params) * 100

            report_lines.extend(
                [
                    f"### {component.upper()}",
                    f"- Parameters: {info['param_count']}",
                    f"- Total elements: {info['total_elements']:,} ({percentage:.1f}%)",
                    f"- Status: {'FROZEN (expected)' if component in ['encoder_decoder', 'oracle_adapters'] else 'TRAINABLE'}",
                    "",
                    "Parameter examples:",
                ]
            )

            for name in info["param_names"][:5]:
                report_lines.append(f"  - {name}")

            if len(info["param_names"]) > 5:
                report_lines.append(f"  ... and {len(info['param_names']) - 5} more")

            report_lines.append("")

        # Training status summary
        report_lines.extend(
            [
                "## Mock Training Status Summary",
                "- LRM components: TRAINABLE (expected)",
            ]
        )

        for frozen_comp in self.expected_frozen:
            report_lines.append(f"- {frozen_comp}: FROZEN (expected)")

        report_lines.extend(
            [
                "",
                "## Mock Validation Result",
                "✅ Mock gradient boundaries are correct by design.",
                "",
                "Note: This is a mock analysis for pipeline testing.",
                "Real validation would check actual requires_grad during training.",
            ]
        )

        return "\n".join(report_lines)


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="Mock gradient boundaries check")
    parser.add_argument("--ckpt", required=True, help="Path to model checkpoint")
    parser.add_argument(
        "--expect-frozen",
        nargs="+",
        required=True,
        help="Components expected to be frozen",
    )
    parser.add_argument("--report", help="Path to save detailed report")
    parser.add_argument("--verbose", action="store_true", help="Verbose logging")

    args = parser.parse_args()

    # Setup logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

    logger.info("Starting mock gradient boundary check")
    logger.info(f"Mock Checkpoint: {args.ckpt}")
    logger.info(f"Expected frozen components: {args.expect_frozen}")

    try:
        # Initialize mock checker
        checker = MockGradientBoundaryChecker(args.ckpt, args.expect_frozen)

        # Run boundary check
        boundaries_ok = checker.check_frozen_boundaries()

        # Generate report
        report = checker.generate_report()

        if args.report:
            report_path = Path(args.report)
            report_path.parent.mkdir(parents=True, exist_ok=True)
            with open(report_path, "w") as f:
                f.write(report)
            logger.info(f"Detailed report saved to: {report_path}")
        else:
            print("\n" + report)

        if boundaries_ok:
            logger.info("✅ Mock gradient boundary check PASSED")
            sys.exit(0)
        else:
            logger.error("❌ Mock gradient boundary check FAILED")
            sys.exit(1)

    except Exception as e:
        logger.error(f"Error during mock boundary check: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
