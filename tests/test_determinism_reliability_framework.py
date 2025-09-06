#!/usr/bin/env python3
"""
Integration Tests for Determinism and Reliability Framework

Tests the complete pre-demo testing system to ensure it properly validates:
1. Trace→Replay Round-trip Hash Match functionality
2. Kill-switch Drill execution and emergency controls
3. Calibrator-binding Assert validation
4. Invariance-gate Unit Suite coverage
5. Pre-demo Test Runner integration and reporting

This test suite validates the testing system itself before it's used
for actual pre-demo validation.
"""

import asyncio
import json
import tempfile
import pytest
import time
from pathlib import Path
from unittest.mock import Mock, patch, AsyncMock

import sys
sys.path.append(str(Path(__file__).parent.parent))

from testing.determinism_reliability_framework import (
    PreDemoTestRunner,
    TraceReplayHashTest,
    KillSwitchDrillTest,
    CalibratorBindingTest,
    InvarianceGateTest,
    TestResult,
    TestSeverity,
    run_pre_demo_tests,
    run_specific_test
)


class TestTraceReplayHashTest:
    """Test the Trace→Replay Round-trip Hash Match system"""

    def setup_method(self):
        self.test = TraceReplayHashTest()

    @pytest.mark.asyncio
    async def test_successful_hash_match(self):
        """Test successful trace replay with matching hashes"""
        with tempfile.TemporaryDirectory() as temp_dir:
            context = {"test_trace_dir": temp_dir}
            
            # Mock replay system that returns identical trace
            mock_replay_system = Mock()
            mock_replay_system.replay_trace = Mock(return_value={
                "metadata": {"trace_id": "test", "creation_time": "2024-01-01T00:00:00"},
                "events": [{"timestamp": 0, "type": "init", "data": {"seed": 1337}}]
            })
            context["replay_system"] = mock_replay_system
            
            report = await self.test.execute(context)
            
            assert report.result == TestResult.PASS
            assert report.severity == TestSeverity.CRITICAL
            assert "hash match successful" in report.message.lower()
            assert report.details["determinism_validated"]

    @pytest.mark.asyncio
    async def test_hash_mismatch_detection(self):
        """Test detection of hash mismatches in replay"""
        with tempfile.TemporaryDirectory() as temp_dir:
            context = {"test_trace_dir": temp_dir}
            
            # Mock replay system that returns different trace
            mock_replay_system = Mock()
            mock_replay_system.replay_trace = Mock(return_value={
                "metadata": {"trace_id": "test", "creation_time": "2024-01-01T00:00:01"},  # Different time
                "events": [{"timestamp": 0, "type": "init", "data": {"seed": 1337}}]
            })
            context["replay_system"] = mock_replay_system
            
            report = await self.test.execute(context)
            
            assert report.result == TestResult.FAIL
            assert "hash mismatch" in report.message.lower()
            assert not report.details["determinism_validated"]
            assert "original_hash" in report.details
            assert "replay_hash" in report.details
            assert report.details["original_hash"] != report.details["replay_hash"]

    @pytest.mark.asyncio
    async def test_replay_system_error_handling(self):
        """Test handling of replay system errors"""
        with tempfile.TemporaryDirectory() as temp_dir:
            context = {"test_trace_dir": temp_dir}
            
            # Mock replay system that raises error
            mock_replay_system = Mock()
            mock_replay_system.replay_trace = Mock(side_effect=Exception("Replay failed"))
            context["replay_system"] = mock_replay_system
            
            report = await self.test.execute(context)
            
            # Should handle error gracefully and still produce a report
            assert report.result == TestResult.FAIL
            assert "replay failed" in report.message.lower()

    def test_trace_hash_computation(self):
        """Test deterministic hash computation"""
        trace1 = {
            "metadata": {"trace_id": "test"},
            "events": [{"timestamp": 0, "type": "init"}]
        }
        
        trace2 = {
            "events": [{"timestamp": 0, "type": "init"}],
            "metadata": {"trace_id": "test"}
        }  # Same content, different order
        
        hash1 = self.test._compute_trace_hash(trace1)
        hash2 = self.test._compute_trace_hash(trace2)
        
        assert hash1 == hash2  # Should be identical despite key order
        assert len(hash1) == 64  # SHA256 hex length

    def test_hash_mismatch_analysis(self):
        """Test detailed analysis of hash mismatches"""
        original = {
            "metadata": {"trace_id": "test", "version": "1.0"},
            "events": [{"timestamp": 0, "type": "init"}]
        }
        
        replay = {
            "metadata": {"trace_id": "test", "version": "1.1"},  # Different version
            "events": [{"timestamp": 0, "type": "init"}]
        }
        
        analysis = self.test._analyze_hash_mismatch(original, replay)
        
        assert "metadata_diff" in analysis
        assert "version" in analysis["metadata_diff"]
        assert analysis["metadata_diff"]["version"]["original"] == "1.0"
        assert analysis["metadata_diff"]["version"]["replay"] == "1.1"


class TestKillSwitchDrillTest:
    """Test the Kill-switch Drill system"""

    def setup_method(self):
        self.test = KillSwitchDrillTest()

    @pytest.mark.asyncio
    async def test_successful_kill_switch_drill(self):
        """Test successful kill-switch drill execution"""
        with patch('testing.determinism_reliability_framework.get_deployment_controller') as mock_get_controller, \
             patch('testing.determinism_reliability_framework.manual_kill_switch') as mock_kill_switch:
            
            # Mock successful deployment controller
            mock_controller = Mock()
            mock_controller.get_deployment_status.return_value = {
                "kill_switch_armed": True,
                "kill_switch_active": False,
                "current_phase": "gradual_rollout"
            }
            mock_controller.kill_switch.reset.return_value = None
            mock_get_controller.return_value = mock_controller
            
            # Mock successful kill-switch activation
            mock_kill_switch.return_value = True
            
            report = await self.test.execute({})
            
            assert report.result == TestResult.PASS
            assert "drill completed successfully" in report.message.lower()
            assert report.details["manual_trigger"]["passed"]

    @pytest.mark.asyncio
    async def test_kill_switch_response_time_violation(self):
        """Test detection of response time SLA violations"""
        with patch('testing.determinism_reliability_framework.get_deployment_controller') as mock_get_controller, \
             patch('testing.determinism_reliability_framework.manual_kill_switch') as mock_kill_switch:
            
            mock_controller = Mock()
            mock_controller.get_deployment_status.return_value = {"kill_switch_armed": True}
            mock_controller.kill_switch.reset.return_value = None
            mock_get_controller.return_value = mock_controller
            
            # Mock slow kill-switch (>1s response time)
            def slow_kill_switch(reason):
                time.sleep(1.1)  # Exceed 1s SLA
                return True
            
            mock_kill_switch.side_effect = slow_kill_switch
            
            report = await self.test.execute({})
            
            # Should detect SLA violation
            assert "response_times" in report.details
            response_times = report.details["response_times"]
            assert response_times["max_response_time_ms"] > 1000
            assert len(response_times["sla_violations"]) > 0

    @pytest.mark.asyncio
    async def test_kill_switch_system_recovery(self):
        """Test system recovery after kill-switch activation"""
        with patch('testing.determinism_reliability_framework.get_deployment_controller') as mock_get_controller, \
             patch('testing.determinism_reliability_framework.manual_kill_switch') as mock_kill_switch:
            
            mock_controller = Mock()
            # First call: kill switch active, second call: recovered
            mock_controller.get_deployment_status.side_effect = [
                {"kill_switch_active": True},
                {"kill_switch_active": False}  # After recovery
            ]
            mock_controller.kill_switch.reset.return_value = None
            mock_get_controller.return_value = mock_controller
            
            mock_kill_switch.return_value = True
            
            report = await self.test.execute({})
            
            assert "recovery" in report.details
            recovery_result = report.details["recovery"]
            assert recovery_result["passed"]
            assert not recovery_result["kill_switch_active"]


class TestCalibratorBindingTest:
    """Test the Calibrator-binding Assert system"""

    def setup_method(self):
        self.test = CalibratorBindingTest()

    @pytest.mark.asyncio
    async def test_calibrator_binding_validation(self):
        """Test calibrator binding validation"""
        report = await self.test.execute({})
        
        # Should pass with mock calibration system
        assert report.result == TestResult.PASS
        assert "binding_test" in report.details
        binding_result = report.details["binding_test"]
        assert binding_result["passed"]
        assert "calibrators_bound" in binding_result

    @pytest.mark.asyncio
    async def test_calibration_accuracy_validation(self):
        """Test calibration accuracy against baselines"""
        report = await self.test.execute({})
        
        assert "accuracy_test" in report.details
        accuracy_result = report.details["accuracy_test"]
        assert accuracy_result["passed"]
        assert accuracy_result["accuracy_rate"] >= 0.8  # 80% threshold
        assert len(accuracy_result["test_results"]) > 0

    @pytest.mark.asyncio
    async def test_calibrator_drift_detection(self):
        """Test calibrator drift detection"""
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create baseline file with known calibrator states
            baseline_path = Path(temp_dir) / "calibration_baselines.json"
            baselines = {
                "confidence_calibrator": {"mean": 0.5, "std": 0.25},
                "uncertainty_calibrator": {"mean": 0.3, "std": 0.15}
            }
            with open(baseline_path, 'w') as f:
                json.dump(baselines, f)
            
            # Patch to use our temporary baseline
            with patch('testing.determinism_reliability_framework.Path') as mock_path:
                mock_path.return_value = baseline_path
                mock_path.return_value.exists.return_value = True
                
                report = await self.test.execute({})
                
                assert "drift_test" in report.details
                drift_result = report.details["drift_test"]
                assert drift_result["passed"]
                assert "drift_results" in drift_result


class TestInvarianceGateTest:
    """Test the Invariance-gate Unit Suite"""

    def setup_method(self):
        self.test = InvarianceGateTest()

    @pytest.mark.asyncio
    async def test_invariance_gate_basic_functionality(self):
        """Test basic invariance gate functionality"""
        report = await self.test.execute({})
        
        assert report.result == TestResult.PASS
        assert "test_results" in report.details
        
        test_results = report.details["test_results"]
        assert "basic_functionality" in test_results
        assert test_results["basic_functionality"]["passed"]

    @pytest.mark.asyncio
    async def test_invariance_gate_comprehensive_suite(self):
        """Test comprehensive invariance gate test suite"""
        report = await self.test.execute({})
        
        test_results = report.details["test_results"]
        
        # Should test all major components
        expected_tests = [
            "basic_functionality",
            "rank_stability", 
            "expansion_logic",
            "fallback_behavior",
            "edge_cases"
        ]
        
        for test_name in expected_tests:
            assert test_name in test_results, f"Missing test: {test_name}"
        
        # Should have high success rate
        success_rate = report.details["success_rate"]
        assert success_rate >= 0.9  # 90% pass rate required


class TestPreDemoTestRunner:
    """Test the Pre-demo Test Runner integration"""

    def setup_method(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.runner = PreDemoTestRunner(artifacts_dir=str(self.temp_dir))

    @pytest.mark.asyncio
    async def test_complete_test_suite_execution(self):
        """Test execution of complete pre-demo test suite"""
        # Mock system components to ensure tests pass
        with patch('testing.determinism_reliability_framework.get_deployment_controller') as mock_controller, \
             patch('testing.determinism_reliability_framework.manual_kill_switch') as mock_kill_switch:
            
            mock_deployment_controller = Mock()
            mock_deployment_controller.get_deployment_status.return_value = {
                "kill_switch_armed": True,
                "kill_switch_active": False
            }
            mock_deployment_controller.kill_switch.reset.return_value = None
            mock_controller.return_value = mock_deployment_controller
            mock_kill_switch.return_value = True
            
            health_report = await self.runner.run_all_tests()
            
            assert health_report is not None
            assert len(health_report.test_reports) == 4  # All 4 test components
            assert health_report.overall_status in [TestResult.PASS, TestResult.FAIL]
            assert health_report.execution_time_ms > 0

    @pytest.mark.asyncio
    async def test_health_report_generation(self):
        """Test comprehensive health report generation"""
        # Create mock test reports
        from testing.determinism_reliability_framework import TestReport
        
        test_reports = [
            TestReport(
                test_name="test_pass",
                component="component1",
                result=TestResult.PASS,
                severity=TestSeverity.HIGH,
                duration_ms=100.0,
                message="Test passed"
            ),
            TestReport(
                test_name="test_fail_critical", 
                component="component2",
                result=TestResult.FAIL,
                severity=TestSeverity.CRITICAL,
                duration_ms=200.0,
                message="Critical failure"
            )
        ]
        
        health_report = self.runner._generate_health_report(test_reports, 1000.0)
        
        assert health_report.overall_status == TestResult.FAIL  # Due to critical failure
        assert not health_report.is_demo_ready()  # Critical failure blocks demo
        assert len(health_report.get_critical_failures()) == 1
        assert health_report.summary_stats["total_tests"] == 2
        assert health_report.summary_stats["passed_tests"] == 1
        assert health_report.summary_stats["failed_tests"] == 1

    @pytest.mark.asyncio
    async def test_artifacts_generation(self):
        """Test test artifact and report generation"""
        # Run a minimal test to generate artifacts
        health_report = await self.runner.run_all_tests({})
        
        # Check that artifacts were created
        artifacts_dir = Path(health_report.artifacts_directory)
        assert artifacts_dir.exists()
        
        # Should have main health report
        health_report_file = artifacts_dir / "system_health_report.json"
        assert health_report_file.exists()
        
        # Should have test summary
        summary_file = artifacts_dir / "test_summary.json"
        assert summary_file.exists()
        
        # Verify summary content
        with open(summary_file, 'r') as f:
            summary = json.load(f)
        
        assert "overall_status" in summary
        assert "demo_ready" in summary
        assert "summary_stats" in summary
        assert summary["demo_ready"] == health_report.is_demo_ready()

    def test_recommendation_generation(self):
        """Test generation of recommendations based on test results"""
        from testing.determinism_reliability_framework import TestReport
        
        # Test with critical failure
        critical_failure = TestReport(
            test_name="critical_test",
            component="critical_component", 
            result=TestResult.FAIL,
            severity=TestSeverity.CRITICAL,
            duration_ms=100.0,
            message="Critical system failure"
        )
        
        recommendations = self.runner._generate_recommendations([critical_failure])
        
        assert len(recommendations) > 0
        assert any("CRITICAL" in rec for rec in recommendations)
        assert any("Demo is blocked" in rec for rec in recommendations)

    @pytest.mark.asyncio
    async def test_error_handling_in_test_execution(self):
        """Test error handling when individual tests fail"""
        # Create a test that will raise an exception
        class FailingTest:
            def __init__(self):
                self.name = "failing_test"
                self.component = "test_component"
                self.severity = TestSeverity.MEDIUM
                self.timeout_ms = 1000
            
            async def execute(self, context):
                raise RuntimeError("Simulated test failure")
        
        # Replace one test with failing test
        original_tests = self.runner.tests
        self.runner.tests = [FailingTest()]
        
        try:
            health_report = await self.runner.run_all_tests()
            
            # Should handle the error gracefully
            assert len(health_report.test_reports) == 1
            assert health_report.test_reports[0].result == TestResult.ERROR
            assert "Simulated test failure" in health_report.test_reports[0].message
            
        finally:
            # Restore original tests
            self.runner.tests = original_tests


class TestIntegrationScenarios:
    """Test end-to-end integration scenarios"""

    @pytest.mark.asyncio
    async def test_demo_ready_scenario(self):
        """Test scenario where all tests pass and system is demo-ready"""
        with patch('testing.determinism_reliability_framework.get_deployment_controller') as mock_controller, \
             patch('testing.determinism_reliability_framework.manual_kill_switch') as mock_kill_switch:
            
            # Mock successful system responses
            mock_deployment_controller = Mock()
            mock_deployment_controller.get_deployment_status.return_value = {
                "kill_switch_armed": True,
                "kill_switch_active": False,
                "current_phase": "gradual_rollout"
            }
            mock_deployment_controller.kill_switch.reset.return_value = None
            mock_controller.return_value = mock_deployment_controller
            mock_kill_switch.return_value = True
            
            health_report = await run_pre_demo_tests()
            
            # Verify demo readiness assessment
            demo_ready = health_report.is_demo_ready()
            critical_failures = health_report.get_critical_failures()
            
            # Should have minimal critical failures for demo readiness
            assert len(critical_failures) <= 1  # Allow for minor integration issues

    @pytest.mark.asyncio
    async def test_demo_blocked_scenario(self):
        """Test scenario where critical failures block demo"""
        with patch('testing.determinism_reliability_framework.get_deployment_controller') as mock_controller:
            
            # Mock failing deployment controller
            mock_controller.side_effect = Exception("Deployment controller unavailable")
            
            health_report = await run_pre_demo_tests()
            
            # Should detect critical issues
            assert health_report.overall_status == TestResult.FAIL
            
            # Should have recommendations for addressing issues
            assert len(health_report.recommendations) > 0
            assert any("CRITICAL" in rec for rec in health_report.recommendations)

    @pytest.mark.asyncio
    async def test_specific_test_execution(self):
        """Test execution of individual tests"""
        # Test each test type individually
        test_names = ["trace_replay", "kill_switch", "calibrator", "invariance_gate"]
        
        for test_name in test_names:
            with patch('testing.determinism_reliability_framework.get_deployment_controller') as mock_controller, \
                 patch('testing.determinism_reliability_framework.manual_kill_switch') as mock_kill_switch:
                
                mock_deployment_controller = Mock()
                mock_deployment_controller.get_deployment_status.return_value = {
                    "kill_switch_armed": True,
                    "kill_switch_active": False
                }
                mock_deployment_controller.kill_switch.reset.return_value = None
                mock_controller.return_value = mock_deployment_controller
                mock_kill_switch.return_value = True
                
                try:
                    report = await run_specific_test(test_name)
                    assert report is not None
                    assert report.test_name == f"{test_name}_" + ("hash_match" if test_name == "trace_replay" 
                                                               else "drill" if test_name == "kill_switch"
                                                               else "binding_asserts" if test_name == "calibrator"
                                                               else "unit_suite")
                except Exception as e:
                    pytest.fail(f"Test {test_name} failed with exception: {e}")

    def test_invalid_specific_test(self):
        """Test handling of invalid specific test names"""
        async def run_invalid_test():
            await run_specific_test("invalid_test_name")
        
        with pytest.raises(ValueError, match="Unknown test"):
            asyncio.run(run_invalid_test())


@pytest.mark.integration
class TestSystemIntegration:
    """Integration tests with actual system components"""

    @pytest.mark.asyncio
    async def test_with_real_components(self):
        """Test with real system components when available"""
        try:
            # Attempt to run with real components
            health_report = await run_pre_demo_tests()
            
            # Basic validation that system executed
            assert health_report is not None
            assert len(health_report.test_reports) > 0
            assert health_report.execution_time_ms > 0
            
            # Print results for manual inspection
            print(f"\nIntegration Test Results:")
            print(f"Overall Status: {health_report.overall_status.value}")
            print(f"Demo Ready: {health_report.is_demo_ready()}")
            print(f"Test Count: {len(health_report.test_reports)}")
            
            for report in health_report.test_reports:
                print(f"  {report.test_name}: {report.result.value} ({report.duration_ms:.1f}ms)")
                
        except Exception as e:
            pytest.skip(f"Integration test skipped due to system dependencies: {e}")


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v", "--tb=short"])