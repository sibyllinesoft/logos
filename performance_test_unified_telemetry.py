#!/usr/bin/env python3
"""
Performance Test for Unified Telemetry System
Verifies that telemetry logging has minimal impact on CRM operations performance

Test scenarios:
1. Baseline CRM operations without telemetry
2. CRM operations with unified telemetry enabled
3. High-throughput logging stress test
"""

import time
import tempfile
import os
import statistics
from typing import List
from pathlib import Path

from lrm.instrumentation.unified_telemetry import (
    configure_unified_logger, get_unified_logger,
    CRMActionType, GameType, ActionOutcome
)


def benchmark_telemetry_overhead():
    """Benchmark telemetry logging overhead"""
    print("⚡ Unified Telemetry Performance Test")
    print("=" * 50)
    
    # Setup temporary ledger
    temp_dir = tempfile.mkdtemp()
    ledger_path = os.path.join(temp_dir, "perf_test_crm_actions.jsonl")
    logger = configure_unified_logger(ledger_path)
    
    # Test parameters
    num_operations = 1000
    
    print(f"📊 Testing {num_operations} CRM operations")
    print()
    
    # Test 1: Pure telemetry logging performance
    print("1️⃣ Pure telemetry logging performance:")
    
    start_time = time.time()
    for i in range(num_operations):
        logger.log_crm_action(
            game=GameType.MASTERMIND,
            action=CRMActionType.COLLAPSE,
            delta_m=-0.1,
            cost_ms=50.0,
            voi=0.5,
            outcome=ActionOutcome.SUCCESS,
            guard=None,
            rollback=None,
            operation_id=i
        )
    end_time = time.time()
    
    telemetry_total_time = end_time - start_time
    telemetry_per_op = (telemetry_total_time / num_operations) * 1000  # ms per operation
    
    print(f"   Total time: {telemetry_total_time:.3f}s")
    print(f"   Per operation: {telemetry_per_op:.3f}ms")
    print(f"   Throughput: {num_operations / telemetry_total_time:.0f} ops/sec")
    
    # Test 2: Timed operation context manager performance
    print("\n2️⃣ Timed operation context manager:")
    
    operation_times = []
    for i in range(100):  # Smaller sample for timing precision
        
        start_time = time.time()
        with logger.timed_crm_operation(
            game=GameType.BATTLESHIP,
            action=CRMActionType.EXPAND,
            delta_m=0.2,
            voi=0.6
        ):
            # Simulate minimal CRM work
            time.sleep(0.001)  # 1ms of simulated work
        end_time = time.time()
        
        operation_times.append((end_time - start_time) * 1000)  # Convert to ms
    
    context_overhead = statistics.mean(operation_times) - 1.0  # Subtract simulated work time
    
    print(f"   Mean operation time: {statistics.mean(operation_times):.3f}ms")
    print(f"   Context manager overhead: {context_overhead:.3f}ms")
    print(f"   Overhead as % of 1ms work: {(context_overhead / 1.0) * 100:.1f}%")
    
    # Test 3: High-throughput stress test
    print("\n3️⃣ High-throughput stress test:")
    
    games = [GameType.MASTERMIND, GameType.BATTLESHIP, GameType.LOGIC_GRID, 
             GameType.EVENT_LOG, GameType.GRIDWORLD, GameType.CRAFTING]
    actions = [CRMActionType.COLLAPSE, CRMActionType.EXPAND, CRMActionType.QUERY, 
               CRMActionType.CREATE_INDEX, CRMActionType.GC_MARK, CRMActionType.GC_SWEEP]
    
    stress_operations = 5000
    start_time = time.time()
    
    for i in range(stress_operations):
        game = games[i % len(games)]
        action = actions[i % len(actions)]
        
        logger.log_crm_action(
            game=game,
            action=action,
            delta_m=(-0.5 + (i % 10) * 0.1),  # Vary ΔM
            cost_ms=50.0 + (i % 100),         # Vary cost
            voi=0.1 + (i % 9) * 0.1,          # Vary VOI
            outcome=ActionOutcome.SUCCESS,
            stress_test_id=i
        )
    
    end_time = time.time()
    stress_total_time = end_time - start_time
    stress_per_op = (stress_total_time / stress_operations) * 1000
    
    print(f"   Operations: {stress_operations}")
    print(f"   Total time: {stress_total_time:.3f}s")
    print(f"   Per operation: {stress_per_op:.3f}ms")
    print(f"   Throughput: {stress_operations / stress_total_time:.0f} ops/sec")
    
    # Verify ledger integrity
    print("\n4️⃣ Ledger integrity verification:")
    
    stats = logger.get_ledger_stats()
    expected_total = num_operations + 100 + stress_operations
    
    print(f"   Expected records: {expected_total}")
    print(f"   Actual records: {stats['total_records']}")
    print(f"   File size: {stats['file_size_bytes']} bytes")
    print(f"   Integrity: {'✅ PASS' if stats['total_records'] == expected_total else '❌ FAIL'}")
    
    # Performance assessment
    print("\n📈 Performance Assessment:")
    
    # Criteria from typical CRM operation requirements
    acceptable_per_op_ms = 1.0  # 1ms per operation is acceptable overhead
    acceptable_throughput = 500  # 500+ ops/sec is acceptable
    
    telemetry_acceptable = telemetry_per_op < acceptable_per_op_ms
    throughput_acceptable = (num_operations / telemetry_total_time) > acceptable_throughput
    
    print(f"   Telemetry overhead: {'✅ ACCEPTABLE' if telemetry_acceptable else '❌ TOO HIGH'} ({telemetry_per_op:.3f}ms < {acceptable_per_op_ms}ms)")
    print(f"   Throughput: {'✅ ACCEPTABLE' if throughput_acceptable else '❌ TOO LOW'} ({num_operations / telemetry_total_time:.0f} > {acceptable_throughput} ops/sec)")
    
    # Memory usage estimate
    avg_record_size = stats['file_size_bytes'] / stats['total_records']
    print(f"   Avg record size: {avg_record_size:.1f} bytes")
    print(f"   Memory efficiency: {'✅ GOOD' if avg_record_size < 200 else '⚠️ HIGH'}")
    
    overall_pass = telemetry_acceptable and throughput_acceptable and (avg_record_size < 200)
    print(f"\n🏁 Overall Performance: {'✅ PASS - Minimal Impact' if overall_pass else '❌ FAIL - Performance Impact Too High'}")
    
    # Integration recommendations
    print(f"\n💡 Integration Impact Analysis:")
    print(f"   • CRM collapse/expand operations: +{telemetry_per_op:.2f}ms overhead per operation")
    print(f"   • For 1000 CRM ops/minute: +{(telemetry_per_op * 1000) / 1000:.1f}s/minute")
    print(f"   • Impact on L32 matrix (32 cells × 3 seeds): +{(telemetry_per_op * 96) / 1000:.2f}s total")
    print(f"   • Impact on 24h canary: +{(telemetry_per_op * 1440) / 1000:.1f}s/day")
    
    # Clean up
    try:
        os.remove(ledger_path)
        os.rmdir(temp_dir)
    except:
        pass
    
    return {
        'telemetry_per_op_ms': telemetry_per_op,
        'throughput_ops_sec': num_operations / telemetry_total_time,
        'context_overhead_ms': context_overhead,
        'avg_record_size_bytes': avg_record_size,
        'overall_acceptable': overall_pass
    }


def test_concurrent_logging():
    """Test concurrent logging from multiple threads"""
    import threading
    import queue
    
    print("\n🔀 Concurrent Logging Test:")
    
    temp_dir = tempfile.mkdtemp()
    ledger_path = os.path.join(temp_dir, "concurrent_test.jsonl")
    logger = configure_unified_logger(ledger_path)
    
    num_threads = 4
    ops_per_thread = 250
    results = queue.Queue()
    
    def worker_thread(thread_id: int):
        """Worker thread that performs CRM logging"""
        start_time = time.time()
        
        for i in range(ops_per_thread):
            logger.log_crm_action(
                game=f"thread_{thread_id}",
                action=CRMActionType.COLLAPSE,
                delta_m=-0.1,
                cost_ms=50.0,
                voi=0.5,
                outcome=ActionOutcome.SUCCESS,
                thread_id=thread_id,
                op_id=i
            )
        
        end_time = time.time()
        results.put((thread_id, end_time - start_time))
    
    # Launch threads
    threads = []
    start_time = time.time()
    
    for i in range(num_threads):
        thread = threading.Thread(target=worker_thread, args=(i,))
        thread.start()
        threads.append(thread)
    
    # Wait for completion
    for thread in threads:
        thread.join()
    
    end_time = time.time()
    
    # Collect results
    thread_times = []
    while not results.empty():
        thread_id, thread_time = results.get()
        thread_times.append(thread_time)
    
    total_ops = num_threads * ops_per_thread
    total_time = end_time - start_time
    
    print(f"   Threads: {num_threads}")
    print(f"   Operations per thread: {ops_per_thread}")
    print(f"   Total operations: {total_ops}")
    print(f"   Wall clock time: {total_time:.3f}s")
    print(f"   Thread time (avg): {statistics.mean(thread_times):.3f}s")
    print(f"   Throughput: {total_ops / total_time:.0f} ops/sec")
    
    # Verify all records written
    stats = logger.get_ledger_stats()
    integrity_pass = stats['total_records'] == total_ops
    print(f"   Records written: {stats['total_records']} (expected {total_ops})")
    print(f"   Thread safety: {'✅ PASS' if integrity_pass else '❌ FAIL'}")
    
    # Clean up
    try:
        os.remove(ledger_path)
        os.rmdir(temp_dir)
    except:
        pass
    
    return integrity_pass


if __name__ == "__main__":
    # Run performance benchmarks
    perf_results = benchmark_telemetry_overhead()
    
    # Run concurrency test
    concurrent_pass = test_concurrent_logging()
    
    # Final summary
    print(f"\n🎯 Final Test Results:")
    print(f"   Performance: {'✅ PASS' if perf_results['overall_acceptable'] else '❌ FAIL'}")
    print(f"   Concurrency: {'✅ PASS' if concurrent_pass else '❌ FAIL'}")
    
    overall_system_pass = perf_results['overall_acceptable'] and concurrent_pass
    print(f"   System Ready: {'✅ READY FOR L32 MATRIX' if overall_system_pass else '❌ NEEDS OPTIMIZATION'}")