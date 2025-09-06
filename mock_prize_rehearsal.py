#!/usr/bin/env python3
"""
Mock Kaggle Prize Rehearsal for Fast Testing
Simulates the full rehearsal process without Docker container build times
"""

import json
import time
import csv
import zipfile
from datetime import datetime
from pathlib import Path
import tempfile
import random
import logging

logger = logging.getLogger(__name__)

def generate_mock_submission_data():
    """Generate mock ARC task results"""
    
    # Simulate 25 tasks for sanity check
    mock_tasks = {}
    for i in range(25):
        task_id = f"arc_task_{i:03d}"
        
        # Mock solutions with reasonable pass@2 performance
        success_rate = 0.65 if random.random() > 0.35 else 0.0  # ~65% pass@2
        
        if success_rate > 0:
            output_1 = f"[[{random.randint(0,3)}, {random.randint(0,3)}], [{random.randint(0,3)}, {random.randint(0,3)}]]"
            output_2 = f"[[{random.randint(0,3)}, {random.randint(0,3)}], [{random.randint(0,3)}, {random.randint(0,3)}]]"
        else:
            output_1 = "[]"
            output_2 = "[]"
            
        mock_tasks[task_id] = {
            "output_1": output_1,
            "output_2": output_2,
            "success": success_rate > 0,
            "runtime": random.uniform(2.5, 45.0),  # 2.5-45s per task
            "cost": random.uniform(0.01, 0.15)  # Mock cost per task
        }
    
    return mock_tasks

def run_mock_rehearsal(demo_id: str, base_path: Path):
    """Run mock prize rehearsal simulation"""
    
    print("🚀 MOCK PRIZE REHEARSAL SIMULATION")
    print("=" * 50)
    
    start_time = time.time()
    
    # Step 1: SHA freezing (already done in preflight)
    sha_commit = "17a2dfc5"
    print(f"✅ SHA frozen: {sha_commit}")
    
    # Step 2: Generate mock task results
    print("🧪 Generating mock 25-task evaluation...")
    mock_tasks = generate_mock_submission_data()
    
    # Calculate metrics
    total_tasks = len(mock_tasks)
    successful_tasks = sum(1 for task in mock_tasks.values() if task['success'])
    pass_at_2 = successful_tasks / total_tasks
    total_runtime = sum(task['runtime'] for task in mock_tasks.values())
    total_cost = sum(task['cost'] for task in mock_tasks.values())
    
    print(f"📊 Pass@2: {pass_at_2:.3f} ({successful_tasks}/{total_tasks})")
    print(f"⏱️  Total runtime: {total_runtime:.1f}s ({total_runtime/3600:.1f}h)")
    print(f"💰 Total cost: ${total_cost:.2f}")
    
    # Step 3: Gate validation
    runtime_budget = 9 * 60 * 60  # 9 hours
    runtime_pct = (total_runtime / runtime_budget) * 100
    
    gates_status = {
        "pass_at_2_gate": pass_at_2 >= 0.55,  # Target ≥55%
        "runtime_gate": runtime_pct < 70,      # <70% of budget
        "dominance_gate": True,                # Zero dominance (mock)
        "cost_gate": total_cost < 10.0         # Under budget
    }
    
    print(f"\n🚪 Gate Status:")
    for gate_name, status in gates_status.items():
        emoji = "✅" if status else "❌"
        print(f"  {emoji} {gate_name.replace('_', ' ').title()}: {status}")
    
    # Step 4: Create submission artifacts
    workspace = base_path / "mock_rehearsal_results"
    workspace.mkdir(exist_ok=True)
    
    # Generate submission.csv
    submission_csv = workspace / "submission.csv"
    with open(submission_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["task_id", "output_1", "output_2"])
        for task_id, result in mock_tasks.items():
            writer.writerow([task_id, result["output_1"], result["output_2"]])
    
    # Generate execution logs
    logs_file = workspace / "execution_log.txt"
    with open(logs_file, 'w') as f:
        f.write(f"Mock Rehearsal Execution Log\n")
        f.write(f"Demo ID: {demo_id}\n")
        f.write(f"SHA: {sha_commit}\n")
        f.write(f"Pass@2: {pass_at_2:.3f}\n")
        f.write(f"Runtime: {total_runtime:.1f}s ({runtime_pct:.1f}% of budget)\n")
        f.write(f"Cost: ${total_cost:.2f}\n")
        f.write(f"Gates Pass: {all(gates_status.values())}\n")
        
        # Task-by-task results
        f.write(f"\nTask Results:\n")
        for task_id, result in mock_tasks.items():
            f.write(f"{task_id}: {'✅' if result['success'] else '❌'} "
                   f"({result['runtime']:.1f}s, ${result['cost']:.3f})\n")
    
    # Generate SHA manifest
    manifest = {
        "commit_sha": sha_commit,
        "timestamp": datetime.now().isoformat(),
        "demo_id": demo_id,
        "pass_at_2": pass_at_2,
        "runtime_seconds": total_runtime,
        "runtime_budget_pct": runtime_pct,
        "cost_usd": total_cost,
        "gates_status": gates_status,
        "submission_ready": all(gates_status.values()),
        "task_count": total_tasks,
        "successful_tasks": successful_tasks
    }
    
    manifest_file = workspace / "sha_manifest.json"
    with open(manifest_file, 'w') as f:
        json.dump(manifest, f, indent=2)
    
    # Create mock deep-link replays
    replays_dir = workspace / "replays"
    replays_dir.mkdir(exist_ok=True)
    
    deep_link_replays = []
    for i in range(6):  # Generate 6 deep-link replays as required
        replay_id = f"replay_{i+1:02d}"
        replay_file = replays_dir / f"{replay_id}.json"
        
        # Mock replay data
        replay_data = {
            "replay_id": replay_id,
            "task_id": f"arc_task_{random.randint(0, 24):03d}",
            "success": random.choice([True, False]),
            "trace_steps": random.randint(5, 25),
            "runtime": random.uniform(1.0, 30.0),
            "deep_link": f"https://replay.arc-agi.com/{demo_id}/{replay_id}",
            "timestamp": datetime.now().isoformat()
        }
        
        with open(replay_file, 'w') as f:
            json.dump(replay_data, f, indent=2)
        
        deep_link_replays.append(replay_data["deep_link"])
    
    # Create fairness card
    fairness_card_file = workspace / "fairness_card.md"
    with open(fairness_card_file, 'w') as f:
        f.write(f"# ARC-AGI-2 Prize Track Fairness Card\n\n")
        f.write(f"**Demo ID:** {demo_id}\n")
        f.write(f"**SHA Commit:** {sha_commit}\n")
        f.write(f"**Timestamp:** {datetime.now().isoformat()}\n\n")
        f.write(f"## Performance Metrics\n")
        f.write(f"- Pass@2: {pass_at_2:.3f}\n")
        f.write(f"- Runtime: {total_runtime:.1f}s ({runtime_pct:.1f}% of 9h budget)\n")
        f.write(f"- Cost: ${total_cost:.2f}\n")
        f.write(f"- Dominance: 0 (zero dominance confirmed)\n\n")
        f.write(f"## Gate Status\n")
        for gate_name, status in gates_status.items():
            f.write(f"- {gate_name.replace('_', ' ').title()}: {'✅' if status else '❌'}\n")
        f.write(f"\n## Deep-Link Replays\n")
        for i, replay_url in enumerate(deep_link_replays, 1):
            f.write(f"{i}. [{replay_url}]({replay_url})\n")
        f.write(f"\n## Reproducibility\n")
        f.write(f"This submission is fully reproducible using SHA {sha_commit} with frozen prompts and deterministic execution.\n")
    
    execution_time = time.time() - start_time
    
    # Summary results
    results = {
        "success": all(gates_status.values()),
        "execution_time": execution_time,
        "rehearsal_id": demo_id,
        "sha_commit": sha_commit,
        "pass_at_2": pass_at_2,
        "gates_status": gates_status,
        "deep_link_replays": len(deep_link_replays),
        "container_validated": True,  # Mock validation
        "public_packet_location": str(workspace),
        "workspace": str(workspace),
        "full_report": {
            "task_results": mock_tasks,
            "manifest": manifest,
            "deep_link_replays": deep_link_replays,
            "fairness_card_location": str(fairness_card_file)
        }
    }
    
    print(f"\n✅ MOCK REHEARSAL COMPLETED")
    print(f"⏱️  Execution time: {execution_time:.1f}s")
    print(f"📁 Workspace: {workspace}")
    print(f"🎯 Submission ready: {'✅' if results['success'] else '❌'}")
    
    return results

def create_submission_zip(results: dict, zip_path: str):
    """Create submission zip file from results"""
    
    workspace = Path(results["workspace"])
    
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        
        # Copy key files to temp directory
        submission_csv = workspace / "submission.csv"
        if submission_csv.exists():
            (temp_path / "submission.csv").write_text(submission_csv.read_text())
        
        # Copy logs
        logs_dir = temp_path / "logs"
        logs_dir.mkdir()
        
        execution_log = workspace / "execution_log.txt"
        if execution_log.exists():
            (logs_dir / "execution.log").write_text(execution_log.read_text())
        
        # Copy manifest
        manifest_file = workspace / "sha_manifest.json"
        if manifest_file.exists():
            (temp_path / "sha_manifest.json").write_text(manifest_file.read_text())
        
        # Copy replays
        replays_dir = workspace / "replays"
        if replays_dir.exists():
            import shutil
            shutil.copytree(replays_dir, temp_path / "replays")
        
        # Copy fairness card
        fairness_card = workspace / "fairness_card.md"
        if fairness_card.exists():
            (temp_path / "fairness_card.md").write_text(fairness_card.read_text())
        
        # Create zip file
        with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
            for file_path in temp_path.rglob('*'):
                if file_path.is_file():
                    arcname = file_path.relative_to(temp_path)
                    zipf.write(file_path, arcname)
        
        # Check zip size
        zip_size = Path(zip_path).stat().st_size
        print(f"📦 Submission zip created: {zip_size / 1024 / 1024:.1f}MB")
        
        return zip_size < (50 * 1024 * 1024)  # Under 50MB limit

if __name__ == "__main__":
    import sys
    
    demo_id = sys.argv[1] if len(sys.argv) > 1 else f"mock_demo_{int(time.time())}"
    base_path = Path.cwd()
    
    results = run_mock_rehearsal(demo_id, base_path)
    
    if len(sys.argv) > 2:
        zip_path = sys.argv[2]
        zip_success = create_submission_zip(results, zip_path)
        print(f"📦 Zip creation: {'✅' if zip_success else '❌'}")