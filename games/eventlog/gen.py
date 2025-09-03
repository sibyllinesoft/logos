"""Event-Log Forensics Golden Snapshot Generator"""
import os
import json
from games.eventlog.spec import EventLogGame

def generate_golden_snapshots(seeds, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    
    golden_data = {"metadata": {"game": "eventlog", "seeds": seeds}, "snapshots": {}}
    
    for seed in seeds:
        game = EventLogGame(log_size=500, seed=seed)
        question = "How many failed login attempts occurred?"
        state = game.create_initial_state(question)
        
        golden_data["snapshots"][str(seed)] = {
            "seed": seed,
            "log_size": len(state.events),
            "question": question,
            "sample_events": [e.to_sexp() for e in state.events[:3]]
        }
    
    with open(os.path.join(output_dir, "eventlog_golden.json"), 'w') as f:
        json.dump(golden_data, f, indent=2)
    
    return golden_data

if __name__ == "__main__":
    generate_golden_snapshots([111, 222, 333], "artifacts/golden/eventlog/")