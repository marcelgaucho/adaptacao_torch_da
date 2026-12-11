# -*- coding: utf-8 -*-
"""
Created on Thu Dec 10 18:10:46 2026

@author: Marcel
"""

# %% Imports

# From standard modules
import json
from pathlib import Path



# %%

def save_metrics_json(filepath: str | Path, payload: dict, run_dir: str | Path) -> Path:
    """Save evaluation metrics and experiment metadata as formatted JSON."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=4), encoding="utf-8")
    return path


eval_dir = trainer.run_dir / "eval"
results = {
    "source_domain": SOURCE,
    "target_domain": TARGET,
    "checkpoint": str(best_ckpt) if best_ckpt.exists() else "last_epoch",
    "num_classes": NUM_CLASSES,
    "ignore_index": IGNORE_INDEX,
    "test_patches": {
        "source": test_source_metrics,
        "target": test_target_metrics,
    },
}
saved_path = save_metrics_json(eval_dir / "test_patches_metrics.json", results)
print(f"[*] Saved evaluation metrics to: {saved_path}")

# %%

class JsonMetricsSaver:
    def __init__(self, run_dir: str | Path, source: str, target: str, 
                 ) -> Path:
        self.eval_dir = Path(run_dir) / "eval"
        self.eval_dir.mkdir(parents=True, exist_ok=True)
        
    def save(self):
        pass
        
        
# %%

def save_test_metrics_json(run_dir: str | Path, source: str, target: str, num_classes: int,
                           ignore_index: int, test_source_metrics: dict, test_target_metrics: dict,
                           filename="test_patches_metrics.json"):
    """Save test metrics from source and target domains as a JSON."""
    # Create eval dir
    eval_dir = Path(run_dir) / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    
    # Define results map
    results = {
        "source_domain": source,
        "target_domain": target,
        "num_classes": num_classes,
        "ignore_index": ignore_index,
        "test_patches": {
            "source": test_source_metrics,
            "target": test_target_metrics,
        }
    }
    
    # Export results to JSON
    
    
    