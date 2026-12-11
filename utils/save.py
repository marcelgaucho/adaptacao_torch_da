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
    results_path = eval_dir / filename
    results_path.write_text(json.dumps(results, indent=4), encoding="utf-8")
    
    return results_path
    
    