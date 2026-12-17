# -*- coding: utf-8 -*-
"""
Created on Thu Dec 17 12:34:54 2026

@author: Marcel
"""

# %% Imports

# From standard libraries
import re
from pathlib import Path

# %%

def find_latest_run(output_root, run_name) -> Path:
    """Most recent run dir named '<run_name>_<YYYYmmdd_HHMMSS>' (timestamps sort chronologically)."""
    pattern = re.compile(rf"^{re.escape(run_name)}_\d{{8}}_\d{{6}}$")
    runs = sorted(p for p in Path(output_root).iterdir() if p.is_dir() and pattern.match(p.name))
    if not runs:
        raise FileNotFoundError(f"No run found for '{run_name}' in {output_root}")
    return runs[-1]
