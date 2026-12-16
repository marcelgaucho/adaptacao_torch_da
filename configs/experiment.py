# -*- coding: utf-8 -*-
"""
Created on Tue Dec 15 18:15:45 2026

@author: Marcel
"""

# %% Imports

# From standard modules
from dataclasses import dataclass, field, asdict, replace
from pathlib import Path
import json

# From our modules
from .model import ModelConfig
from .train import TrainConfig

# %%

@dataclass(frozen=True)
class ExperimentConfig:
    method: str = "source_only"
    source: str = "PA"
    target: str = "RO"
    patches_root: str = "deforest_patches/"
    output_root: str = "outputs"
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    @property
    def run_name(self):
        return f"{self.method}__{self.source}2{self.target}"

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        m, t = dict(d.pop("model")), d.pop("train")
        m["features"] = tuple(m["features"])  # JSON turns tuples into lists
        return cls(model=ModelConfig(**m), train=TrainConfig(**t), **d)

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text()))

    def save(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=4))
        
# %%

def build_experiment_config(method: str, source: str, target: str, 
                            epochs: int | None = None, debug=False) -> ExperimentConfig:
    """Build an ExperimentConfig with optional epochs and debug config overrides."""
    cfg = ExperimentConfig(method=method, source=source, target=target)
    
    if epochs is not None: 
        cfg = replace(cfg, train=replace(cfg.train, epochs=epochs))

    if debug:
        cfg = replace(cfg, train=replace(cfg.train, epochs=4, workers=0))
        
    return cfg
        
