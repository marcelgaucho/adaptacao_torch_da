# -*- coding: utf-8 -*-
"""
Created on Thu Dec  3 21:04:37 2026

@author: Marcel
"""

# %% Imports

# From standard modules
from dataclasses import asdict
from pathlib import Path

# From Pytorch
import torch
from torch.utils.data import DataLoader

# From our modules
from data.patches.deforestation import MinMaxStats
from data.deforest_dataset import PatchDataset
from data.utils.transforms import RandomD8
from models.resunet import ResUnet
from trainers.source_only import SourceOnlyTrainer
from utils.seed import seed_train
from utils.save import save_test_metrics_json
from evaluators.segmentation_evaluator import SegmentationEvaluator
from configs import ModelConfig, ExtractionConfig, TrainConfig, ExperimentConfig, build_experiment_config

# %% Experiment configuration

# Experiment config
METHOD = "source_only"
SOURCE = "PA"
TARGET = "RO"

# DEBUG mode overrides epochs with a small number
DEBUG = True

# Training epochs
EPOCHS = 40

# Machine train config
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PIN_MEMORY = DEVICE == "cuda"

# %% Main Script Function

def main():
    cfg = build_experiment_config(METHOD, SOURCE, TARGET, EPOCHS, DEBUG) # Build Experiment config
    ext = ExtractionConfig.load(cfg.patches_root) # Recover Extraction config
    seed_train(cfg.train.seed) # Experiment seed for basic reproducibility
    
    # Load D8 transform for data augmentation
    transform = RandomD8()

    # Load min/max stored statistics for Source/Train
    stats_path = MinMaxStats.path_for(cfg.patches_root, cfg.source, split="train")
    source_train_stats = MinMaxStats.load(stats_path)
    
    in_channels = len(source_train_stats.min) # derived from source train stats
        
    # Load Datasets for Source Domain
    train_source_ds = PatchDataset(root=cfg.patches_root, domain=cfg.source, split="train",
                                   transform=transform, stats=source_train_stats,
                                   min_pos_frac=cfg.train.source_min_pos_frac)
    val_source_ds = PatchDataset(root=cfg.patches_root, domain=cfg.source, split="valid",
                                 transform=None, stats=source_train_stats,
                                 min_pos_frac=cfg.train.source_min_pos_frac)
    
    # Load Valid Dataset for Target Domain (train is not loaded for source-only)
    val_target_ds = PatchDataset(root=cfg.patches_root, domain=cfg.target, split="valid",
                                 transform=None, stats=source_train_stats,
                                 min_pos_frac=None)

    # Build DataLoaders for Source Domain
    train_source_loader = DataLoader(train_source_ds, batch_size=cfg.train.batch_size, shuffle=True,
                                     num_workers=cfg.train.workers, pin_memory=PIN_MEMORY)
    val_source_loader = DataLoader(val_source_ds, batch_size=cfg.train.batch_size, shuffle=False, 
                                   num_workers=cfg.train.workers, pin_memory=PIN_MEMORY)
    
    # Build Valid DataLoader for Target Domain
    val_target_loader = DataLoader(val_target_ds, batch_size=cfg.train.batch_size, shuffle=False,
                                   num_workers=cfg.train.workers, pin_memory=PIN_MEMORY)
    
    # Build ResUnet model
    model = ResUnet(in_channels=in_channels, out_channels=cfg.model.num_classes,
                    features=cfg.model.features)
    
    # Initialize SourceOnlyTrainer
    trainer = SourceOnlyTrainer(
        model=model,
        train_source_loader=train_source_loader,
        train_target_loader=None,  # Not used in pure source-only training
        val_source_loader=val_source_loader,
        val_target_loader=val_target_loader,
        lr=cfg.train.lr,
        device=DEVICE,
        num_classes=cfg.model.num_classes,
        output_dir=f"{cfg.output_root}/{cfg.run_name}",
        ignore_index=ext.ignore_index,
        monitor_metric=cfg.train.monitor_metric
    )
    
    # One unique config.json per run, containing everything the test needs
    trainer.update_config({
        "experiment": asdict(cfg),
        "extraction": asdict(ext),
        "in_channels": in_channels,
        "paths": {
            "patches_root": str(Path(cfg.patches_root).resolve()),
            "dataset_root": str(Path(ext.dataset_root).resolve()),
        }
    })
    
    # Execute the Training Loop
    print("[*] Starting Source-Only training pipeline...")
    trainer.train(cfg.train.epochs)
    print("[*] Source-only training completed successfully!")
    
# %% Execute main

if __name__ == "__main__":
    main()
