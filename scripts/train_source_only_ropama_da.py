# -*- coding: utf-8 -*-
"""
Created on Thu Dec  3 21:04:37 2026

@author: Marcel
"""

# %% Imports

# From standard modules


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

# %% Experiment configuration

# ---- Experiment config ----
# Train config
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PIN_MEMORY = DEVICE == "cuda"
DEBUG = True
SEED = 42
WORKERS = 0 if DEBUG else 4
BATCH_SIZE = 16
LR = 1e-4
EPOCHS = 5 if DEBUG else 40
SOURCE_TRAIN_MIN_POS_FRAC = 0.02

# Data config
CHANNELS = 14
NUM_CLASSES = 2
IGNORE_INDEX = 255
OUTPUT_DIR = "outputs/ropama_da__source_only__ro2pa"
ROOT = "data/deforest_patches"
SOURCE = "PA"
TARGET = "RO"

# %% Main Script Function

def main():
    seed_train(SEED) # Experiment seed for basic reproducibility
    
    # Load D8 transform for data augmentation
    transform = RandomD8()

    # Load min/max stored statistics for Source/Train
    stats_path = MinMaxStats.path_for(ROOT, SOURCE, split="train")
    source_train_stats = MinMaxStats.load(stats_path)
        
    # Load Datasets for Source Domain
    train_source_ds = PatchDataset(root=ROOT, domain=SOURCE, split="train",
                                   transform=transform, stats=source_train_stats,
                                   min_pos_frac=SOURCE_TRAIN_MIN_POS_FRAC)
    val_source_ds = PatchDataset(root=ROOT, domain=SOURCE, split="valid",
                                 transform=None, stats=source_train_stats,
                                 min_pos_frac=SOURCE_TRAIN_MIN_POS_FRAC)
    
    # Load Valid Dataset for Target Domain (train is not loaded for source-only)
    val_target_ds = PatchDataset(root=ROOT, domain=TARGET, split="valid",
                                 transform=None, stats=source_train_stats,
                                 min_pos_frac=None)

    # Build DataLoaders for Source Domain
    train_source_loader = DataLoader(train_source_ds, batch_size=BATCH_SIZE, shuffle=True,
                                     num_workers=WORKERS, pin_memory=PIN_MEMORY)
    val_source_loader = DataLoader(val_source_ds, batch_size=BATCH_SIZE, shuffle=False, 
                                   num_workers=WORKERS, pin_memory=PIN_MEMORY)
    
    # Build Valid DataLoader for Target Domain
    val_target_loader = DataLoader(val_target_ds, batch_size=BATCH_SIZE, shuffle=False,
                                   num_workers=WORKERS, pin_memory=PIN_MEMORY)
    
    # Build ResUnet model
    model = ResUnet(in_channels=CHANNELS, out_channels=NUM_CLASSES, features=[64, 128, 256, 512])
    
    # Initialize SourceOnlyTrainer
    trainer = SourceOnlyTrainer(
        model=model,
        train_source_loader=train_source_loader,
        train_target_loader=None,  # Not used in pure source-only training
        val_source_loader=val_source_loader,
        val_target_loader=val_target_loader,
        lr=LR,
        device=DEVICE,
        num_classes=NUM_CLASSES,
        output_dir=OUTPUT_DIR,
        ignore_index=IGNORE_INDEX,
        monitor_metric="F1-Score"
    )
    
    # Execute the Training Loop
    print("[*] Starting Source-Only training pipeline...")
    trainer.train(EPOCHS)
    print("[*] Source-only training completed successfully!")
    
# %% Execute main

if __name__ == "__main__":
    main()
