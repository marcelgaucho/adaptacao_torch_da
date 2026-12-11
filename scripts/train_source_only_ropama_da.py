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
from utils.save import save_test_metrics_json
from evaluators.segmentation_evaluator import SegmentationEvaluator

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
EPOCHS = 4 if DEBUG else 40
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
    
    # Load best checkpoint saved during training before test evaluation
    best_ckpt = trainer.save_dir / "best_model.pth"
    if best_ckpt.exists():
        model.load_state_dict(torch.load(best_ckpt, map_location=DEVICE, weights_only=True))
        print(f"[*] Loaded best checkpoint from: {best_ckpt}")
    else:
        raise RuntimeError(f"[!] Best checkpoint not found at {best_ckpt}.")
    
    # Load the test dataset for Source and Target domains
    test_source_ds = PatchDataset(root=ROOT, domain=SOURCE, split="test",
                                  transform=None, stats=source_train_stats,
                                  min_pos_frac=None)
    test_target_ds = PatchDataset(root=ROOT, domain=TARGET, split="test",
                                  transform=None, stats=source_train_stats,
                                  min_pos_frac=None)
    
    # Build DataLoaders from the test Datasets to produce 4D (B, C, H, W) batches
    test_source_loader = DataLoader(test_source_ds, batch_size=BATCH_SIZE, shuffle=False,
                                    num_workers=WORKERS, pin_memory=PIN_MEMORY)
    test_target_loader = DataLoader(test_target_ds, batch_size=BATCH_SIZE, shuffle=False,
                                    num_workers=WORKERS, pin_memory=PIN_MEMORY)    
    
    # Compute metrics for test set of Source and Target domains
    evaluator = SegmentationEvaluator(NUM_CLASSES, DEVICE, IGNORE_INDEX)
    test_source_metrics = evaluator.evaluate(model, test_source_loader)
    test_target_metrics = evaluator.evaluate(model, test_target_loader)
    
    print('Test Source Metrics: ', test_source_metrics)
    print('Test Target Metrics: ', test_target_metrics)
    
    # Export results dict including metrics to JSON
    save_test_metrics_json(trainer.run_dir, SOURCE, TARGET, NUM_CLASSES, IGNORE_INDEX, 
                           test_source_metrics, test_target_metrics)  
    
# %% Execute main

if __name__ == "__main__":
    main()
