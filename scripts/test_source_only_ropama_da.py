# -*- coding: utf-8 -*-
"""
Created on Thu Dec 17 10:59:36 2026

@author: Marcel
"""

# %% Imports

# From standard modules
import json 
from pathlib import Path

# From our modules
from configs import ExperimentConfig, ExtractionConfig
from data.patches.deforestation import DatasetLayout, RasterReader, MinMaxStats
from evaluators.tile_inference import TileInference
from evaluators.mosaic_evaluator import MosaicEvaluator
from evaluators.segmentation_evaluator import SegmentationEvaluator
from models.resunet import ResUnet
from utils.latest_run import find_latest_run

# From other modules
import torch

# %%

# -- Test config
RUN_DIR = None # e.g. "outputs/source_only__PA2RO_20261216_101500"; None -> latest run
OUTPUT_ROOT = "outputs"
RUN_NAME = "source_only__PA2RO" # only used when RUN_DIR is None
CHECKPOINT = "best_model.pth"     # or "source_only_final.pth"
TEST_OVERLAP = 0.5
BATCH_SIZE = 32
SAVE_PREDS = True # save georeferenced predicted mosaics
EVAL_PATCHES = True # also report patch-level metrics

# -- Machine config
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# %%

def main():
    run_dir = Path(RUN_DIR) if RUN_DIR else find_latest_run(OUTPUT_ROOT, RUN_NAME)
    print(f"[*] Evaluating run: {run_dir} | checkpoint: {CHECKPOINT} | test overlap: {TEST_OVERLAP}")
    
    # Recover everything the run saved
    saved = json.loads((run_dir / "config.json").read_text())
    cfg = ExperimentConfig.from_dict(saved["experiment"])
    ext = ExtractionConfig(**saved["extraction"])
    in_channels = saved["in_channels"]
    patches_root = saved["paths"]["patches_root"]    # absolute paths stored at training time
    dataset_root = saved["paths"]["dataset_root"]
    
    # Stats of source/train (used for both domains, as in training)
    stats = MinMaxStats.load(MinMaxStats.path_for(patches_root, cfg.source, split="train"))
    if len(stats.min) != in_channels:
        raise ValueError(f"Stats have {len(stats.min)} channels, run was trained with {in_channels}.")
        
    # Model + checkpoint
    model = ResUnet(in_channels=in_channels, out_channels=cfg.model.num_classes,
                    features=cfg.model.features).to(DEVICE)
    ckpt_path = run_dir / "checkpoints" / CHECKPOINT
    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE, weights_only=True))
    model.eval()
    
    # Tile-level evaluation, same label builder / dtype as the extraction
    layout = DatasetLayout(dataset_root)
    extractor = ext.make_extractor("test", overlap=TEST_OVERLAP)
    inference = TileInference(model, extractor, stats, DEVICE,
                              batch_size=BATCH_SIZE, img_dtype=ext.np_dtype)
    mosaic_eval = MosaicEvaluator(
        inference, RasterReader(), ext.make_label_builder(),
        SegmentationEvaluator(cfg.model.num_classes, DEVICE, ext.ignore_index),
        patch_evaluator=(SegmentationEvaluator(cfg.model.num_classes, DEVICE, ext.ignore_index)
                         if EVAL_PATCHES else None)
    )
    
    # Outputs go inside the run, one folder per (checkpoint, overlap) so reruns don't overwrite
    test_dir = run_dir / "test" / f"{Path(CHECKPOINT).stem}_ov{TEST_OVERLAP}"
    test_dir.mkdir(parents=True, exist_ok=True)
    
    results = {}
    for role, domain in (("source", cfg.source), ("target", cfg.target)):
        print(f"[*] Test {role} ({domain})")
        results[role] = mosaic_eval.evaluate(
            layout.samples(domain, "test"),
            save_dir=(test_dir / "predictions" / domain) if SAVE_PREDS else None,
        )
        print(f"Test {role} metrics: {results[role]['mosaic']}")
        if EVAL_PATCHES:
            print(f"Test {role} patch:  {results[role]['patch']}")
        
    # Metrics + what produced them
    report = {
        "run_dir": str(run_dir),
        "checkpoint": CHECKPOINT,
        "test_overlap": TEST_OVERLAP,
        "source": cfg.source,
        "target": cfg.target,
        "num_classes": cfg.model.num_classes,
        "ignore_index": ext.ignore_index,
        "metrics": results,
    }
    (test_dir / "test_metrics.json").write_text(json.dumps(report, indent=4))
    print(f"[*] Saved: {test_dir / 'test_metrics.json'}")
    
# %%

if __name__ == '__main__':
    main()

