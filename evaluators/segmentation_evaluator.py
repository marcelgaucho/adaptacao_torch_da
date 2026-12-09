# -*- coding: utf-8 -*-
"""
Created on Thu Nov  5 15:40:16 2026

@author: Marcel
"""

# %% Imports

# From Pytorch
import torch
import torch.nn as nn
from torchmetrics.classification import (MulticlassJaccardIndex, 
                                         MulticlassF1Score, 
                                         MulticlassPrecision,
                                         MulticlassRecall)


# %%

class SegmentationEvaluator:
    """
    Evaluator class for semantic segmentation tasks.
    Computes standard metrics including mIoU, F1-Score, Precision, and Recall.
    """
    def __init__(self, num_classes: int, device: str, ignore_index: int = 255):
        self.num_classes = num_classes
        self.device = device
        self.ignore_index = ignore_index
        self.is_binary = (num_classes == 2)
        
        avg_mode = "none" if self.is_binary else "macro" # Average metrics for all classes if there is more than 2 classes
        
        # Metrics (IoU, F1, Precision and Recall)
        self.miou = MulticlassJaccardIndex(num_classes=num_classes, ignore_index=ignore_index, average=avg_mode).to(device)
        self.f1 = MulticlassF1Score(num_classes=num_classes, ignore_index=ignore_index, average=avg_mode).to(device)
        self.precision = MulticlassPrecision(num_classes=num_classes, ignore_index=ignore_index, average=avg_mode).to(device)
        self.recall = MulticlassRecall(num_classes=num_classes, ignore_index=ignore_index, average=avg_mode).to(device)
        
        # Metric-Object map
        self._metrics = {"mIoU": self.miou, "F1-Score": self.f1,
                         "Precision": self.precision, "Recall": self.recall}
        
    def reset(self):
        """Resets all accumulated metric states."""
        for m in self._metrics.values():
            m.reset()
            
    def update(self, preds, masks):
        """Updates metric states with a batch of predicted masks and targets."""
        for m in self._metrics.values():
            m.update(preds, masks)
            
    def compute(self) -> dict:
        """Computes and returns the final metric dictionary from accumulated states."""
        out = {k: m.compute() for k, m in self._metrics.items()}
        
        if self.is_binary: # Get metric for the positive class
            return {k: v[1].item() for k, v in out.items()}
            
        return {k: v.item() for k, v in out.items()} # Convert tensor outputs to native Python floats
    
    @torch.no_grad()
    def evaluate(self, model, loader) -> dict:
        """Evaluates the model on a given validation or test DataLoader."""
        model.eval() # Put model in eval mode
        self.reset() # Reset all metric states before starting evaluation
        
        for batch in loader:
            preds = model(batch["image"].to(self.device)).argmax(dim=1) # Prediction computation and extraction
            self.update(preds, batch["mask"].to(self.device)) # Metrics update with the batch prediction
            
        return self.compute()