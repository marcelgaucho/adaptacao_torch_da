# -*- coding: utf-8 -*-
"""
Created on Sat Dec 19 10:59:27 2026

@author: Marcel
"""

# %% Imports

# From standard libraries
import math
import itertools
import time

# From Pytorch
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.optim.lr_scheduler import ConstantLR

# From our modules
from .base_trainer import BaseTrainer
from models.dann_blocks import GradientReversalLayer, DomainDiscriminator, FeatureHook

# %%

class DANNTrainer(BaseTrainer):
    """
    DANN (Ganin et al., 2016): adversarial domain adaptation with a gradient reversal layer.

    Supervised segmentation loss on source + domain classification loss on source and target
    features. The GRL makes the encoder learn domain-invariant features.
    """
    
    def __init__(self, model, train_source_loader, train_target_loader,
                 val_source_loader, val_target_loader,
                 feature_layer: nn.Module, feature_channels: int,
                 lr=1e-4, disc_lr=None, domain_weight=1.0, hidden=256, **kwargs):
        """Initializes DANN hook, discriminator, optimizer, and segmentation loss."""
        super().__init__(model, train_source_loader, train_target_loader,
                         val_source_loader, val_target_loader, **kwargs)
        
        self.domain_weight = domain_weight  # domain loss weight when summing it with seg loss
        self.hook = FeatureHook(feature_layer)  # captures an intermediate feature map without altering model
        self.discriminator = DomainDiscriminator(
            feature_channels, hidden
        ).to(self.device)  # spatial domain classifier (0 = source, 1 = target)
        
        # Single optimizer for model and discriminator with per-group learning rates
        self.optimizer = optim.Adam([
            {"params": self.model.parameters(), "lr": lr},
            {"params": self.discriminator.parameters(), "lr": disc_lr or lr},
        ])
        
        self.seg_criterion = nn.CrossEntropyLoss(ignore_index=self.ignore_index)
        
        self.config.update({
            "trainer": "DANNTrainer",
            "learning_rate": lr,
            "discriminator_learning_rate": disc_lr or lr,
            "domain_weight": domain_weight,
            "discriminator_hidden": hidden, # hidden channels in discriminator
            "feature_channels": feature_channels, # discriminator input channels
            "optimizer": "Adam",
            "criterion": "CrossEntropyLoss + BCEWithLogits(domain)",
            "lambda_schedule": "2/(1+exp(-10p)) - 1",
        })
        
    @staticmethod
    def _lambda_schedule(progress: float) -> float:
        """Ganin et al. schedule: ramps from 0 to 1 as progress goes from 0 to 1."""
        return 2.0 / (1.0 + math.exp(-10.0 * progress)) - 1.0
    
    def _domain_loss(self, features, batch_size_source):
        """BCE over the discriminator map; first `batch_size_source` samples are source (0), rest target (1)."""
        logits = self.discriminator(features)
        labels = torch.zeros_like(logits)
        labels[batch_size_source:] = 1.0
        loss = F.binary_cross_entropy_with_logits(logits, labels)
        acc = ((logits > 0).float() == labels).float().mean()
        return loss, acc
    
    def train(self, num_epochs: int):
        scheduler = ConstantLR(self.optimizer, factor=1.0, total_iters=num_epochs)
        iters_per_epoch = len(self.train_source_loader)
        total_iters = num_epochs * iters_per_epoch
        target_iter = itertools.cycle(self.train_target_loader)  # target loader may be shorter/longer
        step = 0
        
        print(f"[*] Starting DANN training for {num_epochs} epochs. Monitoring metric: val_source/{self.monitor_metric}")
        self.start_timer()
        
        for epoch in range(num_epochs):
            epoch_start = time.perf_counter()
            epoch_idx = epoch + 1
            self.model.train()
            self.discriminator.train()
            sums = {"loss": 0.0, "seg": 0.0, "dom": 0.0, "dom_acc": 0.0}
            
            for source_batch in self.train_source_loader:
                target_batch = next(target_iter)
                
                x_s = source_batch["image"].to(self.device)
                y_s = source_batch["mask"].to(self.device)
                x_t = target_batch["image"].to(self.device)  # target masks are never used
                bs = x_s.size(0)
                
                lambd = self._lambda_schedule(step / total_iters)
                self.discriminator.grl.set_lambda(lambd)
                
                # Single forward pass on both domains (BatchNorm sees mixed statistics)
                outputs = self.model(torch.cat([x_s, x_t], dim=0))
                seg_loss = self.seg_criterion(outputs[:bs], y_s)
                dom_loss, dom_acc = self._domain_loss(self.hook.features, bs)
                loss = seg_loss + self.domain_weight * dom_loss
                
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                
                sums["loss"] += loss.item()
                sums["seg"] += seg_loss.item()
                sums["dom"] += dom_loss.item()
                sums["dom_acc"] += dom_acc.item()
                step += 1
                
            self.hook.features = None  # release feature references
            
            avg = {k: v / iters_per_epoch for k, v in sums.items()}
            epoch_duration = time.perf_counter() - epoch_start
            current_lr = self.optimizer.param_groups[0]["lr"]
            
            print(f"[DANN] Epoch [{epoch_idx}/{num_epochs}] - Loss: {avg['loss']:.4f} "
                  f"(seg {avg['seg']:.4f} | dom {avg['dom']:.4f} | dom_acc {avg['dom_acc']:.3f}) "
                  f"- lambda: {lambd:.3f} - Time: {epoch_duration:.2f}s")
            
            self.log_scalar("train/loss", avg["loss"], epoch_idx)
            self.log_scalar("train/seg_loss", avg["seg"], epoch_idx)
            self.log_scalar("train/domain_loss", avg["dom"], epoch_idx)
            self.log_scalar("train/domain_acc", avg["dom_acc"], epoch_idx)
            self.log_scalar("train/lambda", lambd, epoch_idx)
            self.log_scalar("train/lr", current_lr, epoch_idx)
            self.log_scalar("train/epoch_time_sec", epoch_duration, epoch_idx)
            
            source_metrics = self._evaluate_and_log(self.val_source_loader, prefix="val_source", epoch=epoch_idx)
            if source_metrics:
                self.check_and_save_best_model(source_metrics, epoch_idx)
            self._evaluate_and_log(self.val_target_loader, prefix="val_target", epoch=epoch_idx)
            
            scheduler.step()
            
        self._save_checkpoint("dann_final.pth")
        print(f"[*] Training completed successfully! Best source {self.monitor_metric}: {self.best_metric_value:.4f}")
        self.hook.remove()
        self.close()
            
                
        
