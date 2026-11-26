"""ResNet50 transfer-learning model."""
import torch.nn as nn
from torchvision import models

import config


def build_model(pretrained: bool = True) -> nn.Module:
    weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    model = models.resnet50(weights=weights)  # first run downloads ~100 MB (needs internet)
    in_features = model.fc.in_features        # 2048
    model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(in_features, config.NUM_CLASSES))
    return model


def freeze_backbone(model: nn.Module):
    """Phase 1: train only the new final layer."""
    for p in model.parameters():
        p.requires_grad = False
    for p in model.fc.parameters():
        p.requires_grad = True


def unfreeze_for_finetune(model: nn.Module):
    """Phase 2: also train the last residual stage (layer4)."""
    for p in model.layer4.parameters():
        p.requires_grad = True
