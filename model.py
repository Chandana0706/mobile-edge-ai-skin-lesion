"""Compact MobileNetV3 skin-lesion classifier (research prototype)."""
from __future__ import annotations
import torch
from torch import nn
from torchvision.models import mobilenet_v3_small


def build_model(num_classes: int, pretrained: bool = False) -> nn.Module:
    """Build MobileNetV3-Small. pretrained=False avoids hidden network downloads."""
    weights = None
    if pretrained:
        from torchvision.models import MobileNet_V3_Small_Weights
        weights = MobileNet_V3_Small_Weights.DEFAULT
    model = mobilenet_v3_small(weights=weights)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model


def load_checkpoint(path: str, device: torch.device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    classes = checkpoint["classes"]
    model = build_model(len(classes))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    return model, classes, checkpoint
