"""Neural segmentation architectures, combined losses, and flip TTA."""

import torch
from torch import nn
from torch.nn import functional as F

MODEL_NAMES = ("unet", "attunet", "deeplabv3plus", "fpn")


def build_model(name, pretrained=False):
    import segmentation_models_pytorch as smp

    weights = "imagenet" if pretrained else None
    options = {"in_channels": 4, "classes": 1, "encoder_weights": weights}
    if name in ("unet", "attunet"):
        attention = "scse" if name == "attunet" else None
        return smp.Unet(encoder_name="resnet34", decoder_attention_type=attention, **options)
    models = {"deeplabv3plus": smp.DeepLabV3Plus, "fpn": smp.FPN}
    return models[name](encoder_name="efficientnet-b0", **options)


class SegmentationLoss(nn.Module):
    def __init__(self, focal=False):
        super().__init__()
        self.focal = focal

    def forward(self, logits, target):
        probability = logits.sigmoid()
        dice_loss = 1 - (2 * (probability * target).sum() + 1) / (probability.sum() + target.sum() + 1)
        bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        if self.focal:
            pt = torch.where(target == 1, probability, 1 - probability)
            alpha = torch.where(target == 1, 0.25, 0.75)
            bce = alpha * (1 - pt).square() * bce
        return 0.5 * bce.mean() + 0.5 * dice_loss


def probabilities(model, images, flips=False, original=None):
    base = model(images).sigmoid() if original is None else original
    if not flips:
        return base
    horizontal = model(images.flip((3,))).flip((3,)).sigmoid()
    vertical = model(images.flip((2,))).flip((2,)).sigmoid()
    return (base + horizontal + vertical) / 3
