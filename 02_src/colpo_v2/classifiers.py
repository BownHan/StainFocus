"""Unmodified torchvision classifier families, with only the class output replaced."""
import torch
from torch import nn
from torchvision import models

WEIGHTS = {
    'resnet18': models.ResNet18_Weights.IMAGENET1K_V1,
    'resnet34': models.ResNet34_Weights.IMAGENET1K_V1,
    'resnet50': models.ResNet50_Weights.IMAGENET1K_V1,
    'densenet121': models.DenseNet121_Weights.IMAGENET1K_V1,
    'vgg16_bn': models.VGG16_BN_Weights.IMAGENET1K_V1,
    'efficientnet_b0': models.EfficientNet_B0_Weights.IMAGENET1K_V1,
}


def build(name, pretrained=True):
    if name == 'kim2022_roi_channel_r50_adapt':
        model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None)
        original = model.conv1
        model.conv1 = nn.Conv2d(4, 64, 7, stride=2, padding=3, bias=False)
        with torch.no_grad():
            model.conv1.weight[:, :3].copy_(original.weight)
            model.conv1.weight[:, 3].zero_()
        model.fc = nn.Linear(model.fc.in_features, 1)
        return model
    model = getattr(models, name)(weights=WEIGHTS[name] if pretrained else None)
    if name.startswith('resnet'):
        model.fc = nn.Linear(model.fc.in_features, 1)
    elif name == 'densenet121':
        model.classifier = nn.Linear(model.classifier.in_features, 1)
    else:
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 1)
    return model


def optimizer(model, name):
    # Native classifier module, including original VGG/EfficientNet dropout and MLP.
    head = model.fc if hasattr(model, 'fc') else model.classifier
    head_ids = {id(p) for p in head.parameters()}
    return torch.optim.AdamW([
        {'params': [p for p in model.parameters() if id(p) not in head_ids], 'lr': 3e-5},
        {'params': head.parameters(), 'lr': 3e-4},
    ], weight_decay=.001)
