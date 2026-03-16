import torch
import torch.nn as nn
import timm

class EfficientNetClassifier(nn.Module):
    """基于EfficientNet的图像分类器"""
    def __init__(self, num_classes, variant='b0', dropout=0.3):
        super().__init__()
        feature_dims = {
            'b0': 1280, 'b1': 1280, 'b2': 1408,
            'b3': 1536, 'b4': 1792, 'b5': 2048,
            'b6': 2304, 'b7': 2560
        }
        model_names = {
            'b0': 'tf_efficientnet_b0', 'b1': 'tf_efficientnet_b1',
            'b2': 'tf_efficientnet_b2', 'b3': 'tf_efficientnet_b3',
            'b4': 'tf_efficientnet_b4', 'b5': 'tf_efficientnet_b5',
            'b6': 'tf_efficientnet_b6', 'b7': 'tf_efficientnet_b7'
        }
        self.variant = variant
        self.feature_dim = feature_dims[variant]
        model_name = model_names[variant]

        self.backbone = timm.create_model(
            model_name, pretrained=False, num_classes=0, global_pool=''
        )
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.feature_dim, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(dropout / 2),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        features = self.backbone(x)
        pooled = self.global_pool(features)
        flattened = pooled.flatten(1)
        output = self.classifier(flattened)
        return output