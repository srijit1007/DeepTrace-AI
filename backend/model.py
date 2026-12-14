import torch
import torch.nn as nn
import timm


class DeepFakeModel(nn.Module):
    def __init__(self, pretrained=True):
        super(DeepFakeModel, self).__init__()

        # Load EfficientNet
        self.backbone = timm.create_model(
            'efficientnet_b4',
            pretrained=pretrained,
            num_classes=0
        )

        in_features = self.backbone.num_features

        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 1)
        )

    def forward(self, x):
        x = self.backbone(x)
        x = self.classifier(x)
        return x