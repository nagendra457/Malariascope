import torch.nn as nn
import torchvision.models as tv

CLASSES = ["Parasitized", "Uninfected"]

MODEL_NAMES = [
    "custom_cnn",
    "resnet18",
    "resnet50",
    "mobilenet_v2",
    "efficientnet_b0",
    "densenet121"
]

DISPLAY = {
    "custom_cnn": "Custom CNN",
    "resnet18": "ResNet-18",
    "resnet50": "ResNet-50",
    "mobilenet_v2": "MobileNetV2",
    "efficientnet_b0": "EfficientNet-B0",
    "densenet121": "DenseNet-121"
}


def _blk(i, o):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1, bias=False),
        nn.BatchNorm2d(o),
        nn.ReLU(True),

        nn.Conv2d(o, o, 3, padding=1, bias=False),
        nn.BatchNorm2d(o),
        nn.ReLU(True),

        nn.MaxPool2d(2)
    )


class CustomCNN(nn.Module):
    def __init__(self, nc=2):
        super().__init__()

        self.features = nn.Sequential(
            _blk(3, 32),
            _blk(32, 64),
            _blk(64, 128),
            _blk(128, 256)
        )

        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(256, nc)
        )

    def forward(self, x):
        return self.head(self.features(x))


def build_model(
    name: str,
    pretrained: bool = True,
    nc: int = 2
) -> nn.Module:

    w = "DEFAULT" if pretrained else None

    # Custom CNN
    if name == "custom_cnn":
        return CustomCNN(nc)

    # ResNet18
    if name == "resnet18":
        m = tv.resnet18(weights=w)
        m.fc = nn.Linear(m.fc.in_features, nc)
        return m

    # ResNet50
    if name == "resnet50":
        m = tv.resnet50(weights=w)
        m.fc = nn.Linear(m.fc.in_features, nc)
        return m

    # MobileNetV2
    if name == "mobilenet_v2":
        m = tv.mobilenet_v2(weights=w)
        m.classifier[1] = nn.Linear(m.last_channel, nc)
        return m

    # EfficientNet-B0
    if name == "efficientnet_b0":
        m = tv.efficientnet_b0(weights=w)
        m.classifier[1] = nn.Linear(
            m.classifier[1].in_features,
            nc
        )
        return m

    # DenseNet121
    if name == "densenet121":
        m = tv.densenet121(weights=w)
        m.classifier = nn.Linear(
            m.classifier.in_features,
            nc
        )
        return m

    raise ValueError(f"Unknown model: {name}")