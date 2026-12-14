from collections import OrderedDict

import torch
from torch import nn
from torchvision.models import ResNet101_Weights, resnet101
from torchvision.ops import misc as misc_nn_ops


class ResNetC4BoxHead(nn.Module):

    def __init__(self, layer4: nn.Module, out_channels: int = 2048) -> None:
        super().__init__()
        self.layer4 = layer4
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.out_channels = out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer4(x)
        x = self.avgpool(x)
        return torch.flatten(x, 1)


class ResNet101C4Backbone(nn.Module):

    def __init__(
        self,
        pretrained: bool = True,
        trainable_layers: int = 3,
        freeze_bn: bool = True,
        weights_path: str | None = None,
        allow_uncalibrated_frozen_bn: bool = False,
    ) -> None:
        super().__init__()
        use_frozen_bn = bool(
            freeze_bn and (pretrained or weights_path or allow_uncalibrated_frozen_bn)
        )
        norm_layer = misc_nn_ops.FrozenBatchNorm2d if use_frozen_bn else nn.BatchNorm2d
        weights = ResNet101_Weights.DEFAULT if (pretrained and not weights_path) else None
        backbone = resnet101(weights=weights, norm_layer=norm_layer)

        if weights_path:
            state = torch.load(weights_path, map_location="cpu", weights_only=True)
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            backbone.load_state_dict(state, strict=False)

        layers_to_train = ["layer4", "layer3", "layer2", "layer1", "conv1"][:trainable_layers]
        for name, param in backbone.named_parameters():
            if not any(name.startswith(layer) for layer in layers_to_train):
                param.requires_grad_(False)

        self.body = nn.Sequential(
            OrderedDict(
                [
                    ("conv1", backbone.conv1),
                    ("bn1", backbone.bn1),
                    ("relu", backbone.relu),
                    ("maxpool", backbone.maxpool),
                    ("layer1", backbone.layer1),
                    ("layer2", backbone.layer2),
                    ("layer3", backbone.layer3),
                ]
            )
        )
        self.box_head = ResNetC4BoxHead(backbone.layer4, out_channels=2048)
        self.out_channels = 1024

    def forward(self, x: torch.Tensor) -> OrderedDict[str, torch.Tensor]:
        return OrderedDict([("0", self.body(x))])
