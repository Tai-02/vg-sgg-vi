import random
from typing import Callable

import torch
from torchvision.transforms import functional as F


class Compose:

    def __init__(self, transforms: list[Callable]) -> None:
        self.transforms = transforms

    def __call__(self, image, target):
        for t in self.transforms:
            image, target = t(image, target)
        return image, target


class ToTensor:

    def __call__(self, image, target):
        return F.to_tensor(image), target


class RandomHorizontalFlip:

    def __init__(self, prob: float = 0.5) -> None:
        self.prob = prob

    def __call__(self, image: torch.Tensor, target: dict | None):
        if random.random() < self.prob:
            _, _, width = image.shape
            image = F.hflip(image)
            if target is not None and "boxes" in target and target["boxes"].numel() > 0:
                boxes = target["boxes"].clone()
                x1 = boxes[:, 0].clone()
                x2 = boxes[:, 2].clone()
                boxes[:, 0] = width - x2
                boxes[:, 2] = width - x1
                target["boxes"] = boxes
        return image, target
