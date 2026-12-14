from pathlib import Path
from typing import Any, Callable

import torch
from PIL import Image, ImageFile
from torch.utils.data import Dataset

from ..utils.io import load_jsonl

ImageFile.LOAD_TRUNCATED_IMAGES = True


class VGDetectionDataset(Dataset):

    def __init__(
        self,
        jsonl_path: str | Path,
        image_index: dict[int, str],
        num_attributes: int = 400,
        transforms: Callable | None = None,
        limit: int = 0,
        max_boxes_per_image: int = 0,
    ) -> None:
        self.image_index = image_index
        self.num_attributes = int(num_attributes)
        self.transforms = transforms
        self.max_boxes_per_image = int(max_boxes_per_image)

        raw_rows = load_jsonl(jsonl_path, limit=limit)
        self.rows = [r for r in raw_rows if int(r["image_id"]) in self.image_index]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, dict[str, Any]]:
        row = self.rows[index]
        image_id = int(row["image_id"])
        img_path = self.image_index[image_id]

        with Image.open(img_path) as img:
            img = img.convert("RGB")
            width, height = img.size

        raw_boxes = row["boxes"]
        raw_labels = row["labels"]
        raw_attrs = row.get("attributes") or [[] for _ in raw_boxes]

        valid_boxes: list[list[float]] = []
        valid_labels: list[int] = []
        valid_attrs: list[list[int]] = []

        for box, label, attrs in zip(raw_boxes, raw_labels, raw_attrs):
            x1 = max(0.0, min(float(box[0]), float(width - 1)))
            y1 = max(0.0, min(float(box[1]), float(height - 1)))
            x2 = max(0.0, min(float(box[2]), float(width)))
            y2 = max(0.0, min(float(box[3]), float(height)))
            if (x2 - x1) >= 1.0 and (y2 - y1) >= 1.0:
                valid_boxes.append([x1, y1, x2, y2])
                valid_labels.append(int(label))
                valid_attrs.append(attrs)
                if self.max_boxes_per_image > 0 and len(valid_boxes) >= self.max_boxes_per_image:
                    break

        if valid_boxes:
            boxes_t = torch.tensor(valid_boxes, dtype=torch.float32)
            labels_t = torch.tensor(valid_labels, dtype=torch.int64)
            attr_t = torch.zeros((len(valid_boxes), self.num_attributes), dtype=torch.float32)
            has_attr_t = torch.zeros(len(valid_boxes), dtype=torch.bool)
            for i, attr_ids in enumerate(valid_attrs):
                if attr_ids:
                    attr_t[i, attr_ids] = 1.0
                    has_attr_t[i] = True
        else:
            boxes_t = torch.zeros((0, 4), dtype=torch.float32)
            labels_t = torch.zeros((0,), dtype=torch.int64)
            attr_t = torch.zeros((0, self.num_attributes), dtype=torch.float32)
            has_attr_t = torch.zeros((0,), dtype=torch.bool)

        target: dict[str, Any] = {
            "boxes": boxes_t,
            "labels": labels_t,
            "attributes": attr_t,
            "has_attributes": has_attr_t,
            "image_id": torch.tensor([image_id], dtype=torch.int64),
            "orig_size": torch.tensor([height, width], dtype=torch.int64),
        }

        if self.transforms is not None:
            img, target = self.transforms(img, target)

        return img, target


def detection_collate_fn(
    batch: list[tuple[torch.Tensor, dict[str, Any]]],
) -> tuple[list[torch.Tensor], list[dict[str, Any]]]:
    images, targets = zip(*batch)
    return list(images), list(targets)
