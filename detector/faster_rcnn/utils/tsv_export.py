import base64
import csv
import sys
from pathlib import Path
from typing import Any, Iterable

import numpy as np

FIELDNAMES = ["image_id", "image_w", "image_h", "num_boxes", "boxes", "features"]

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))


def encode_tsv_row(
    image_id: int,
    image_w: int,
    image_h: int,
    boxes: np.ndarray,
    features: np.ndarray,
) -> dict[str, Any]:
    boxes_f32 = np.ascontiguousarray(boxes, dtype=np.float32)
    feats_f32 = np.ascontiguousarray(features, dtype=np.float32)
    return {
        "image_id": int(image_id),
        "image_w": int(image_w),
        "image_h": int(image_h),
        "num_boxes": int(boxes_f32.shape[0]),
        "boxes": base64.b64encode(boxes_f32.tobytes()).decode("ascii"),
        "features": base64.b64encode(feats_f32.tobytes()).decode("ascii"),
    }


def decode_tsv_row(row: dict[str, str], feat_dim: int = 2048) -> dict[str, Any]:
    num_boxes = int(row["num_boxes"])
    boxes = np.frombuffer(base64.b64decode(row["boxes"]), dtype=np.float32).reshape(num_boxes, 4)
    features = np.frombuffer(base64.b64decode(row["features"]), dtype=np.float32).reshape(
        num_boxes, feat_dim
    )
    return {
        "image_id": int(row["image_id"]),
        "image_w": int(row["image_w"]),
        "image_h": int(row["image_h"]),
        "num_boxes": num_boxes,
        "boxes": boxes.copy(),
        "features": features.copy(),
    }


def write_tsv_features(rows: Iterable[dict[str, Any]], out_path: str | Path) -> int:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, delimiter="\t", fieldnames=FIELDNAMES)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
            count += 1
    return count
