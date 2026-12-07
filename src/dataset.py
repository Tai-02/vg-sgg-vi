
import json
from pathlib import Path

import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms


class VGRelationDataset(Dataset):
    def __init__(self, jsonl, image_root, image_size=224, limit=0):
        self.rows = []
        self.image_root = Path(image_root)

        with open(jsonl, encoding="utf8") as f:
            for line in f:
                if line.strip():
                    self.rows.append(json.loads(line))

        if limit and limit > 0:
            self.rows = self.rows[:limit]

        self.image_paths = {}

        for path in self.image_root.rglob("*"):
            if path.is_file() and path.suffix.lower() in {
                ".jpg",
                ".jpeg",
                ".png",
            }:
                self.image_paths[path.stem] = path

        self.tf = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                [0.485, 0.456, 0.406],
                [0.229, 0.224, 0.225],
            ),
        ])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        iid = r["image_id"]

        p = self.image_paths.get(str(iid))

        if p is None:
            raise FileNotFoundError(
                f"Image {iid} not found below {self.image_root}"
            )

        with Image.open(p) as source:
            im = source.convert("RGB")

        w, h = im.size

        def crop(box):
            x, y, bw, bh = map(float, box)

            x1 = max(0, min(w - 1, int(x)))
            y1 = max(0, min(h - 1, int(y)))
            x2 = max(x1 + 1, min(w, int(x + bw)))
            y2 = max(y1 + 1, min(h, int(y + bh)))

            return self.tf(im.crop((x1, y1, x2, y2)))

        sb = r["sb"]
        ob = r["ob"]

        ux1 = min(sb[0], ob[0])
        uy1 = min(sb[1], ob[1])
        ux2 = max(sb[0] + sb[2], ob[0] + ob[2])
        uy2 = max(sb[1] + sb[3], ob[1] + ob[3])

        union = [
            ux1,
            uy1,
            ux2 - ux1,
            uy2 - uy1,
        ]

        visual = torch.stack([
            crop(sb),
            crop(ob),
            crop(union),
        ])

        def norm(box):
            return [
                box[0] / w,
                box[1] / h,
                box[2] / w,
                box[3] / h,
                (box[0] + box[2] / 2) / w,
                (box[1] + box[3] / 2) / h,
            ]

        a = norm(sb)
        b = norm(ob)

        ix = max(
            0,
            min(sb[0] + sb[2], ob[0] + ob[2])
            - max(sb[0], ob[0]),
        )

        iy = max(
            0,
            min(sb[1] + sb[3], ob[1] + ob[3])
            - max(sb[1], ob[1]),
        )

        inter = ix * iy
        area1 = sb[2] * sb[3]
        area2 = ob[2] * ob[3]

        iou = inter / max(1, area1 + area2 - inter)

        spatial = torch.tensor(
            a[:4] + b[:4] + [
                b[4] - a[4],
                b[5] - a[5],
                area1 / max(1, area2),
                iou,
            ],
            dtype=torch.float32,
        )

        return {
            "visual": visual,
            "spatial": spatial,
            "subject": torch.tensor(r["subject_class_id"]),
            "object": torch.tensor(r["object_class_id"]),
            "target": torch.tensor(r["predicate_id"]),
            "image_id": iid,
            "subject_id": r["subject_id"],
            "object_id": r["object_id"],
        }


def collate_relations(batch):
    return {
        "visual": torch.stack([x["visual"] for x in batch]),
        "spatial": torch.stack([x["spatial"] for x in batch]),
        "subject": torch.stack([x["subject"] for x in batch]),
        "object": torch.stack([x["object"] for x in batch]),
        "target": torch.stack([x["target"] for x in batch]),
        "image_id": [x["image_id"] for x in batch],
        "subject_id": [x["subject_id"] for x in batch],
        "object_id": [x["object_id"] for x in batch],
    }
