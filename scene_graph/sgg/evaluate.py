from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataset import SGGPairDataset, collate_sgg_pairs
from .metrics import score_all_pairs_recall
from .utils import load_jsonl, write_jsonl


@torch.inference_mode()
def evaluate_sgg_all_pairs(
    model: torch.nn.Module,
    processed_dir: str | Path,
    feature_dir: str | Path,
    image_index: dict[int, str],
    split: str = "test",
    batch_size: int = 128,
    num_workers: int = 2,
    max_objects_per_image: int = 0,
    limit_images: int = 0,
    visual_dim: int = 2048,
    device: torch.device | str = "cpu",
    use_amp: bool = True,
) -> dict[str, Any]:
    proc = Path(processed_dir)
    gt_by_img: dict[int, set[tuple[int, int, int]]] = defaultdict(set)
    for r in load_jsonl(proc / f"{split}.jsonl"):
        gt_by_img[int(r["image_id"])].add(
            (int(r["subject_id"]), int(r["object_id"]), int(r["predicate_id"]))
        )

    pair_rows: list[dict[str, Any]] = []
    n_imgs = 0
    for item in load_jsonl(proc / f"objects_{split}.jsonl"):
        if limit_images > 0 and n_imgs >= limit_images:
            break
        iid = int(item["image_id"])
        if not (Path(feature_dir) / f"{iid}.pt").is_file():
            continue
        n_imgs += 1
        objs = item.get("objects", [])
        if max_objects_per_image > 0:
            objs = objs[:max_objects_per_image]
        for s in objs:
            for o in objs:
                if int(s["object_id"]) == int(o["object_id"]):
                    continue
                pair_rows.append(
                    {
                        "image_id": iid,
                        "subject_id": int(s["object_id"]),
                        "object_id": int(o["object_id"]),
                        "subject_id_vocab": int(s["object_id_vocab"]),
                        "object_id_vocab": int(o["object_id_vocab"]),
                        "predicate_id": 0,
                        "sb": s["box"],
                        "ob": o["box"],
                    }
                )

    pair_file = proc / f"{split}_all_pairs.jsonl"
    write_jsonl(pair_rows, pair_file)

    ds = SGGPairDataset(
        pair_file, feature_dir=feature_dir, image_index=image_index, visual_dim=visual_dim
    )
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_sgg_pairs,
    )

    dev = torch.device(device)
    amp_enabled = bool(use_amp and dev.type == "cuda")
    model.eval()
    records: list[dict[str, Any]] = []

    for batch in tqdm(loader, desc=f"Evaluate all-pairs ({split})", leave=False):
        v = batch["visual"].to(dev)
        s = batch["spatial"].to(dev)
        sub = batch["subject"].to(dev)
        obj = batch["object"].to(dev)
        with torch.amp.autocast("cuda", enabled=amp_enabled):
            logits = model(v, s, sub, obj)
        probs = torch.softmax(logits.float(), dim=1).detach().cpu().numpy()
        for i in range(len(batch["image_id"])):
            records.append(
                {
                    "image_id": batch["image_id"][i],
                    "subject_id": batch["subject_id"][i],
                    "object_id": batch["object_id"][i],
                    "scores": probs[i].tolist(),
                }
            )

    eval_gt = {iid: gt_by_img[iid] for iid in {r["image_id"] for r in pair_rows} if iid in gt_by_img}
    return score_all_pairs_recall(records, eval_gt)
