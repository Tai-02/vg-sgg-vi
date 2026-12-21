from collections import defaultdict
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, recall_score


def classification_metrics(y_true: list[int], y_pred: list[int], num_classes: int) -> dict[str, float]:
    labels = list(range(1, num_classes + 1))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(
            f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
    }


def pair_conditioned_recall(
    records: list[dict[str, Any]], ks: tuple[int, ...] = (5, 10, 20, 50, 100)
) -> dict[str, float]:
    by_img = defaultdict(list)
    for r in records:
        by_img[r["image_id"]].append(r)

    result = {f"R@{k}": [] for k in ks}
    for rows in by_img.values():
        pair_scores = defaultdict(dict)
        gt = set()
        for r in rows:
            pair = (r["subject_id"], r["object_id"])
            gt.add((r["subject_id"], r["object_id"], r["target"]))
            for cls, score in enumerate(r["scores"]):
                if cls == 0:
                    continue
                pair_scores[pair][cls] = max(pair_scores[pair].get(cls, 0.0), float(score))
        candidates = [
            (score, sid, oid, cls)
            for (sid, oid), scores in pair_scores.items()
            for cls, score in scores.items()
        ]
        candidates.sort(reverse=True, key=lambda z: z[0])
        for k in ks:
            pred = {(sid, oid, pid) for _, sid, oid, pid in candidates[:k]}
            result[f"R@{k}"].append(len(pred & gt) / max(1, len(gt)))
    return {k: float(np.mean(v)) if v else 0.0 for k, v in result.items()}


def score_all_pairs_recall(
    records: list[dict[str, Any]],
    gt_by_img: dict[int, set[tuple[int, int, int]]],
    ks: tuple[int, ...] = (5, 10, 20, 50, 100),
) -> dict[str, Any]:
    by_img = defaultdict(list)
    for r in records:
        by_img[r["image_id"]].append(r)

    macro = {f"R@{k}": [] for k in ks}
    micro_hits = {k: 0 for k in ks}
    total_gt = 0
    class_hits = {k: defaultdict(int) for k in ks}
    class_total = defaultdict(int)

    for iid, gt in gt_by_img.items():
        if not gt:
            continue
        rows = by_img.get(iid, [])
        candidates = []
        for r in rows:
            for pid, score in enumerate(r["scores"]):
                if pid == 0:
                    continue
                candidates.append((float(score), r["subject_id"], r["object_id"], pid))
        candidates.sort(key=lambda z: z[0], reverse=True)
        total_gt += len(gt)
        for _, _, pid in gt:
            class_total[pid] += 1
        for k in ks:
            top = {(s, o, p) for _, s, o, p in candidates[:k]}
            hits = top & gt
            macro[f"R@{k}"].append(len(hits) / len(gt))
            micro_hits[k] += len(hits)
            for _, _, pid in hits:
                class_hits[k][pid] += 1

    result: dict[str, Any] = {name: sum(v) / len(v) if v else 0.0 for name, v in macro.items()}
    result.update({f"micro_R@{k}": micro_hits[k] / max(1, total_gt) for k in ks})
    for k in ks:
        per_class = [class_hits[k][pid] / n for pid, n in class_total.items() if n > 0]
        result[f"mR@{k}"] = sum(per_class) / len(per_class) if per_class else 0.0
    result["evaluated_images"] = len([x for x in gt_by_img.values() if x])
    result["ground_truth_triples"] = total_gt
    return result
