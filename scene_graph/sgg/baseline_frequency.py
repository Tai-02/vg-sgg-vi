from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .metrics import classification_metrics, pair_conditioned_recall
from .utils import load_json, load_jsonl


def run_frequency_baseline(processed_dir: str | Path, split: str = "test") -> dict[str, Any]:
    proc = Path(processed_dir)
    vocab = load_json(proc / "vocab.json")
    npred = len(vocab["predicates"]) - 1

    pair_counts: dict[tuple[int, int], Counter[int]] = defaultdict(Counter)
    global_counts: Counter[int] = Counter()

    for r in load_jsonl(proc / "train.jsonl"):
        s = int(r["subject_id_vocab"])
        o = int(r["object_id_vocab"])
        p = int(r["predicate_id"])
        pair_counts[(s, o)][p] += 1
        global_counts[p] += 1

    global_total = max(1, sum(global_counts.values()))
    global_dist = [0.0] * (npred + 1)
    for k, v in global_counts.items():
        global_dist[k] = v / global_total

    ys: list[int] = []
    ps: list[int] = []
    records: list[dict[str, Any]] = []

    for r in load_jsonl(proc / f"{split}.jsonl"):
        s = int(r["subject_id_vocab"])
        o = int(r["object_id_vocab"])
        y = int(r["predicate_id"])
        counts = pair_counts.get((s, o))
        if counts:
            total = sum(counts.values())
            dist = [0.0] * (npred + 1)
            for k, v in counts.items():
                dist[k] = v / total
            pred = counts.most_common(1)[0][0]
        else:
            dist = global_dist
            pred = global_counts.most_common(1)[0][0] if global_counts else 1
        ys.append(y)
        ps.append(pred)
        records.append(
            {
                "image_id": r["image_id"],
                "subject_id": r["subject_id"],
                "object_id": r["object_id"],
                "target": y,
                "scores": dist,
            }
        )

    cls = classification_metrics(ys, ps, npred)
    rec = pair_conditioned_recall(records)
    return {**cls, **rec}
