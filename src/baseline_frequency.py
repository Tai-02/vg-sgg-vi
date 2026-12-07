import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from .metrics import classification_metrics, pair_conditioned_recall

def load(path):
    with open(path, encoding='utf8') as f:
        return [json.loads(x) for x in f if x.strip()]

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--processed', required=True)
    p.add_argument('--out', default='b0_frequency.json')
    a = p.parse_args()
    root = Path(a.processed)
    tr = load(root / 'train.jsonl')
    te = load(root / 'test.jsonl')
    pair = defaultdict(Counter)
    glob = Counter()
    ncls = max((r['predicate_id'] for r in tr))
    for r in tr:
        pair[r['subject'], r['object']][r['predicate_id']] += 1
        glob[r['predicate_id']] += 1
    y = []
    pred = []
    records = []
    for r in te:
        counts = pair.get((r['subject'], r['object']), glob)
        total = sum(counts.values()) + ncls
        scores = [0.0] * (ncls + 1)
        for c in range(1, ncls + 1):
            scores[c] = (counts[c] + 1) / total
        y.append(r['predicate_id'])
        pred.append(max(range(1, ncls + 1), key=lambda c: scores[c]))
        records.append({'image_id': r['image_id'],
            'subject_id': r['subject_id'],
            'object_id': r['object_id'],
            'target': r['predicate_id'],
            'scores': scores})
    result = {'accuracy': float(np.mean(np.array(y) == np.array(pred))),
        'macro_f1': classification_metrics(y,
        pred,
        ncls)['macro_f1'],
        **pair_conditioned_recall(records),
        'note': 'Pair-conditioned annotated-pair Recall@K; not canonical all-pairs SGG Recall.'}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(result, indent=2), encoding='utf8')
    print(json.dumps(result, indent=2))

if __name__ == '__main__':
    main()
