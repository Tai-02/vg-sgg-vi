from collections import defaultdict
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, recall_score

def classification_metrics(y_true, y_pred, num_classes):
    labels = list(range(1, num_classes + 1))
    return {'accuracy': float(accuracy_score(y_true,
        y_pred)),
        'macro_f1': float(f1_score(y_true,
        y_pred,
        labels=labels,
        average='macro',
        zero_division=0)),
        'macro_recall': float(recall_score(y_true,
        y_pred,
        labels=labels,
        average='macro',
        zero_division=0)),
        'confusion_matrix': confusion_matrix(y_true,
        y_pred,
        labels=labels).tolist()}

def pair_conditioned_recall(records, ks=(5, 10, 20, 50, 100)):
    by_img = defaultdict(list)
    for r in records:
        by_img[r['image_id']].append(r)
    result = {f'R@{k}': [] for k in ks}
    for _, rows in by_img.items():
        pair_scores = defaultdict(dict)
        gt = set()
        for r in rows:
            pair = (r['subject_id'], r['object_id'])
            gt.add((r['subject_id'], r['object_id'], r['target']))
            for cls, score in enumerate(r['scores']):
                if cls == 0:
                    continue
                pair_scores[pair][cls] = max(pair_scores[pair].get(cls, 0.0), float(score))
        candidates = []
        for (sid, oid), scores in pair_scores.items():
            for cls, score in scores.items():
                candidates.append((score, sid, oid, cls))
        candidates.sort(reverse=True, key=lambda z: z[0])
        for k in ks:
            pred = {(sid, oid, pid) for _, sid, oid, pid in candidates[:k]}
            result[f'R@{k}'].append(len(pred & gt) / max(1, len(gt)))
    return {k: float(np.mean(v)) if v else 0.0 for k, v in result.items()}
