import argparse
import json
from pathlib import Path
from collections import defaultdict
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from .dataset import VGRelationDataset, collate_relations
from .model import RelationTransformer
from .utils import save_json

def score_recall(records, gt_by_img, ks=(5, 10, 20, 50, 100)):
    by_img = defaultdict(list)
    for r in records:
        by_img[r['image_id']].append(r)
    macro = {f'R@{k}': [] for k in ks}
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
            for pid, score in enumerate(r['scores']):
                if pid == 0:
                    continue
                candidates.append((float(score), r['subject_id'], r['object_id'], pid))
        candidates.sort(key=lambda z: z[0], reverse=True)
        total_gt += len(gt)
        for _, _, pid in gt:
            class_total[pid] += 1
        for k in ks:
            top = {(s, o, p) for _, s, o, p in candidates[:k]}
            hits = top & gt
            macro[f'R@{k}'].append(len(hits) / len(gt))
            micro_hits[k] += len(hits)
            for _, _, pid in hits:
                class_hits[k][pid] += 1
    result = {name: sum(v) / len(v) if v else 0.0 for name, v in macro.items()}
    result.update({f'micro_R@{k}': micro_hits[k] / max(1, total_gt) for k in ks})
    for k in ks:
        per_class = [class_hits[k][pid] / n for pid, n in class_total.items() if n > 0]
        result[f'mR@{k}'] = sum(per_class) / len(per_class) if per_class else 0.0
    result['evaluated_images'] = len([x for x in gt_by_img.values() if x])
    result['ground_truth_triples'] = total_gt
    return result

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--processed', required=True)
    p.add_argument('--image-root', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--max-objects-per-image', type=int, default=0)
    p.add_argument('--limit-images', type=int, default=0)
    p.add_argument('--out', default='all_pairs_predcls.json')
    a = p.parse_args()
    proc = Path(a.processed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ck = torch.load(a.checkpoint, map_location=device, weights_only=False)
    gt_by_img = defaultdict(set)
    with (proc / 'test.jsonl').open(encoding='utf8') as f:
        for line in f:
            r = json.loads(line)
            gt_by_img[r['image_id']].add((r['subject_id'], r['object_id'], r['predicate_id']))
    pair_file = proc / 'test_all_pairs.jsonl'
    pair_count = 0
    processed_images = 0
    with (proc / 'objects_test.jsonl').open(encoding='utf8') as src, pair_file.open('w',
        encoding='utf8') as dst:
        for line in src:
            item = json.loads(line)
            if a.limit_images and processed_images >= a.limit_images:
                break
            processed_images += 1
            objs = item['objects'][:a.max_objects_per_image] if a.max_objects_per_image > 0 else item['objects']
            for i, s in enumerate(objs):
                for j, o in enumerate(objs):
                    if i == j:
                        continue
                    row = {'image_id': item['image_id'],
                        'subject_id': s['object_id'],
                        'object_id': o['object_id'],
                        'subject_id_vocab': s['class_id'],
                        'object_id_vocab': o['class_id'],
                        'predicate_id': 0,
                        'sb': s['bbox'],
                        'ob': o['bbox']}
                    dst.write(json.dumps(row) + '\n')
                    pair_count += 1
    ds = VGRelationDataset(pair_file, a.image_root)
    dl = DataLoader(ds,
        batch_size=a.batch_size,
        shuffle=False,
        num_workers=a.workers,
        collate_fn=collate_relations,
        pin_memory=device.type == 'cuda')
    model = RelationTransformer(ck['num_objects'],
        ck['num_predicates'],
        ck['hidden'],
        ck['heads'],
        ck['layers'],
        ck['dropout'],
        True,
        ck['model_type'] == 'transformer',
        ck.get('ablation',
        'full') != 'no_visual',
        ck.get('ablation',
        'full') != 'no_spatial',
        ck.get('ablation',
        'full') != 'no_semantic').to(device)
    model.load_state_dict(ck['model'])
    model.eval()
    records = []
    with torch.no_grad():
        for b in tqdm(dl, desc='Scoring all ordered pairs'):
            logits = model(b['visual'].to(device),
                b['spatial'].to(device),
                b['subject'].to(device),
                b['object'].to(device))
            probs = torch.softmax(logits, dim=1).cpu().tolist()
            for i, scores in enumerate(probs):
                records.append({'image_id': b['image_id'][i],
                    'subject_id': b['subject_id'][i],
                    'object_id': b['object_id'][i],
                    'scores': scores})
    selected_ids = {r['image_id'] for r in records}
    gt_subset = {iid: gt for iid, gt in gt_by_img.items() if iid in selected_ids}
    result = score_recall(records, gt_subset)
    result.update({'candidate_ordered_pairs': pair_count,
        'images_considered': processed_images,
        'protocol': 'PredCls all ordered pairs from retained ground-truth objects; GT boxes/classes, predicted predicates. Not SGDet.'})
    save_json(result, a.out)
    print(json.dumps(result, indent=2))

if __name__ == '__main__':
    main()
