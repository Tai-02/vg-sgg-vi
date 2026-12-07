import argparse
import json
import random
from collections import Counter
from pathlib import Path
from tqdm import tqdm
from .utils import read_json_or_zip, find_file, save_json, normalize_label, seed_everything

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-root', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--objects-file', default='objects.json')
    p.add_argument('--relationships-file', default='relationships.json')
    p.add_argument('--max-objects',
        type=int,
        default=0,
        help='0 = không giới hạn số lớp object')
    p.add_argument('--max-predicates',
        type=int,
        default=0,
        help='0 = không giới hạn số lớp predicate')
    p.add_argument('--min-object-freq', type=int, default=1)
    p.add_argument('--min-predicate-freq', type=int, default=1)
    p.add_argument('--seed', type=int, default=42)
    a = p.parse_args()
    seed_everything(a.seed)
    root = Path(a.data_root)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    objects = read_json_or_zip(find_file(root, a.objects_file))
    rels = read_json_or_zip(find_file(root, a.relationships_file))
    obmap = {int(x['image_id']): x.get('objects', []) for x in objects}
    rows = []
    oc = Counter()
    pc = Counter()
    for item in tqdm(rels, desc='Parse relationships'):
        iid = int(item['image_id'])
        lookup = {int(x['object_id']): x for x in obmap.get(iid, [])}
        for r in item.get('relationships', []):
            s = r.get('subject') or {}
            o = r.get('object') or {}
            sid = s.get('object_id')
            oid = o.get('object_id')
            if sid is None or oid is None or sid == oid:
                continue
            so = lookup.get(int(sid), s)
            oo = lookup.get(int(oid), o)
            sn = normalize_label(so.get('name'))
            on = normalize_label(oo.get('name'))
            pn = normalize_label(r.get('predicate'))
            if not sn or not on or (not pn):
                continue
            sb = [so.get('x',
                s.get('x',
                0)),
                so.get('y',
                s.get('y',
                0)),
                so.get('w',
                s.get('w',
                0)),
                so.get('h',
                s.get('h',
                0))]
            ob = [oo.get('x',
                o.get('x',
                0)),
                oo.get('y',
                o.get('y',
                0)),
                oo.get('w',
                o.get('w',
                0)),
                oo.get('h',
                o.get('h',
                0))]
            try:
                vals = [float(v) for v in sb + ob]
            except:
                continue
            if min(vals) < 0 or vals[2] <= 0 or vals[3] <= 0 or (vals[6] <= 0) or (vals[7] <= 0):
                continue
            rows.append({'image_id': iid,
                'subject_id': int(sid),
                'object_id': int(oid),
                'subject': sn,
                'object': on,
                'predicate': pn,
                'sb': vals[:4],
                'ob': vals[4:]})
    ids = sorted(set(obmap.keys()) | {r['image_id'] for r in rows})
    random.shuffle(ids)
    n = len(ids)
    ntr = int(0.8 * n)
    nv = int(0.1 * n)
    splits = {'train': set(ids[:ntr]),
        'val': set(ids[ntr:ntr + nv]),
        'test': set(ids[ntr + nv:])}
    train_rows = [r for r in rows if r['image_id'] in splits['train']]
    for r in train_rows:
        oc[r['subject']] += 1
        oc[r['object']] += 1
        pc[r['predicate']] += 1
    ov = [x for x, n in oc.most_common() if n >= a.min_object_freq]
    pv = [x for x, n in pc.most_common() if n >= a.min_predicate_freq]
    if a.max_objects > 0:
        ov = ov[:a.max_objects]
    if a.max_predicates > 0:
        pv = pv[:a.max_predicates]
    oi = {x: i + 1 for i, x in enumerate(ov)}
    pi = {x: i + 1 for i, x in enumerate(pv)}
    kept = []
    for r in rows:
        if r['subject'] in oi and r['object'] in oi and (r['predicate'] in pi):
            r.update(subject_id_vocab=oi[r['subject']],
                object_id_vocab=oi[r['object']],
                predicate_id=pi[r['predicate']])
            kept.append(r)
    save_json({'objects': {'<unk>': 0,
        **oi},
        'predicates': {'<unk>': 0,
        **pi},
        'object_counts': dict(oc),
        'predicate_counts': dict(pc)},
        out / 'vocab.json')
    for name, subset in splits.items():
        count = 0
        with (out / f'{name}.jsonl').open('w', encoding='utf8') as f:
            for r in kept:
                if r['image_id'] in subset:
                    f.write(json.dumps(r, ensure_ascii=False) + '\n')
                    count += 1
        object_count = 0
        with (out / f'objects_{name}.jsonl').open('w', encoding='utf8') as f:
            for iid in sorted(subset):
                clean = []
                for obj in obmap.get(iid, []):
                    label = normalize_label(obj.get('name'))
                    cid = oi.get(label, 0)
                    try:
                        box = [float(obj.get(k, 0)) for k in ('x', 'y', 'w', 'h')]
                    except:
                        continue
                    if cid == 0 or min(box) < 0 or box[2] <= 0 or (box[3] <= 0):
                        continue
                    clean.append({'object_id': int(obj['object_id']),
                        'class_id': cid,
                        'name': label,
                        'bbox': box})
                f.write(json.dumps({'image_id': iid,
                    'objects': clean},
                    ensure_ascii=False) + '\n')
                object_count += len(clean)
        print(f'{name}: {len(subset)} images, {count} annotated relation rows, {object_count} known-class objects')
    save_json({'images': {k: len(v) for k,
        v in splits.items()},
        'relation_rows': len(kept),
        'object_classes': len(oi),
        'predicate_classes': len(pi)},
        out / 'stats.json')
    print('Finished. Original Visual Genome annotations processed without VG150 class caps or image/sample limits.')
    print('Vocabulary is built from TRAIN only; min frequency defaults to 1. Missing annotations are NOT converted to negatives.')

if __name__ == '__main__':
    main()
