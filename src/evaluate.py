import argparse
import json
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from .dataset import VGRelationDataset, collate_relations
from .model import RelationTransformer
from .metrics import classification_metrics, pair_conditioned_recall
from .train import run_epoch

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--processed', required=True)
    p.add_argument('--image-root', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--out', default='evaluation.json')
    a = p.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ck = torch.load(a.checkpoint, map_location=device, weights_only=False)
    ds = VGRelationDataset(Path(a.processed) / 'test.jsonl', a.image_root, limit=a.limit)
    dl = DataLoader(ds,
        batch_size=a.batch_size,
        shuffle=False,
        num_workers=a.workers,
        collate_fn=collate_relations)
    m = RelationTransformer(ck['num_objects'],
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
    m.load_state_dict(ck['model'])
    loss, y, pred, records = run_epoch(m, dl, None, torch.nn.CrossEntropyLoss(), device, False)
    result = {'test_loss': loss,
        **classification_metrics(y,
        pred,
        ck['num_predicates']),
        **pair_conditioned_recall(records),
        'metric_note': 'R@K here is pair-conditioned on annotated GT subject-object pairs, not canonical all-pairs SGDet Recall@K.'}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(result, indent=2), encoding='utf8')
    print(json.dumps(result, indent=2))

if __name__ == '__main__':
    main()
