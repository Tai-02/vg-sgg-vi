import argparse
import json
import math
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from .dataset import VGRelationDataset, collate_relations
from .model import RelationTransformer
from .metrics import classification_metrics, pair_conditioned_recall
from .utils import seed_everything, save_json

def run_epoch(model, loader, optimizer, criterion, device, train=True):
    model.train(train)
    losses = []
    ys = []
    ps = []
    records = []
    for batch in tqdm(loader, leave=False):
        v = batch['visual'].to(device)
        s = batch['spatial'].to(device)
        sub = batch['subject'].to(device)
        obj = batch['object'].to(device)
        y = batch['target'].to(device)
        with torch.set_grad_enabled(train):
            logits = model(v, s, sub, obj)
            loss = criterion(logits, y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
        losses.append(float(loss.detach().cpu()))
        pred = logits.argmax(1)
        ys.extend(y.cpu().tolist())
        ps.extend(pred.cpu().tolist())
        probs = torch.softmax(logits, dim=1).detach().cpu().numpy()
        for i in range(len(y)):
            records.append({'image_id': batch['image_id'][i],
                'subject_id': batch['subject_id'][i],
                'object_id': batch['object_id'][i],
                'target': int(y[i]),
                'scores': probs[i].tolist()})
    return (float(np.mean(losses)), ys, ps, records)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--processed', required=True)
    p.add_argument('--image-root', required=True)
    p.add_argument('--out', default='checkpoints')
    p.add_argument('--epochs', type=int, default=12)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--lr', type=float, default=0.0003)
    p.add_argument('--weight-decay', type=float, default=0.0001)
    p.add_argument('--hidden', type=int, default=256)
    p.add_argument('--heads', type=int, default=4)
    p.add_argument('--layers', type=int, default=2)
    p.add_argument('--dropout', type=float, default=0.2)
    p.add_argument('--model-type', choices=['mlp', 'transformer'], default='transformer')
    p.add_argument('--ablation',
        choices=['full',
        'no_visual',
        'no_spatial',
        'no_semantic'],
        default='full')
    p.add_argument('--unfreeze-backbone', action='store_true')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--limit-train', type=int, default=0)
    p.add_argument('--limit-val', type=int, default=0)
    a = p.parse_args()
    seed_everything(a.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Device:', device)
    proc = Path(a.processed)
    vocab = json.load(open(proc / 'vocab.json', encoding='utf8'))
    nobj = len(vocab['objects']) - 1
    npred = len(vocab['predicates']) - 1
    tr = VGRelationDataset(proc / 'train.jsonl', a.image_root, limit=a.limit_train)
    va = VGRelationDataset(proc / 'val.jsonl', a.image_root, limit=a.limit_val)
    tl = DataLoader(tr,
        batch_size=a.batch_size,
        shuffle=True,
        num_workers=a.workers,
        collate_fn=collate_relations,
        pin_memory=device.type == 'cuda')
    vl = DataLoader(va,
        batch_size=a.batch_size,
        shuffle=False,
        num_workers=a.workers,
        collate_fn=collate_relations,
        pin_memory=device.type == 'cuda')
    model = RelationTransformer(nobj,
        npred,
        a.hidden,
        a.heads,
        a.layers,
        a.dropout,
        not a.unfreeze_backbone,
        a.model_type == 'transformer',
        a.ablation != 'no_visual',
        a.ablation != 'no_spatial',
        a.ablation != 'no_semantic').to(device)
    counts = np.bincount([r['predicate_id'] for r in tr.rows], minlength=npred + 1)[1:]
    weights = np.ones(npred + 1, dtype=np.float32)
    weights[1:] = np.power(np.maximum(counts, 1).sum() / np.maximum(counts, 1), 0.5)
    weights[1:] /= weights[1:].mean()
    criterion = torch.nn.CrossEntropyLoss(weight=torch.tensor(weights,
        dtype=torch.float32,
        device=device))
    optimizer = torch.optim.AdamW([x for x in model.parameters() if x.requires_grad],
        lr=a.lr,
        weight_decay=a.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,
        mode='max',
        factor=0.5,
        patience=2)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    best = -1
    history = []
    for epoch in range(1, a.epochs + 1):
        tloss, _, _, _ = run_epoch(model, tl, optimizer, criterion, device, True)
        vloss, ys, ps, records = run_epoch(model, vl, None, criterion, device, False)
        cls = classification_metrics(ys, ps, npred)
        rec = pair_conditioned_recall(records)
        score = cls['macro_f1']
        scheduler.step(score)
        row = {'epoch': epoch,
            'train_loss': tloss,
            'val_loss': vloss,
            **{k: v for k,
            v in cls.items() if k != 'confusion_matrix'},
            **rec,
            'lr': optimizer.param_groups[0]['lr']}
        history.append(row)
        print(json.dumps(row, ensure_ascii=False))
        if score > best:
            best = score
            torch.save({'model': model.state_dict(),
                'num_objects': nobj,
                'num_predicates': npred,
                'hidden': a.hidden,
                'heads': a.heads,
                'layers': a.layers,
                'dropout': a.dropout,
                'model_type': a.model_type,
                'ablation': a.ablation,
                'vocab': vocab,
                'epoch': epoch,
                'val_macro_f1': best},
                out / 'best_model.pth')
            save_json(cls, out / 'best_val_classification.json')
    save_json(history, out / 'history.json')
    print('Best validation macro-F1:', best)
    print('Checkpoint:', out / 'best_model.pth')

if __name__ == '__main__':
    main()
