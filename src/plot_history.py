import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
p = argparse.ArgumentParser()
p.add_argument('--history', required=True)
p.add_argument('--out', default='training_curves.png')
a = p.parse_args()
h = json.load(open(a.history))
epochs = [x['epoch'] for x in h]
plt.figure()
plt.plot(epochs, [x['train_loss'] for x in h], label='train loss')
plt.plot(epochs, [x['val_loss'] for x in h], label='validation loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.tight_layout()
plt.savefig(a.out, dpi=160)
plt.figure()
plt.plot(epochs, [x['macro_f1'] for x in h], label='Macro-F1')
plt.plot(epochs, [x['macro_recall'] for x in h], label='Macro recall')
plt.xlabel('Epoch')
plt.ylabel('Score')
plt.legend()
plt.tight_layout()
plt.savefig(str(Path(a.out).with_name('validation_scores.png')), dpi=160)
print('Saved plots in', a.out)
