import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix

from lenet5 import LeNet5
from dataloader import get_dataloaders, test_transform
from dataset import HAM10000Dataset

# ── Configuration ──────────────────────────────────────────────────
DEVICE      = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
NUM_CLASSES = 7
BATCH_SIZE  = 16
CLASS_NAMES = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']

# ── Load data ──────────────────────────────────────────────────────
train_df = pd.read_csv('train.csv')
test_df  = pd.read_csv('test.csv')

_, test_loader = get_dataloaders(train_df, test_df, batch_size=BATCH_SIZE)

def evaluate_model(checkpoint_path, tier_label):
    model = LeNet5(num_classes=NUM_CLASSES).to(DEVICE)
    model.load_state_dict(torch.load(checkpoint_path,
                                     map_location=DEVICE))
    model.eval()

    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(DEVICE)
            outputs = model(images)
            _, predicted = outputs.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())

    # Classification report
    print(f"\n{'='*55}")
    print(f"Per-class metrics — {tier_label}")
    print(f"{'='*55}")
    print(classification_report(all_labels, all_preds,
                                target_names=CLASS_NAMES))

    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d',
                xticklabels=CLASS_NAMES,
                yticklabels=CLASS_NAMES,
                cmap='Blues')
    plt.title(f'LeNet-5 Confusion Matrix ({tier_label})')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(f'confusion_matrix_{tier_label}.png', dpi=150)
    plt.close()
    print(f"Saved confusion_matrix_{tier_label}.png")

    return all_preds, all_labels


if __name__ == '__main__':
    # Evaluate 100% tier (seed 0) — full data baseline
    evaluate_model('model_tier100_seed0.pth', '100pct')

    # Evaluate 1% tier (seed 0) — extreme low data
    evaluate_model('model_tier1_seed0.pth', '1pct')

    # Also calculate std across seeds for results table
    import json
    with open('training_results.json', 'r') as f:
        results = json.load(f)

    DATA_TIERS  = [1.0, 0.5, 0.25, 0.1, 0.05, 0.01]
    TIER_LABELS = ['100%', '50%', '25%', '10%', '5%', '1%']

    print(f"\n{'='*65}")
    print(f"{'Tier':<8} {'Mean':>10} {'Std':>8}")
    print(f"{'='*65}")
    for tier, label in zip(DATA_TIERS, TIER_LABELS):
        accs = [run['test_acc'][-1]
                for run in results[str(tier)]]
        mean = np.mean(accs) * 100
        std  = np.std(accs) * 100
        print(f"{label:<8} {mean:>9.2f}% {std:>7.2f}%")
    print(f"{'='*65}")