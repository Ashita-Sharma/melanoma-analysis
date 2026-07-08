import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import json
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import StratifiedShuffleSplit
from lenet5 import LeNet5
from dataloader import get_dataloaders, train_transform
from dataset import HAM10000Dataset

# Basic configurations
DEVICE      = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
NUM_CLASSES = 7
NUM_EPOCHS  = 50
BATCH_SIZE  = 32
LR          = 0.001
NUM_SEEDS   = 3   # repeat each tier 3 times for reliability
DATA_TIERS  = [1.0, 0.5, 0.25, 0.1, 0.05, 0.01]

print(f"Training on: {DEVICE}")

# Loading Data
train_df = pd.read_csv('train.csv')
test_df  = pd.read_csv('test.csv')
class_weights = np.load('class_weights.npy')

# Fixed test loader — never changes across experiments
_, test_loader = get_dataloaders(train_df, test_df, batch_size=BATCH_SIZE)


def get_subset(train_df, fraction, seed):
    """
    Returns a stratified subset of train_df at the given fraction.
    e.g. fraction=0.1 returns 10% of training data,
    preserving class ratios.
    """
    if fraction == 1.0:
        return train_df

    sss = StratifiedShuffleSplit(
        n_splits=1,
        test_size=(1 - fraction),
        random_state=seed
    )
    idx, _ = next(sss.split(train_df, train_df['label']))
    return train_df.iloc[idx].reset_index(drop=True)


def train_one_experiment(train_subset_df, seed):
    """
    Trains LeNet-5 on train_subset_df for NUM_EPOCHS.
    Returns history dict with train/val loss and accuracy per epoch.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    best_test_acc = 0.0
    patience = 10
    patience_counter = 0

    # Build loader for this subset
    actual_batch = min(BATCH_SIZE, len(train_subset_df))
    dataset = HAM10000Dataset(train_subset_df, transform=train_transform)
    loader = DataLoader(dataset, batch_size=actual_batch,
                        shuffle=True, num_workers=2, pin_memory=True)

    # Model, loss, optimiser
    model     = LeNet5(num_classes=NUM_CLASSES).to(DEVICE)
    criterion  = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    history = {'train_loss': [], 'train_acc': [],
               'test_loss':  [], 'test_acc':  []}

    for epoch in range(NUM_EPOCHS):
        # Training phase
        model.train()
        total_loss, correct, total = 0, 0, 0

        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(images)
            loss    = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total   += labels.size(0)

        train_loss = total_loss / len(loader)
        train_acc  = correct / total

        # Evaluation Phase
        model.eval()
        test_loss, test_correct, test_total = 0, 0, 0

        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs = model(images)
                loss    = criterion(outputs, labels)

                test_loss    += loss.item()
                _, predicted  = outputs.max(1)
                test_correct += predicted.eq(labels).sum().item()
                test_total   += labels.size(0)

        test_loss_avg = test_loss / len(test_loader)
        test_acc      = test_correct / test_total

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['test_loss'].append(test_loss_avg)
        history['test_acc'].append(test_acc)
        # Early stopping
        if test_acc > best_test_acc:
            best_test_acc = test_acc
            patience_counter = 0
            # Save best model weights
            best_model_state = {k: v.clone()
                                for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"  Early stopping at epoch {epoch + 1}")
                model.load_state_dict(best_model_state)
                break
        # Print progress every 10 epochs
        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1}/{NUM_EPOCHS} | "
                  f"Train Loss: {train_loss:.4f} | "
                  f"Train Acc: {train_acc:.4f} | "
                  f"Test Acc: {test_acc:.4f}")

    return model, history


if __name__ == '__main__':
    # Main experiment loop
    all_results = {}

    for tier in DATA_TIERS:
        tier_key = str(tier)
        all_results[tier_key] = []
        print(f"\n{'='*55}")
        print(f"DATA TIER: {int(tier*100)}% "
              f"({int(len(train_df)*tier)} training samples)")
        print(f"{'='*55}")

        for seed in range(NUM_SEEDS):
            print(f"\n  Seed {seed+1}/{NUM_SEEDS}")

            subset_df = get_subset(train_df, tier, seed)
            model, history = train_one_experiment(subset_df, seed)

            ckpt_path = f'model_tier{int(tier*100)}_seed{seed}.pth'
            torch.save(model.state_dict(), ckpt_path)

            all_results[tier_key].append(history)

            final_test_acc = history['test_acc'][-1]
            print(f"  Final test accuracy: {final_test_acc:.4f}")

    # Save all results
    with open('training_results.json', 'w') as f:
        json.dump(all_results, f)

    print("\nAll experiments complete!")
    print("Results saved to training_results.json")