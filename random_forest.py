import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

import numpy as np
import pandas as pd
import json
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import accuracy_score, classification_report
import torchvision.transforms as transforms

# Configurations
IMG_SIZE   = 32
NUM_SEEDS  = 3
DATA_TIERS = [1.0, 0.5, 0.25, 0.1, 0.05, 0.01]

# ── Transform (same as LeNet-5 test transform — no augmentation) ───
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

def load_images_as_features(df):
    """
    Loads images and flattens to 1D vectors.
    32x32x3 = 3072 features per image.
    """
    features, labels = [], []
    total = len(df)

    for i, (_, row) in enumerate(df.iterrows()):
        if i % 500 == 0:
            print(f"    Loading image {i}/{total}...")
        img = Image.open(row['path']).convert('RGB')
        img = transform(img)
        img = img.numpy().flatten()
        features.append(img)
        labels.append(row['label'])

    return np.array(features), np.array(labels)


def get_subset(train_df, fraction, seed):
    if fraction == 1.0:
        return train_df
    sss = StratifiedShuffleSplit(
        n_splits=1,
        test_size=(1 - fraction),
        random_state=seed
    )
    idx, _ = next(sss.split(train_df, train_df['label']))
    return train_df.iloc[idx].reset_index(drop=True)


if __name__ == '__main__':
    # Loading data
    train_df = pd.read_csv('train.csv')
    test_df  = pd.read_csv('test.csv')

    # Loading test features once, reused across experiments
    print("Loading test set features (2003 images)...")
    X_test, y_test = load_images_as_features(test_df)
    print(f"Test set loaded: {X_test.shape}\n")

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
            np.random.seed(seed)

            # Get stratified subset
            subset_df = get_subset(train_df, tier, seed)
            print(f"  Loading {len(subset_df)} training images...")
            X_train, y_train = load_images_as_features(subset_df)

            # Train Random Forest
            print(f"  Training Random Forest (100 trees)...")
            rf = RandomForestClassifier(
                n_estimators=100,
                max_depth=None,
                random_state=seed,
                n_jobs=-1,
                class_weight='balanced'  # handles imbalance natively
            )
            rf.fit(X_train, y_train)

            # Evaluate
            y_pred   = rf.predict(X_test)
            test_acc = accuracy_score(y_test, y_pred)
            print(f"  Test accuracy: {test_acc:.4f}")

            # Save per-class report for 100% tier seed 0
            if tier == 1.0 and seed == 0:
                report = classification_report(
                    y_test, y_pred,
                    target_names=['akiec','bcc','bkl',
                                  'df','mel','nv','vasc']
                )
                print("\n  Per-class report (full data):")
                print(report)
                with open('rf_classification_report.txt', 'w') as f:
                    f.write(report)

            all_results[tier_key].append({'test_acc': test_acc})

    # Saving results
    with open('rf_results.json', 'w') as f:
        json.dump(all_results, f)

    print("\n" + "="*55)
    print("Random Forest experiments complete!")
    print("Results saved to rf_results.json")
    print("="*55)

