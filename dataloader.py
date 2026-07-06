import torch
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import pandas as pd
from dataset import HAM10000Dataset

# Image dimensions (based on original lenet algorithm)
IMG_SIZE = 32


# Training: resize + augmentation + normalise
train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2,
                           saturation=0.2, hue=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# Test: only resize + normalise (no augmentation on test data)
test_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

def get_dataloaders(train_df, test_df, batch_size=32):
    train_dataset = HAM10000Dataset(train_df, transform=train_transform)
    test_dataset  = HAM10000Dataset(test_df,  transform=test_transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,       # parallel image loading
        pin_memory=True      # faster GPU transfer
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,       # never shuffle test data
        num_workers=2,
        pin_memory=True
    )

    return train_loader, test_loader


# Sanity check
if __name__ == '__main__':
    train_df = pd.read_csv('train.csv')
    test_df  = pd.read_csv('test.csv')

    train_loader, test_loader = get_dataloaders(train_df, test_df)

    # Check one batch
    images, labels = next(iter(train_loader))
    print(f"Batch image shape: {images.shape}")
    print(f"Batch label shape: {labels.shape}")
    print(f"Image min: {images.min():.3f}, max: {images.max():.3f}")
    print(f"Labels in batch: {labels.unique()}")
    print("Dataloader working correctly!")