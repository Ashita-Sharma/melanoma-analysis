import torch
from torch.utils.data import Dataset
from PIL import Image
import pandas as pd
import numpy as np

class HAM10000Dataset(Dataset):
    def __init__(self, dataframe, transform=None):
        """
        dataframe: the train or test DataFrame (from train.csv / test.csv)
        transform: image transformations to apply (resize, normalise, augment)
        """
        self.df = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        # PyTorch needs to know how many samples exist
        return len(self.df)

    def __getitem__(self, idx):
        # Load image from path
        img_path = self.df.loc[idx, 'path']
        image = Image.open(img_path).convert('RGB')

        # Get label
        label = self.df.loc[idx, 'label']

        # Apply transformations if any
        if self.transform:
            image = self.transform(image)

        return image, torch.tensor(label, dtype=torch.long)