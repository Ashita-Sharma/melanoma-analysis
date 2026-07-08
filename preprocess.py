import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Loading metadata
df = pd.read_csv('HAM10000_metadata.csv')

# Filling missing age with median
df['age'] = df['age'].fillna(df['age'].median())

# Mapping images to their file paths
image_dir_1 = 'HAM10000_images_part_1'
image_dir_2 = 'HAM10000_images_part_2'


# Function to find image path
def find_image_path(image_id):
    for folder in [image_dir_1, image_dir_2]:
        path = os.path.join(folder, image_id + '.jpg')
        if os.path.exists(path):
            return path
    return None

df['path'] = df['image_id'].apply(find_image_path)

# Checking for any missing images
missing = df['path'].isnull().sum()
print(f"Images not found: {missing}")

# Label Encoder
le = LabelEncoder()
df['label'] = le.fit_transform(df['dx'])

print("Class encoding:")
for i, cls in enumerate(le.classes_):
    print(f"  {i}: {cls}")

# Stratified train test split
train_df, test_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df['label']   # preserves class ratios
)

print(f"\nTrain size: {len(train_df)}")
print(f"Test size:  {len(test_df)}")
print("\nTrain class distribution:")
print(train_df['dx'].value_counts())

# Saving splits for future use
train_df.to_csv('train.csv', index=False)
test_df.to_csv('test.csv', index=False)

print("\nSaved train.csv and test.csv")


# Computing class weights for weighted loss
class_counts = train_df['label'].value_counts().sort_index()
total = len(train_df)
# Softer weighting, square root dampens extreme imbalance
class_weights = np.sqrt(total / (len(class_counts) * class_counts))
class_weights = class_weights / class_weights.sum()

print("\nClass weights (higher = rarer class gets more attention):")
for i, (cls, w) in enumerate(zip(le.classes_, class_weights)):
    print(f"  {cls}: {w:.4f}")

# Saving weights for use in training
np.save('class_weights.npy', class_weights.values)
print("\nSaved class_weights.npy")