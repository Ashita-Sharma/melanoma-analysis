import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Loading metadata
df = pd.read_csv('HAM10000_metadata.csv')

# Basic info about dataset
print("Shape:", df.shape)
print("\nColumns:", df.columns.tolist())
print("\nFirst few rows:")
print(df.head())

# Class distribution
print("\nClass counts:")
print(df['dx'].value_counts())

print("\nClass percentages:")
print(df['dx'].value_counts(normalize=True).round(3) * 100)

# Missing values (if any)
print("\nMissing values:")
print(df.isnull().sum())

# Plotting class distribution
plt.figure(figsize=(10, 5))
sns.countplot(data=df, x='dx',
              order=df['dx'].value_counts().index)
plt.title('Class Distribution in HAM10000')
plt.xlabel('Diagnosis')
plt.ylabel('Count')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('class_distribution.png')
plt.show()