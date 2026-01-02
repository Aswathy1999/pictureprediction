# prepare_quickdraw_fruits.py

import numpy as np
import os
import urllib.request

# Fruits to download
fruit_classes = {
    'apple': 10,
    'banana': 11,
    'grapes': 12,
    'pineapple': 13,
    'strawberry': 14
}

X = []
Y = []

# Make folder to store raw downloads
os.makedirs('quickdraw_npy', exist_ok=True)

def download_class(class_name):
    url = f'https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/{class_name}.npy'
    file_path = f'quickdraw_npy/{class_name}.npy'
    if not os.path.exists(file_path):
        print(f"Downloading {class_name}...")
        urllib.request.urlretrieve(url, file_path)
    return np.load(file_path)

# Load and label data
for fruit, label in fruit_classes.items():
    data = download_class(fruit)
    data = data[:5000]  # Take 5000 samples
    X.append(data)
    Y.append(np.full((data.shape[0],), label))

# Final dataset
X = np.array(X).reshape(-1, 28, 28)
Y = np.array(Y)

# Save to .npz
os.makedirs("data", exist_ok=True)
np.savez_compressed("data/quickdraw_fruits.npz", images=X, labels=Y)
print("✅ quickdraw_fruits.npz created successfully!")
