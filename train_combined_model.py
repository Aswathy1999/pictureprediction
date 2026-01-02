# train_combined_model.py

import numpy as np
import os
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv2D, Flatten, MaxPooling2D
from tensorflow.keras.utils import to_categorical

# Load MNIST digit data
(x_digit, y_digit), (x_test_digit, y_test_digit) = mnist.load_data()
x_digit = np.concatenate((x_digit, x_test_digit))
y_digit = np.concatenate((y_digit, y_test_digit))

# Load QuickDraw fruit data (preprocessed)
fruit_data = np.load('data/quickdraw_fruits.npz')
x_fruit = fruit_data['images']
y_fruit = fruit_data['labels']

# Combine
x = np.concatenate((x_digit, x_fruit))
y_digit = y_digit.flatten().astype('int32')
y_fruit = y_fruit.flatten().astype('int32')
y = np.concatenate((y_digit, y_fruit))



# Normalize and reshape
x = x.reshape(-1, 28, 28, 1) / 255.0
y = to_categorical(y, num_classes=15)

# Train model
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),
    MaxPooling2D(),
    Flatten(),
    Dense(128, activation='relu'),
    Dense(15, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.fit(x, y, epochs=5, batch_size=128, validation_split=0.1)

# Save model
os.makedirs("models", exist_ok=True)
model.save("models/digit_fruit_model.h5")
print("Model saved successfully!")
