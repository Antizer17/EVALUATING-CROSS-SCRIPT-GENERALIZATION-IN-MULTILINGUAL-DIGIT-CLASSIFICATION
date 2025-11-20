import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# --- Parameters ---
IMG_HEIGHT, IMG_WIDTH = 128, 128
BATCH_SIZE = 32
EPOCHS = 15
SEED = 42

# --- Load BanglaLekha ---
bangla_datagen = ImageDataGenerator(rescale=1.0/255.0)
bangla_gen = bangla_datagen.flow_from_directory(
    r"D:\Sameer\CSE424\BanglaLekha-Isolated\digits_processed",
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    color_mode="grayscale",
    class_mode="sparse",  # integers 0–9
    shuffle=False
)

bangla_images, bangla_labels = [], []
for i in range(len(bangla_gen)):
    imgs, labels = bangla_gen[i]
    bangla_images.append(imgs)
    bangla_labels.append(labels)
bangla_images = np.vstack(bangla_images)
bangla_labels = np.hstack(bangla_labels).astype(int)  # 0–9

# --- Load MNIST ---
from tensorflow.keras.datasets import mnist
(x_train_mnist, y_train_mnist), (x_test_mnist, y_test_mnist) = mnist.load_data()
x_mnist = np.concatenate([x_train_mnist, x_test_mnist], axis=0)
y_mnist = np.concatenate([y_train_mnist, y_test_mnist], axis=0)

# Resize MNIST to match Bangla size
x_mnist_resized = np.array([
    tf.image.resize(img[..., np.newaxis], (IMG_HEIGHT, IMG_WIDTH)).numpy()
    for img in x_mnist
])
x_mnist_resized = x_mnist_resized / 255.0

# Shift MNIST labels to avoid clash with Bangla (Bangla=0–9, MNIST=10–19)
mnist_labels = (y_mnist + 10).astype(int)

# --- Combine datasets ---
X_all = np.concatenate([bangla_images, x_mnist_resized], axis=0)
y_all = np.concatenate([bangla_labels, mnist_labels], axis=0)
y_all = to_categorical(y_all, num_classes=20)  # 20 classes total

print("Final dataset:", X_all.shape, y_all.shape)

# --- Train-test split ---
X_train, X_val, y_train, y_val = train_test_split(
    X_all, y_all,
    test_size=0.2,
    random_state=SEED,
    stratify=y_all
)

# --- CNN Model ---
model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_HEIGHT, IMG_WIDTH, 1)),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),

    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),

    layers.Conv2D(128, (3, 3), activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),

    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.5),

    layers.Dense(20, activation='softmax')  # 20-class output
])

# --- Compile ---
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# --- Train ---
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE
)

# --- Save model ---
model.save(r"D:\Sameer\CSE424\bangla_mnist_cnn.h5")

# --- Plot training history ---
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label="Train Accuracy")
plt.plot(history.history['val_accuracy'], label="Val Accuracy")
plt.legend()
plt.title("Accuracy")

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label="Train Loss")
plt.plot(history.history['val_loss'], label="Val Loss")
plt.legend()
plt.title("Loss")
plt.show()

import pandas as pd
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns

# Create output directory
output_dir = r"D:\Sameer\CSE424"
os.makedirs(output_dir, exist_ok=True)

# --- Function to plot and save confusion matrix ---
def plot_and_save_confusion_matrix(y_true, y_pred, labels, title, filename):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=labels, yticklabels=labels)
    plt.title(title)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, filename))
    plt.close()

# --- Function to calculate per-class accuracy ---
def per_class_accuracy(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    return cm.diagonal() / cm.sum(axis=1)

# Convert one-hot to integer labels
y_val_true = np.argmax(y_val, axis=1)
y_val_pred = np.argmax(model.predict(X_val), axis=1)

# Class labels
labels_all = [f"Bangla_{i}" for i in range(10)] + [f"MNIST_{i}" for i in range(10)]

# --- Overall results ---
overall_acc = per_class_accuracy(y_val_true, y_val_pred)
plot_and_save_confusion_matrix(y_val_true, y_val_pred, labels_all,
                               "Overall Confusion Matrix", "confusion_matrix_overall.png")

# Save overall per-class accuracy
df_overall_acc = pd.DataFrame({
    'Class': labels_all,
    'Accuracy': overall_acc
})
df_overall_acc.to_csv(os.path.join(output_dir, "per_class_accuracy_overall.csv"), index=False)

# --- Bangla-only evaluation ---
bangla_mask = y_val_true < 10
bangla_acc = per_class_accuracy(y_val_true[bangla_mask], y_val_pred[bangla_mask])
plot_and_save_confusion_matrix(y_val_true[bangla_mask], y_val_pred[bangla_mask],
                               [f"Bangla_{i}" for i in range(10)],
                               "Bangla Only Confusion Matrix", "confusion_matrix_bangla.png")
df_bangla_acc = pd.DataFrame({
    'Class': [f"Bangla_{i}" for i in range(10)],
    'Accuracy': bangla_acc
})
df_bangla_acc.to_csv(os.path.join(output_dir, "per_class_accuracy_bangla.csv"), index=False)

# --- MNIST-only evaluation ---
mnist_mask = y_val_true >= 10
mnist_acc = per_class_accuracy(y_val_true[mnist_mask], y_val_pred[mnist_mask])
plot_and_save_confusion_matrix(y_val_true[mnist_mask], y_val_pred[mnist_mask],
                               [f"MNIST_{i}" for i in range(10)],
                               "MNIST Only Confusion Matrix", "confusion_matrix_mnist.png")
df_mnist_acc = pd.DataFrame({
    'Class': [f"MNIST_{i}" for i in range(10)],
    'Accuracy': mnist_acc
})
df_mnist_acc.to_csv(os.path.join(output_dir, "per_class_accuracy_mnist.csv"), index=False)

print(f"✅ Evaluation complete! Results saved to {output_dir}")

