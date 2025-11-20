# evaluate_model.py
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.datasets import mnist
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import pandas as pd
import matplotlib.pyplot as plt

# -----------------------
# CONFIG
# -----------------------
IMG_HEIGHT, IMG_WIDTH = 128, 128
MODEL_PATH = r"D:\Sameer\CSE424\bangla_mnist_cnn.h5"
BANGLA_DIR = r"D:\Sameer\CSE424\BanglaLekha-Isolated\digits_processed"  # same as training
OUTPUT_DIR = r"D:\Sameer\CSE424"

# -----------------------
# UTILS
# -----------------------
def ensure_dir(d):
    os.makedirs(d, exist_ok=True)

def plot_and_save_confusion_matrix(y_true, y_pred, labels, title, out_png):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(labels))))
    plt.figure(figsize=(max(8, len(labels) * 0.8), max(6, len(labels) * 0.6)))
    # no seaborn required; keep dependencies minimal
    plt.imshow(cm, interpolation='nearest')
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(len(labels))
    plt.xticks(tick_marks, labels, rotation=45, ha='right')
    plt.yticks(tick_marks, labels)
    # annotate cells
    thresh = cm.max() / 2.0 if cm.size > 0 else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            plt.text(j, i, str(val),
                     horizontalalignment="center",
                     color="white" if val > thresh else "black", fontsize=8)
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()
    return cm

def per_class_accuracy_from_cm(cm):
    with np.errstate(divide='ignore', invalid='ignore'):
        acc = np.true_divide(np.diag(cm), cm.sum(axis=1))
    acc = np.nan_to_num(acc, nan=0.0)  # if any class has zero samples
    return acc

def classification_report_to_df(y_true, y_pred, target_names):
    # Use sklearn, convert dict to DataFrame
    report_dict = classification_report(
        y_true, y_pred, target_names=target_names, output_dict=True, zero_division=0
    )
    df = pd.DataFrame(report_dict).transpose()
    # keep a clean order
    cols = ['precision', 'recall', 'f1-score', 'support']
    df = df[cols]
    return df

# -----------------------
# LOAD MODEL
# -----------------------
print("Loading model from:", MODEL_PATH)
model = load_model(MODEL_PATH)

# -----------------------
# LOAD BANGLA
# -----------------------
print("Loading Bangla digits from:", BANGLA_DIR)
bangla_datagen = ImageDataGenerator(rescale=1.0/255.0)
bangla_gen = bangla_datagen.flow_from_directory(
    BANGLA_DIR,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    color_mode="grayscale",
    class_mode="sparse",   # integers 0–9
    shuffle=False
)

bangla_images, bangla_labels = [], []
for i in range(len(bangla_gen)):
    imgs, labels = bangla_gen[i]
    bangla_images.append(imgs)
    bangla_labels.append(labels)
X_bangla = np.vstack(bangla_images)                            # shape: (N_b, 128,128,1)
y_bangla_int = np.hstack(bangla_labels).astype(int)            # 0–9

# -----------------------
# LOAD MNIST & RESIZE
# -----------------------
print("Loading MNIST…")
(x_train_m, y_train_m), (x_test_m, y_test_m) = mnist.load_data()
x_mnist = np.concatenate([x_train_m, x_test_m], axis=0)
y_mnist = np.concatenate([y_train_m, y_test_m], axis=0)

# resize to (128,128,1) and scale 0–1
x_mnist_resized = np.array([
    tf.image.resize(img[..., np.newaxis], (IMG_HEIGHT, IMG_WIDTH)).numpy()
    for img in x_mnist
], dtype=np.float32)
X_mnist = x_mnist_resized / 255.0
y_mnist_int = y_mnist.astype(int)  # 0–9

# -----------------------
# SHIFT MNIST LABELS TO 10–19 FOR COMBINED SPACE
# -----------------------
y_mnist_shifted = y_mnist_int + 10  # 10–19

# -----------------------
# COMBINED (OVERALL) ARRAYS
# -----------------------
X_all = np.concatenate([X_bangla, X_mnist], axis=0)
y_all_int = np.concatenate([y_bangla_int, y_mnist_shifted], axis=0)

# -----------------------
# LABEL NAMES
# -----------------------
labels_bangla = [f"Bangla_{i}" for i in range(10)]
labels_mnist  = [f"MNIST_{i}"  for i in range(10)]
labels_all    = labels_bangla + labels_mnist  # length 20

# -----------------------
# PREDICT HELPERS
# -----------------------
def predict_int_labels(model, X, n_classes):
    probs = model.predict(X, verbose=0)
    # if model outputs 20 classes, argmax directly
    y_pred = np.argmax(probs, axis=1)
    if probs.shape[1] != n_classes:
        raise ValueError(f"Model output classes ({probs.shape[1]}) != expected ({n_classes})")
    return y_pred

# -----------------------
# EVALUATIONS
# -----------------------
ensure_dir(OUTPUT_DIR)

# 1) OVERALL (Bangla + MNIST combined in 20-class space)
print("\n[Overall] Evaluating on combined Bangla+MNIST…")
y_all_pred = predict_int_labels(model, X_all, n_classes=20)
overall_acc = accuracy_score(y_all_int, y_all_pred)
print(f"Overall accuracy: {overall_acc*100:.2f}%")

cm_overall = plot_and_save_confusion_matrix(
    y_all_int, y_all_pred, labels_all,
    title="Overall Confusion Matrix (Bangla + MNIST)",
    out_png=os.path.join(OUTPUT_DIR, "confusion_matrix_overall.png")
)
overall_per_class_acc = per_class_accuracy_from_cm(cm_overall)
pd.DataFrame({"Class": labels_all, "Accuracy": overall_per_class_acc}) \
  .to_csv(os.path.join(OUTPUT_DIR, "per_class_accuracy_overall.csv"), index=False)

report_overall_df = classification_report_to_df(y_all_int, y_all_pred, labels_all)
report_overall_df.to_csv(os.path.join(OUTPUT_DIR, "classification_report_overall.csv"))

# 2) BANGLA ONLY (map predictions in 20-class space down to 0–9 for analysis)
print("\n[Bangla] Evaluating on Bangla only…")
y_bangla_pred20 = predict_int_labels(model, X_bangla, n_classes=20)
# keep only predictions 0–9 (if model predicts MNIST classes for Bangla images, they count as misclass)
y_bangla_pred_clipped = np.clip(y_bangla_pred20, 0, 9)  # predictions >=10 become 9 but still wrong in cm
# Better: remap all predictions >=10 to an invalid digit, but cm needs fixed labels 0–9
# We'll keep argmax across 20 and compute cm over 0–19, then collapse:
# Simpler path: just use 0–9 target_names and treat any >=10 as wrong when compared to y_bangla_int.

# Build cm for Bangla over 10 classes: map pred>=10 to a dummy wrong class by modulo? No.
# We'll directly compute 10-class cm by mapping pred>=10 to -1, then place into 10x10 cm (will count as errors off-diagonal).
pred_bangla_10 = np.where(y_bangla_pred20 < 10, y_bangla_pred20, -1)
# Create 10x10 CM manually
cm_bangla = np.zeros((10,10), dtype=int)
for t, p in zip(y_bangla_int, pred_bangla_10):
    if 0 <= p <= 9:
        cm_bangla[t, p] += 1
    else:
        # count as error outside diagonal; choose to add to column 0 as a sink for "wrong script" predictions
        cm_bangla[t, 0] += 1

# Save Bangla CM plot
plt.figure(figsize=(8,6))
plt.imshow(cm_bangla, interpolation='nearest')
plt.title("Bangla Confusion Matrix")
plt.colorbar()
ticks = np.arange(10)
plt.xticks(ticks, labels_bangla, rotation=45, ha='right')
plt.yticks(ticks, labels_bangla)
thresh_b = cm_bangla.max() / 2.0 if cm_bangla.size > 0 else 0
for i in range(10):
    for j in range(10):
        val = cm_bangla[i, j]
        plt.text(j, i, str(val),
                 horizontalalignment="center",
                 color="white" if val > thresh_b else "black", fontsize=8)
plt.ylabel('True label')
plt.xlabel('Predicted label')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix_bangla.png"), dpi=200)
plt.close()

bangla_per_class_acc = per_class_accuracy_from_cm(cm_bangla)
pd.DataFrame({"Class": labels_bangla, "Accuracy": bangla_per_class_acc}) \
  .to_csv(os.path.join(OUTPUT_DIR, "per_class_accuracy_bangla.csv"), index=False)

# Also export classification report for Bangla (10 classes)
# For the report, use the clipped 0–9 predictions (pred>=10 → mapped to 0 just to keep consistent shape)
y_bangla_pred_for_report = np.where(y_bangla_pred20 < 10, y_bangla_pred20, 0)
report_bangla_df = classification_report_to_df(y_bangla_int, y_bangla_pred_for_report, labels_bangla)
report_bangla_df.to_csv(os.path.join(OUTPUT_DIR, "classification_report_bangla.csv"))

# 3) MNIST ONLY (true labels 10–19; convert to 0–9 for display)
print("\n[MNIST] Evaluating on MNIST only…")
y_mnist_pred20 = predict_int_labels(model, X_mnist, n_classes=20)
# map true 10–19 → 0–9
y_mnist_true_10 = y_mnist_shifted - 10
# map predictions 10–19 → 0–9, predictions 0–9 (Bangla) are wrong; send to column 0 as sink
pred_mnist_10 = np.where(y_mnist_pred20 >= 10, y_mnist_pred20 - 10, -1)

cm_mnist = np.zeros((10,10), dtype=int)
for t, p in zip(y_mnist_true_10, pred_mnist_10):
    if 0 <= p <= 9:
        cm_mnist[t, p] += 1
    else:
        cm_mnist[t, 0] += 1

# Save MNIST CM plot
plt.figure(figsize=(8,6))
plt.imshow(cm_mnist, interpolation='nearest')
plt.title("MNIST Confusion Matrix")
plt.colorbar()
ticks = np.arange(10)
plt.xticks(ticks, labels_mnist, rotation=45, ha='right')
plt.yticks(ticks, labels_mnist)
thresh_m = cm_mnist.max() / 2.0 if cm_mnist.size > 0 else 0
for i in range(10):
    for j in range(10):
        val = cm_mnist[i, j]
        plt.text(j, i, str(val),
                 horizontalalignment="center",
                 color="white" if val > thresh_m else "black", fontsize=8)
plt.ylabel('True label')
plt.xlabel('Predicted label')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix_mnist.png"), dpi=200)
plt.close()

mnist_per_class_acc = per_class_accuracy_from_cm(cm_mnist)
pd.DataFrame({"Class": labels_mnist, "Accuracy": mnist_per_class_acc}) \
  .to_csv(os.path.join(OUTPUT_DIR, "per_class_accuracy_mnist.csv"), index=False)

# Also export classification report for MNIST (10 classes)
y_mnist_pred_for_report = np.where(y_mnist_pred20 >= 10, y_mnist_pred20 - 10, 0)
report_mnist_df = classification_report_to_df(y_mnist_true_10, y_mnist_pred_for_report, labels_mnist)
report_mnist_df.to_csv(os.path.join(OUTPUT_DIR, "classification_report_mnist.csv"))

# -----------------------
# SUMMARY CSV
# -----------------------
summary_rows = [
    {"Scope": "Overall", "Accuracy": overall_acc},
    {"Scope": "Bangla",  "Accuracy": (np.trace(cm_bangla) / cm_bangla.sum()) if cm_bangla.sum() > 0 else 0.0},
    {"Scope": "MNIST",   "Accuracy": (np.trace(cm_mnist)  / cm_mnist.sum())  if cm_mnist.sum()  > 0 else 0.0},
]
pd.DataFrame(summary_rows).to_csv(os.path.join(OUTPUT_DIR, "summary_accuracies.csv"), index=False)

print("\n✅ Evaluation complete! Files saved to:")
print(f" - {os.path.join(OUTPUT_DIR, 'confusion_matrix_overall.png')}")
print(f" - {os.path.join(OUTPUT_DIR, 'confusion_matrix_bangla.png')}")
print(f" - {os.path.join(OUTPUT_DIR, 'confusion_matrix_mnist.png')}")
print(f" - {os.path.join(OUTPUT_DIR, 'per_class_accuracy_overall.csv')}")
print(f" - {os.path.join(OUTPUT_DIR, 'per_class_accuracy_bangla.csv')}")
print(f" - {os.path.join(OUTPUT_DIR, 'per_class_accuracy_mnist.csv')}")
print(f" - {os.path.join(OUTPUT_DIR, 'classification_report_overall.csv')}")
print(f" - {os.path.join(OUTPUT_DIR, 'classification_report_bangla.csv')}")
print(f" - {os.path.join(OUTPUT_DIR, 'classification_report_mnist.csv')}")
print(f" - {os.path.join(OUTPUT_DIR, 'summary_accuracies.csv')}")
