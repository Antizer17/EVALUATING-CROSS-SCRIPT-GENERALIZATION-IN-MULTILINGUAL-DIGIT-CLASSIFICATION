import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.datasets import mnist
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import matplotlib.pyplot as plt
import pandas as pd

# -----------------------
# CONFIG
# -----------------------
IMG_HEIGHT, IMG_WIDTH = 128, 128
BATCH_SIZE = 32
EPOCHS = 15
SEED = 42

BANGLA_DIR = r"D:\Sameer\CSE424\BanglaLekha-Isolated\digits_processed"
OUT_DIR = r"D:\Sameer\CSE424\Results\cross_script"
os.makedirs(OUT_DIR, exist_ok=True)

# -----------------------
# UTILITIES
# -----------------------
def set_seed(seed=SEED):
    np.random.seed(seed)
    tf.random.set_seed(seed)

def build_cnn(input_shape=(IMG_HEIGHT, IMG_WIDTH, 1), num_classes=10):
    model = models.Sequential([
        layers.Conv2D(32, (3,3), activation='relu', input_shape=input_shape),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2,2)),
        layers.Dropout(0.25),

        layers.Conv2D(64, (3,3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2,2)),
        layers.Dropout(0.25),

        layers.Conv2D(128, (3,3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2,2)),
        layers.Dropout(0.25),

        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),

        layers.Dense(num_classes, activation='softmax')
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

def load_bangla():
    datagen = ImageDataGenerator(rescale=1.0/255.0)
    gen = datagen.flow_from_directory(
        BANGLA_DIR,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        color_mode="grayscale",
        class_mode="sparse",  # labels 0–9 from folder names
        shuffle=False
    )
    images, labels = [], []
    for i in range(len(gen)):
        x, y = gen[i]
        images.append(x)
        labels.append(y)
    X = np.vstack(images)                       # (N, 128, 128, 1)
    y = np.hstack(labels).astype(int)           # (N,)
    return X, y

def load_mnist_resized():
    (xtr, ytr), (xte, yte) = mnist.load_data()
    x = np.concatenate([xtr, xte], axis=0)
    y = np.concatenate([ytr, yte], axis=0).astype(int)
    # resize to 128x128x1 and scale to [0,1]
    x_res = np.array([
        tf.image.resize(img[..., np.newaxis], (IMG_HEIGHT, IMG_WIDTH)).numpy()
        for img in x
    ], dtype=np.float32)
    X = x_res / 255.0
    return X, y

def plot_and_save_cm(y_true, y_pred, labels, title, path_png):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(labels))))
    plt.figure(figsize=(max(8, len(labels)*0.8), max(6, len(labels)*0.6)))
    plt.imshow(cm, interpolation='nearest')
    plt.title(title)
    plt.colorbar()
    ticks = np.arange(len(labels))
    plt.xticks(ticks, labels, rotation=45, ha='right')
    plt.yticks(ticks, labels)
    thresh = cm.max()/2.0 if cm.size>0 else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            v = cm[i, j]
            plt.text(j, i, str(v),
                     ha="center",
                     color="white" if v > thresh else "black",
                     fontsize=8)
    plt.ylabel('True')
    plt.xlabel('Predicted')
    plt.tight_layout()
    plt.savefig(path_png, dpi=200)
    plt.close()
    return cm

def per_class_acc_from_cm(cm):
    with np.errstate(divide='ignore', invalid='ignore'):
        acc = np.true_divide(np.diag(cm), cm.sum(axis=1))
    return np.nan_to_num(acc, nan=0.0)

def save_metrics(prefix, y_true, y_pred, labels):
    # confusion matrix
    cm = plot_and_save_cm(
        y_true, y_pred, labels,
        title=f"{prefix} - Confusion Matrix",
        path_png=os.path.join(OUT_DIR, f"{prefix}_confusion_matrix.png")
    )
    # per-class accuracy
    pca = per_class_acc_from_cm(cm)
    pd.DataFrame({"Class": labels, "Accuracy": pca}).to_csv(
        os.path.join(OUT_DIR, f"{prefix}_per_class_accuracy.csv"), index=False
    )
    # classification report
    report = classification_report(
        y_true, y_pred, target_names=labels, output_dict=True, zero_division=0
    )
    pd.DataFrame(report).transpose().to_csv(
        os.path.join(OUT_DIR, f"{prefix}_classification_report.csv")
    )
    # overall accuracy
    acc = accuracy_score(y_true, y_pred)
    return acc

def train_one(name, X, y):
    set_seed()
    # stratified split
    Xtr, Xval, ytr, yval = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )
    model = build_cnn()
    ckpt_path = os.path.join(OUT_DIR, f"{name}_best.keras")
    callbacks = [
        EarlyStopping(monitor='val_accuracy', patience=3, restore_best_weights=True),
        ModelCheckpoint(ckpt_path, monitor='val_accuracy', save_best_only=True)
    ]
    hist = model.fit(
        Xtr, ytr,
        validation_data=(Xval, yval),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=1
    )
    # also save a final copy
    final_path = os.path.join(OUT_DIR, f"{name}_final.keras")
    model.save(final_path)
    return model, {"ckpt": ckpt_path, "final": final_path}

# -----------------------
# MAIN RUNS
# -----------------------
if __name__ == "__main__":
    # Label names (0–9)
    labels10 = [str(i) for i in range(10)]

    print("Loading Bangla…")
    X_bangla, y_bangla = load_bangla()
    print("Loading MNIST…")
    X_mnist, y_mnist = load_mnist_resized()

    # -------- Run A: Train on Bangla-only --------
    print("\n=== Training on Bangla-only ===")
    model_b, paths_b = train_one("trainBangla", X_bangla, y_bangla)

    # In-script: Bangla → Bangla (use same distribution as training split's val)
    print("\nEvaluating Bangla-trained model:")
    # For clean separation, re-create the same split for eval tables
    Xtr_b, Xval_b, ytr_b, yval_b = train_test_split(
        X_bangla, y_bangla, test_size=0.2, random_state=SEED, stratify=y_bangla
    )
    y_pred_b_on_b = np.argmax(model_b.predict(Xval_b, verbose=0), axis=1)
    acc_b_on_b = save_metrics("BanglaTrain_BanglaTest", yval_b, y_pred_b_on_b, labels10)

    # Cross-script: Bangla → MNIST
    y_pred_b_on_m = np.argmax(model_b.predict(X_mnist, verbose=0), axis=1)
    acc_b_on_m = save_metrics("BanglaTrain_MNISTTest", y_mnist, y_pred_b_on_m, labels10)

    # -------- Run B: Train on MNIST-only --------
    print("\n=== Training on MNIST-only ===")
    model_m, paths_m = train_one("trainMNIST", X_mnist, y_mnist)

    # In-script: MNIST → MNIST
    Xtr_m, Xval_m, ytr_m, yval_m = train_test_split(
        X_mnist, y_mnist, test_size=0.2, random_state=SEED, stratify=y_mnist
    )
    y_pred_m_on_m = np.argmax(model_m.predict(Xval_m, verbose=0), axis=1)
    acc_m_on_m = save_metrics("MNISTTrain_MNISTTest", yval_m, y_pred_m_on_m, labels10)

    # Cross-script: MNIST → Bangla
    y_pred_m_on_b = np.argmax(model_m.predict(X_bangla, verbose=0), axis=1)
    acc_m_on_b = save_metrics("MNISTTrain_BanglaTest", y_bangla, y_pred_m_on_b, labels10)

    # -------- Summary Table --------
    summary = pd.DataFrame({
        "Train→Test": [
            "Bangla→Bangla (in-script)",
            "MNIST→MNIST (in-script)",
            "Bangla→MNIST (cross-script)",
            "MNIST→Bangla (cross-script)"
        ],
        "Accuracy": [acc_b_on_b, acc_m_on_m, acc_b_on_m, acc_m_on_b]
    })
    summary_path = os.path.join(OUT_DIR, "cross_script_summary.csv")
    summary.to_csv(summary_path, index=False)

    print("\n✅ Done! Results saved in:", OUT_DIR)
    print(summary)
