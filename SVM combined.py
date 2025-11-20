import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.datasets import mnist
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, f1_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from tqdm import tqdm
import joblib

# -----------------------
# CONFIG
# -----------------------
IMG_HEIGHT, IMG_WIDTH = 128, 128
PCA_COMPONENTS = 500

BANGLA_DIR = r"D:\Sameer\CSE424\BanglaLekha-Isolated\digits_processed"
OUT_DIR = r"D:\Sameer\CSE424\Results\combined_svm"
os.makedirs(OUT_DIR, exist_ok=True)

# -----------------------
# UTILITIES
# -----------------------
def set_seed(seed):
    np.random.seed(seed)
    tf.random.set_seed(seed)

def load_bangla():
    print("Loading BanglaLekha dataset...")
    datagen = ImageDataGenerator(rescale=1.0/255.0)
    gen = datagen.flow_from_directory(
        BANGLA_DIR,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        color_mode="grayscale",
        class_mode="sparse",
        shuffle=False
    )
    images, labels = [], []
    for i in tqdm(range(len(gen)), desc="Loading Bangla batches"):
        x, y = gen[i]
        images.append(x)
        labels.append(y)
    X = np.vstack(images)
    y = np.hstack(labels).astype(int)
    return X, y

def load_mnist_resized():
    print("Loading MNIST dataset...")
    (xtr, ytr), (xte, yte) = mnist.load_data()
    x = np.concatenate([xtr, xte], axis=0)
    y = np.concatenate([ytr, yte], axis=0).astype(int)
    x_res = np.array([
        tf.image.resize(img[..., np.newaxis], (IMG_HEIGHT, IMG_WIDTH)).numpy()
        for img in tqdm(x, desc="Resizing MNIST")
    ], dtype=np.float32)
    X = x_res / 255.0
    return X, y

def create_combined_dataset(X_bangla, y_bangla, X_mnist, y_mnist):
    """Combine Bangla and MNIST datasets with class mapping"""
    # Offset MNIST classes by 10 to create unique labels (0-9 for Bangla, 10-19 for MNIST)
    y_mnist_offset = y_mnist + 10
    
    X_combined = np.concatenate([X_bangla, X_mnist], axis=0)
    y_combined = np.concatenate([y_bangla, y_mnist_offset], axis=0)
    
    return X_combined, y_combined

def preprocess_for_svm(X, pca=None, scaler=None, fit=True, seed=None):
    """Preprocess images for SVM: flatten, PCA, scale"""
    X_flat = X.reshape(X.shape[0], -1)
    
    if fit:
        pca = PCA(n_components=PCA_COMPONENTS, random_state=seed)
        X_pca = pca.fit_transform(X_flat)
    else:
        X_pca = pca.transform(X_flat)
    
    if fit:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_pca)
    else:
        X_scaled = scaler.transform(X_pca)
    
    return X_scaled, pca, scaler

def plot_and_save_cm(y_true, y_pred, labels, title, path_png):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(labels))))
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=labels, yticklabels=labels)
    plt.title(title)
    plt.ylabel('True')
    plt.xlabel('Predicted')
    plt.tight_layout()
    plt.savefig(path_png, dpi=200, bbox_inches='tight')
    plt.close()
    return cm

def per_class_acc_from_cm(cm):
    with np.errstate(divide='ignore', invalid='ignore'):
        acc = np.true_divide(np.diag(cm), cm.sum(axis=1))
    return np.nan_to_num(acc, nan=0.0)

def save_metrics(prefix, y_true, y_pred, labels):
    cm = plot_and_save_cm(
        y_true, y_pred, labels,
        title=f"{prefix} - Confusion Matrix",
        path_png=os.path.join(OUT_DIR, f"{prefix}_confusion_matrix.png")
    )
    pca = per_class_acc_from_cm(cm)
    
    # Calculate additional metrics
    f1_macro = f1_score(y_true, y_pred, average='macro', zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    precision_macro = precision_score(y_true, y_pred, average='macro', zero_division=0)
    precision_weighted = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    recall_macro = recall_score(y_true, y_pred, average='macro', zero_division=0)
    recall_weighted = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    accuracy = accuracy_score(y_true, y_pred)
    
    # Save per-class accuracy
    pd.DataFrame({"Class": labels, "Accuracy": pca}).to_csv(
        os.path.join(OUT_DIR, f"{prefix}_per_class_accuracy.csv"), index=False
    )
    
    # Save classification report
    report = classification_report(
        y_true, y_pred, target_names=labels, output_dict=True, zero_division=0
    )
    pd.DataFrame(report).transpose().to_csv(
        os.path.join(OUT_DIR, f"{prefix}_classification_report.csv")
    )
    
    # Save additional metrics summary
    metrics_summary = {
        'accuracy': accuracy,
        'f1_macro': f1_macro,
        'f1_weighted': f1_weighted,
        'precision_macro': precision_macro,
        'precision_weighted': precision_weighted,
        'recall_macro': recall_macro,
        'recall_weighted': recall_weighted
    }
    
    pd.DataFrame([metrics_summary]).to_csv(
        os.path.join(OUT_DIR, f"{prefix}_metrics_summary.csv"), index=False
    )
    
    return metrics_summary

def train_svm(name, X, y, seed):
    """Train SVM on given data and return model, pca, scaler"""
    X_processed, pca, scaler = preprocess_for_svm(X, fit=True, seed=seed)
    
    print(f"Training SVM on {name}...")
    svm_model = LinearSVC(
        C=1.0,
        random_state=seed,
        verbose=1,
        max_iter=2000,
        dual=False
    )
    
    svm_model.fit(X_processed, y)
    
    model_path = os.path.join(OUT_DIR, f"{name}_svm_model.pkl")
    pca_path = os.path.join(OUT_DIR, f"{name}_pca.pkl")
    scaler_path = os.path.join(OUT_DIR, f"{name}_scaler.pkl")
    
    joblib.dump(svm_model, model_path)
    joblib.dump(pca, pca_path)
    joblib.dump(scaler, scaler_path)
    
    return svm_model, pca, scaler

def evaluate_svm(model, pca, scaler, X, y, prefix, labels):
    """Evaluate SVM model on given data"""
    X_processed, _, _ = preprocess_for_svm(X, pca=pca, scaler=scaler, fit=False)
    y_pred = model.predict(X_processed)
    metrics = save_metrics(prefix, y, y_pred, labels)
    return metrics

def main_experiment(seed, X_combined, y_combined, labels20):
    """Runs a single iteration of the combined dataset experiment."""
    print(f"\n" + "="*50)
    print(f"STARTING COMBINED DATASET EXPERIMENT FOR SEED: {seed}")
    print("="*50)
    set_seed(seed)
    
    # Split combined dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X_combined, y_combined, test_size=0.2, random_state=seed, stratify=y_combined
    )
    
    # -------- Train on Combined Dataset --------
    print("\n" + "-"*20)
    print("TRAINING ON COMBINED DATASET (20 classes)")
    svm_combined, pca_combined, scaler_combined = train_svm(
        f"trainCombined_seed{seed}", X_train, y_train, seed
    )

    # Evaluate on Combined Test Set
    print("\nEvaluating Combined-trained model on Combined test set...")
    metrics_combined = evaluate_svm(
        svm_combined, pca_combined, scaler_combined,
        X_test, y_test,
        f"CombinedTrain_CombinedTest_seed{seed}", labels20
    )
    
    return {
        "seed": seed,
        "Combined_accuracy": metrics_combined['accuracy'],
        "Combined_f1_macro": metrics_combined['f1_macro'],
        "Combined_f1_weighted": metrics_combined['f1_weighted'],
        "Combined_precision_macro": metrics_combined['precision_macro'],
        "Combined_precision_weighted": metrics_combined['precision_weighted'],
        "Combined_recall_macro": metrics_combined['recall_macro'],
        "Combined_recall_weighted": metrics_combined['recall_weighted']
    }

def generate_comprehensive_report(summary_df, out_dir):
    """Generate the comprehensive report with averaged metrics"""
    
    # Calculate averages and standard deviations
    numeric_cols = summary_df.select_dtypes(include=[np.number]).columns
    avg_results = summary_df[numeric_cols].mean()
    std_results = summary_df[numeric_cols].std()
    
    # Create comprehensive report
    report_data = []
    
    # Combined dataset performance
    metrics = ['accuracy', 'f1_macro', 'f1_weighted', 'precision_macro', 
               'precision_weighted', 'recall_macro', 'recall_weighted']
    
    for metric in metrics:
        combined_avg = avg_results[f'Combined_{metric}']
        combined_std = std_results[f'Combined_{metric}']
        
        report_data.append({
            'Experiment_Type': 'Combined',
            'Dataset': 'Bangla+MNIST (20 classes)',
            'Metric': metric,
            'Average': combined_avg,
            'Std_Dev': combined_std
        })
    
    # Create final report
    comprehensive_report = pd.DataFrame(report_data)
    
    # Save the report
    report_path = os.path.join(out_dir, "comprehensive_combined_performance_report.csv")
    comprehensive_report.to_csv(report_path, index=False)
    
    # Create a pivot table for better readability
    pivot_report = comprehensive_report.pivot_table(
        index=['Experiment_Type', 'Dataset'], 
        columns='Metric', 
        values=['Average', 'Std_Dev']
    )
    
    pivot_path = os.path.join(out_dir, "pivot_combined_report.csv")
    pivot_report.to_csv(pivot_path)
    
    return comprehensive_report, pivot_report

# -----------------------
# MAIN EXECUTION LOOP
# -----------------------
if __name__ == "__main__":
    
    # Label names for combined dataset (0-9 for Bangla, 10-19 for MNIST)
    labels20 = [str(i) for i in range(10)] + [f"MNIST_{i}" for i in range(10)]

    # Load datasets
    X_bangla, y_bangla = load_bangla()
    X_mnist, y_mnist = load_mnist_resized()
    
    print(f"Bangla dataset: {X_bangla.shape[0]} samples")
    print(f"MNIST dataset: {X_mnist.shape[0]} samples")
    
    # Create combined dataset
    X_combined, y_combined = create_combined_dataset(X_bangla, y_bangla, X_mnist, y_mnist)
    print(f"Combined dataset: {X_combined.shape[0]} samples, {len(np.unique(y_combined))} classes")
    
    # List of seeds to run the experiment
    seeds_to_run = [42, 100, 200, 300, 400]
    all_results = []
    
    for seed in seeds_to_run:
        results = main_experiment(seed, X_combined, y_combined, labels20)
        all_results.append(results)
    
    # Create summary dataframe
    summary_df = pd.DataFrame(all_results)
    summary_path = os.path.join(OUT_DIR, "multi_run_combined_summary.csv")
    summary_df.to_csv(summary_path, index=False)

    print("\n" + "="*60)
    print("✅ MULTI-RUN COMBINED DATASET SVM EXPERIMENT COMPLETE!")
    print("="*60)
    print(f"Results saved in: {summary_path}")
    
    # Generate comprehensive report
    comprehensive_report, pivot_report = generate_comprehensive_report(summary_df, OUT_DIR)
    
    print("\n📊 COMPREHENSIVE PERFORMANCE REPORT:")
    print(comprehensive_report.to_string())
    
    print("\n📈 PIVOT REPORT (for better readability):")
    print(pivot_report.to_string())
    
    # Calculate and display average and standard deviation
    avg_results = summary_df.drop("seed", axis=1).mean()
    std_results = summary_df.drop("seed", axis=1).std()
    
    final_summary = pd.DataFrame({
        "Average": avg_results,
        "Std Dev": std_results
    })
    
    print("\n📊 FINAL AVERAGED RESULTS:")
    print(final_summary.to_string())
    
    # Save final summary analysis
    final_summary.to_csv(os.path.join(OUT_DIR, "final_combined_analysis.csv"))