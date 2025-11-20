import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.datasets import mnist
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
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
N_ESTIMATORS = 100  # Number of trees in the forest
MAX_DEPTH = 20      # Maximum depth of trees

BANGLA_DIR = r"D:\Sameer\CSE424\BanglaLekha-Isolated\digits_processed"
OUT_DIR = r"D:\Sameer\CSE424\Results\cross_script_rf"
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

def preprocess_for_rf(X, pca=None, scaler=None, fit=True, seed=None):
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
    plt.figure(figsize=(10, 8))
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
    
    # Calculate metrics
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
    
    # Save summary metrics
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

def train_random_forest(name, X, y, seed):
    X_processed, pca, scaler = preprocess_for_rf(X, fit=True, seed=seed)
    
    print(f"Training Random Forest on {name}...")
    rf_model = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        random_state=seed,
        n_jobs=-1,
        verbose=1,
        class_weight='balanced'
    )
    
    rf_model.fit(X_processed, y)
    
    joblib.dump(rf_model, os.path.join(OUT_DIR, f"{name}_rf_model.pkl"))
    joblib.dump(pca, os.path.join(OUT_DIR, f"{name}_pca.pkl"))
    joblib.dump(scaler, os.path.join(OUT_DIR, f"{name}_scaler.pkl"))
    
    # Print feature importance
    feature_importance = rf_model.feature_importances_
    top_features = np.argsort(feature_importance)[-10:][::-1]
    print(f"Top 10 important features: {top_features}")
    print(f"Max feature importance: {feature_importance.max():.4f}")
    
    return rf_model, pca, scaler

def evaluate_rf(model, pca, scaler, X, y, prefix, labels):
    X_processed, _, _ = preprocess_for_rf(X, pca=pca, scaler=scaler, fit=False)
    y_pred = model.predict(X_processed)
    metrics = save_metrics(prefix, y, y_pred, labels)
    return metrics

def create_combined_dataset(X_bangla, y_bangla, X_mnist, y_mnist):
    """Combine Bangla and MNIST datasets with class mapping"""
    # Offset MNIST classes by 10 to create unique labels (0-9 for Bangla, 10-19 for MNIST)
    y_mnist_offset = y_mnist + 10
    
    X_combined = np.concatenate([X_bangla, X_mnist], axis=0)
    y_combined = np.concatenate([y_bangla, y_mnist_offset], axis=0)
    
    return X_combined, y_combined

def main_experiment(seed, X_bangla, y_bangla, X_mnist, y_mnist, labels10, labels20):
    print(f"\n{'='*50}")
    print(f"STARTING EXPERIMENT FOR SEED: {seed}")
    print(f"{'='*50}")
    set_seed(seed)
    
    # Split datasets
    X_bangla_train, X_bangla_test, y_bangla_train, y_bangla_test = train_test_split(
        X_bangla, y_bangla, test_size=0.2, random_state=seed, stratify=y_bangla
    )
    X_mnist_train, X_mnist_test, y_mnist_train, y_mnist_test = train_test_split(
        X_mnist, y_mnist, test_size=0.2, random_state=seed, stratify=y_mnist
    )
    
    # Create combined dataset
    X_combined, y_combined = create_combined_dataset(X_bangla, y_bangla, X_mnist, y_mnist)
    X_combined_train, X_combined_test, y_combined_train, y_combined_test = train_test_split(
        X_combined, y_combined, test_size=0.2, random_state=seed, stratify=y_combined
    )
    
    # -------- Run A: Train on Bangla --------
    print("\n--------------------")
    print("TRAINING ON BANGLA-ONLY")
    rf_bangla, pca_bangla, scaler_bangla = train_random_forest(
        f"trainBangla_seed{seed}", X_bangla_train, y_bangla_train, seed
    )

    print("\nEvaluating Bangla-trained model on Bangla test set...")
    metrics_b_on_b = evaluate_rf(rf_bangla, pca_bangla, scaler_bangla,
                                  X_bangla_test, y_bangla_test,
                                  f"BanglaTrain_BanglaTest_seed{seed}", labels10)

    print("\nEvaluating Bangla-trained model on MNIST (cross-script)...")
    metrics_b_on_m = evaluate_rf(rf_bangla, pca_bangla, scaler_bangla,
                                  X_mnist_test, y_mnist_test,
                                  f"BanglaTrain_MNISTTest_seed{seed}", labels10)

    # -------- Run B: Train on MNIST --------
    print("\n--------------------")
    print("TRAINING ON MNIST-ONLY")
    rf_mnist, pca_mnist, scaler_mnist = train_random_forest(
        f"trainMNIST_seed{seed}", X_mnist_train, y_mnist_train, seed
    )

    print("\nEvaluating MNIST-trained model on MNIST test set...")
    metrics_m_on_m = evaluate_rf(rf_mnist, pca_mnist, scaler_mnist,
                                  X_mnist_test, y_mnist_test,
                                  f"MNISTTrain_MNISTTest_seed{seed}", labels10)

    print("\nEvaluating MNIST-trained model on Bangla (cross-script)...")
    metrics_m_on_b = evaluate_rf(rf_mnist, pca_mnist, scaler_mnist,
                                  X_bangla_test, y_bangla_test,
                                  f"MNISTTrain_BanglaTest_seed{seed}", labels10)
    
    # -------- Run C: Train on Combined Dataset --------
    print("\n--------------------")
    print("TRAINING ON COMBINED DATASET (20 classes)")
    rf_combined, pca_combined, scaler_combined = train_random_forest(
        f"trainCombined_seed{seed}", X_combined_train, y_combined_train, seed
    )

    print("\nEvaluating Combined-trained model on Combined test set...")
    metrics_combined = evaluate_rf(rf_combined, pca_combined, scaler_combined,
                                   X_combined_test, y_combined_test,
                                   f"CombinedTrain_CombinedTest_seed{seed}", labels20)
    
    return {
        "seed": seed,
        # Bangla results
        "Bangla_on_Bangla_accuracy": metrics_b_on_b['accuracy'],
        "Bangla_on_Bangla_f1_macro": metrics_b_on_b['f1_macro'],
        "Bangla_on_Bangla_f1_weighted": metrics_b_on_b['f1_weighted'],
        "Bangla_on_Bangla_precision_macro": metrics_b_on_b['precision_macro'],
        "Bangla_on_Bangla_precision_weighted": metrics_b_on_b['precision_weighted'],
        "Bangla_on_Bangla_recall_macro": metrics_b_on_b['recall_macro'],
        "Bangla_on_Bangla_recall_weighted": metrics_b_on_b['recall_weighted'],

        "Bangla_on_MNIST_accuracy": metrics_b_on_m['accuracy'],
        "Bangla_on_MNIST_f1_macro": metrics_b_on_m['f1_macro'],
        "Bangla_on_MNIST_f1_weighted": metrics_b_on_m['f1_weighted'],
        "Bangla_on_MNIST_precision_macro": metrics_b_on_m['precision_macro'],
        "Bangla_on_MNIST_precision_weighted": metrics_b_on_m['precision_weighted'],
        "Bangla_on_MNIST_recall_macro": metrics_b_on_m['recall_macro'],
        "Bangla_on_MNIST_recall_weighted": metrics_b_on_m['recall_weighted'],

        # MNIST results
        "MNIST_on_MNIST_accuracy": metrics_m_on_m['accuracy'],
        "MNIST_on_MNIST_f1_macro": metrics_m_on_m['f1_macro'],
        "MNIST_on_MNIST_f1_weighted": metrics_m_on_m['f1_weighted'],
        "MNIST_on_MNIST_precision_macro": metrics_m_on_m['precision_macro'],
        "MNIST_on_MNIST_precision_weighted": metrics_m_on_m['precision_weighted'],
        "MNIST_on_MNIST_recall_macro": metrics_m_on_m['recall_macro'],
        "MNIST_on_MNIST_recall_weighted": metrics_m_on_m['recall_weighted'],

        "MNIST_on_Bangla_accuracy": metrics_m_on_b['accuracy'],
        "MNIST_on_Bangla_f1_macro": metrics_m_on_b['f1_macro'],
        "MNIST_on_Bangla_f1_weighted": metrics_m_on_b['f1_weighted'],
        "MNIST_on_Bangla_precision_macro": metrics_m_on_b['precision_macro'],
        "MNIST_on_Bangla_precision_weighted": metrics_m_on_b['precision_weighted'],
        "MNIST_on_Bangla_recall_macro": metrics_m_on_b['recall_macro'],
        "MNIST_on_Bangla_recall_weighted": metrics_m_on_b['recall_weighted'],
        
        # Combined results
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
    
    # In-script performance (Bangla on Bangla, MNIST on MNIST)
    in_script_metrics = ['accuracy', 'f1_macro', 'f1_weighted', 'precision_macro', 
                         'precision_weighted', 'recall_macro', 'recall_weighted']
    
    for metric in in_script_metrics:
        bangla_avg = avg_results[f'Bangla_on_Bangla_{metric}']
        bangla_std = std_results[f'Bangla_on_Bangla_{metric}']
        mnist_avg = avg_results[f'MNIST_on_MNIST_{metric}']
        mnist_std = std_results[f'MNIST_on_MNIST_{metric}']
        
        report_data.append({
            'Experiment_Type': 'In-Script',
            'Dataset': 'Bangla',
            'Metric': metric,
            'Average': bangla_avg,
            'Std_Dev': bangla_std
        })
        
        report_data.append({
            'Experiment_Type': 'In-Script',
            'Dataset': 'MNIST',
            'Metric': metric,
            'Average': mnist_avg,
            'Std_Dev': mnist_std
        })
    
    # Cross-script performance
    for metric in in_script_metrics:
        bangla_cross_avg = avg_results[f'Bangla_on_MNIST_{metric}']
        bangla_cross_std = std_results[f'Bangla_on_MNIST_{metric}']
        mnist_cross_avg = avg_results[f'MNIST_on_Bangla_{metric}']
        mnist_cross_std = std_results[f'MNIST_on_Bangla_{metric}']
        
        report_data.append({
            'Experiment_Type': 'Cross-Script',
            'Dataset': 'Bangla→MNIST',
            'Metric': metric,
            'Average': bangla_cross_avg,
            'Std_Dev': bangla_cross_std
        })
        
        report_data.append({
            'Experiment_Type': 'Cross-Script',
            'Dataset': 'MNIST→Bangla',
            'Metric': metric,
            'Average': mnist_cross_avg,
            'Std_Dev': mnist_cross_std
        })
    
    # Combined dataset performance
    for metric in in_script_metrics:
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
    report_path = os.path.join(out_dir, "comprehensive_performance_report.csv")
    comprehensive_report.to_csv(report_path, index=False)
    
    # Create a pivot table for better readability
    pivot_report = comprehensive_report.pivot_table(
        index=['Experiment_Type', 'Dataset'], 
        columns='Metric', 
        values=['Average', 'Std_Dev']
    )
    
    pivot_path = os.path.join(out_dir, "pivot_comprehensive_report.csv")
    pivot_report.to_csv(pivot_path)
    
    return comprehensive_report, pivot_report

# -----------------------
# MAIN EXECUTION LOOP
# -----------------------
if __name__ == "__main__":
    
    labels10 = [str(i) for i in range(10)]
    labels20 = [str(i) for i in range(10)] + [f"MNIST_{i}" for i in range(10)]

    X_bangla, y_bangla = load_bangla()
    X_mnist, y_mnist = load_mnist_resized()
    
    print(f"Bangla dataset: {X_bangla.shape[0]} samples")
    print(f"MNIST dataset: {X_mnist.shape[0]} samples")
    
    seeds_to_run = [42, 100, 200, 300, 400]
    all_results = []
    
    for seed in seeds_to_run:
        results = main_experiment(seed, X_bangla, y_bangla, X_mnist, y_mnist, labels10, labels20)
        all_results.append(results)
    
    summary_df = pd.DataFrame(all_results)
    summary_path = os.path.join(OUT_DIR, "multi_run_cross_script_summary.csv")
    summary_df.to_csv(summary_path, index=False)

    print("\n" + "="*60)
    print("✅ MULTI-RUN CROSS-SCRIPT RANDOM FOREST EXPERIMENT COMPLETE!")
    print("="*60)
    print(f"Results saved in: {summary_path}")
    
    # Generate comprehensive report
    comprehensive_report, pivot_report = generate_comprehensive_report(summary_df, OUT_DIR)
    
    print("\n📊 COMPREHENSIVE PERFORMANCE REPORT:")
    print(comprehensive_report.to_string())
    
    print("\n📈 PIVOT REPORT (for better readability):")
    print(pivot_report.to_string())
    
    # Gap analysis
    gap_metrics = ['accuracy', 'f1_macro', 'f1_weighted', 'precision_macro', 'precision_weighted', 'recall_macro', 'recall_weighted']
    gap_results = {}
    for metric in gap_metrics:
        bangla_gap = avg_results[f'Bangla_on_Bangla_{metric}'] - avg_results[f'Bangla_on_MNIST_{metric}']
        mnist_gap = avg_results[f'MNIST_on_MNIST_{metric}'] - avg_results[f'MNIST_on_Bangla_{metric}']
        gap_results[f'Bangla_cross_script_gap_{metric}'] = bangla_gap
        gap_results[f'MNIST_cross_script_gap_{metric}'] = mnist_gap
    
    gap_df = pd.DataFrame([gap_results])
    gap_df.to_csv(os.path.join(OUT_DIR, "cross_script_gap_analysis.csv"), index=False)
    
    print(f"\n📈 Cross-script performance gaps saved to: cross_script_gap_analysis.csv")