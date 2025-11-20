from sklearn.metrics import recall_score  # <-- add this import at the top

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
    recall_macro = recall_score(y_true, y_pred, average='macro', zero_division=0)        # NEW
    recall_weighted = recall_score(y_true, y_pred, average='weighted', zero_division=0)  # NEW
    accuracy = accuracy_score(y_true, y_pred)
    
    # Save per-class metrics
    pd.DataFrame({"Class": labels, "Accuracy": pca}).to_csv(
        os.path.join(OUT_DIR, f"{prefix}_per_class_accuracy.csv"), index=False
    )
    
    # Save comprehensive classification report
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
        'recall_macro': recall_macro,              # NEW
        'recall_weighted': recall_weighted         # NEW
    }
    
    pd.DataFrame([metrics_summary]).to_csv(
        os.path.join(OUT_DIR, f"{prefix}_metrics_summary.csv"), index=False
    )
    
    return metrics_summary
