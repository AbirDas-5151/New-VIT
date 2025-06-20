import numpy as np
from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    precision_score,
    recall_score,
    average_precision_score,
    precision_recall_curve,
    roc_curve
)
import warnings

def get_optimal_threshold_j_statistic(targets, preds_probs, class_idx):
    """Get the optimal threshold for a specific class using Youden's J statistic."""
    fpr, tpr, thresholds = roc_curve(targets[:, class_idx], preds_probs[:, class_idx])
    j_scores = tpr - fpr
    optimal_idx = np.argmax(j_scores)
    optimal_threshold = thresholds[optimal_idx]
    # Handle cases where threshold might be > 1 or < 0 due to floating point issues with roc_curve
    optimal_threshold = min(max(optimal_threshold, 0.0), 1.0)
    return optimal_threshold

def calculate_metrics(targets, preds_probs, disease_labels, threshold=0.5, use_optimal_threshold_per_class=False, detailed=False):
    """
    Calculates various multi-label classification metrics.
    Args:
        targets (np.array): True binary labels (N, num_classes).
        preds_probs (np.array): Predicted probabilities (N, num_classes).
        disease_labels (list): List of string names for diseases/classes.
        threshold (float or str): Single threshold for all classes if float.
                                  If 'optimal_per_class', calculates optimal threshold per class using J-statistic.
        use_optimal_threshold_per_class (bool): Deprecated, use threshold='optimal_per_class'.
        detailed (bool): If True, returns more detailed metrics like PR curves.
    Returns:
        dict: A dictionary containing calculated metrics.
    """
    if use_optimal_threshold_per_class: # Handle deprecated param
        warnings.warn("'use_optimal_threshold_per_class' is deprecated. Use threshold='optimal_per_class'.", DeprecationWarning)
        threshold_mode = 'optimal_per_class'
    elif isinstance(threshold, str) and threshold == 'optimal_per_class':
        threshold_mode = 'optimal_per_class'
    else:
        threshold_mode = 'fixed'
        fixed_threshold_value = float(threshold)

    num_samples, num_classes = targets.shape
    if preds_probs.shape != targets.shape:
        raise ValueError(f"Shape mismatch: targets {targets.shape}, preds_probs {preds_probs.shape}")

    metrics = {'disease_labels': disease_labels}

    # --- AUC ---
    auc_per_class = []
    for i in range(num_classes):
        if len(np.unique(targets[:, i])) > 1: # Check if class has positive and negative samples
            auc_per_class.append(roc_auc_score(targets[:, i], preds_probs[:, i]))
        else:
            auc_per_class.append(np.nan) # Or 0.5, or skip
    metrics['auc_per_class'] = auc_per_class
    metrics['auc_macro'] = np.nanmean(auc_per_class) # Macro AUC ignoring NaNs
    # Micro AUC (requires flattening, careful with interpretation in multi-label)
    try:
        metrics['auc_micro'] = roc_auc_score(targets.ravel(), preds_probs.ravel())
    except ValueError:
        metrics['auc_micro'] = np.nan

    # --- mAP (mean Average Precision) ---
    ap_per_class = []
    for i in range(num_classes):
        if len(np.unique(targets[:, i])) > 1:
            ap_per_class.append(average_precision_score(targets[:, i], preds_probs[:, i]))
        else:
            ap_per_class.append(np.nan)
    metrics['ap_per_class'] = ap_per_class
    metrics['mAP'] = np.nanmean(ap_per_class)

    # --- Threshold-dependent metrics (F1, Precision, Recall) ---
    if threshold_mode == 'optimal_per_class':
        optimal_thresholds = [get_optimal_threshold_j_statistic(targets, preds_probs, i) for i in range(num_classes)]
        metrics['optimal_thresholds_per_class'] = optimal_thresholds
        preds_binary = np.array([preds_probs[:, i] >= optimal_thresholds[i] for i in range(num_classes)]).T.astype(int)
    else: # fixed threshold
        metrics['fixed_threshold_used'] = fixed_threshold_value
        preds_binary = (preds_probs >= fixed_threshold_value).astype(int)

    metrics['f1_macro'] = f1_score(targets, preds_binary, average='macro', zero_division=0)
    metrics['f1_micro'] = f1_score(targets, preds_binary, average='micro', zero_division=0)
    metrics['f1_weighted'] = f1_score(targets, preds_binary, average='weighted', zero_division=0)
    metrics['f1_samples'] = f1_score(targets, preds_binary, average='samples', zero_division=0)
    metrics['f1_per_class'] = list(f1_score(targets, preds_binary, average=None, zero_division=0))

    metrics['precision_macro'] = precision_score(targets, preds_binary, average='macro', zero_division=0)
    metrics['precision_micro'] = precision_score(targets, preds_binary, average='micro', zero_division=0)
    metrics['precision_per_class'] = list(precision_score(targets, preds_binary, average=None, zero_division=0))

    metrics['recall_macro'] = recall_score(targets, preds_binary, average='macro', zero_division=0)
    metrics['recall_micro'] = recall_score(targets, preds_binary, average='micro', zero_division=0)
    metrics['recall_per_class'] = list(recall_score(targets, preds_binary, average=None, zero_division=0))
    
    if detailed:
        metrics['pr_curves'] = []
        metrics['roc_curves'] = []
        for i in range(num_classes):
            if len(np.unique(targets[:, i])) > 1:
                p, r, _ = precision_recall_curve(targets[:, i], preds_probs[:, i])
                fpr, tpr, _ = roc_curve(targets[:, i], preds_probs[:, i])
                metrics['pr_curves'].append({'precision': list(p), 'recall': list(r), 'label': disease_labels[i]})
                metrics['roc_curves'].append({'fpr': list(fpr), 'tpr': list(tpr), 'label': disease_labels[i]})
            else:
                metrics['pr_curves'].append(None)
                metrics['roc_curves'].append(None)

    return metrics