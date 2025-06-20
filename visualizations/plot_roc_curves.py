import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
import os
import matplotlib.cm as cm

def plot_roc_curves(preds_path, targets_path, class_labels, save_dir="roc_curve_plots"):
    """
    Loads raw predictions and targets, plots ROC curves for each class,
    and saves the plots.

    Args:
        preds_path (str): Path to the .npy file containing raw predictions.
        targets_path (str): Path to the .npy file containing raw targets.
        class_labels (list): An ordered list of disease labels.
        save_dir (str): Directory to save the ROC curve plots.
    """
    print(f"Loading predictions from: {preds_path}")
    print(f"Loading targets from: {targets_path}")

    # Load the predictions and targets
    try:
        y_preds = np.load(preds_path)
        y_targets = np.load(targets_path)
    except FileNotFoundError:
        print("Error: .npy files not found. Please ensure the paths are correct and evaluation was run.")
        return
    except Exception as e:
        print(f"An error occurred while loading .npy files: {e}")
        return

    num_classes = len(class_labels)
    
    # Basic sanity check on dimensions
    if y_preds.shape[0] != y_targets.shape[0]:
        print("Error: Number of samples in predictions and targets do not match.")
        return
    if y_preds.shape[1] != num_classes or y_targets.shape[1] != num_classes:
        print(f"Warning: Mismatch in number of columns. Predictions have {y_preds.shape[1]} columns, "
              f"Targets have {y_targets.shape[1]} columns, but {num_classes} labels provided. "
              f"Using the minimum of these for plotting to prevent errors. Please check your `DISEASE_LABELS` and data shapes.")
        num_classes_to_plot = min(y_preds.shape[1], y_targets.shape[1], num_classes)
        # Adjust class_labels list if it's longer than actual columns
        if num_classes > num_classes_to_plot:
            class_labels = class_labels[:num_classes_to_plot]
    else:
        num_classes_to_plot = num_classes

    os.makedirs(save_dir, exist_ok=True)

    print(f"Plotting ROC curves for {num_classes_to_plot} classes...")

    # Define a colormap for different lines if plotting all on one graph
    colors = cm.rainbow(np.linspace(0, 1, num_classes_to_plot))

    # --- Plotting individual ROC curves ---
    for i in range(num_classes_to_plot):
        plt.figure(figsize=(8, 6))
        
        # Check if the class has both positive and negative samples for ROC calculation
        # roc_curve requires at least two classes present in y_true.
        if len(np.unique(y_targets[:, i])) < 2:
            print(f"Skipping ROC curve for '{class_labels[i]}': Only one unique class value present in true labels (e.g., all 0s or all 1s).")
            plt.close() # Close the empty figure
            continue

        fpr, tpr, _ = roc_curve(y_targets[:, i], y_preds[:, i])
        roc_auc = auc(fpr, tpr)

        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'Receiver Operating Characteristic for {class_labels[i]}')
        plt.legend(loc="lower right")
        
        plot_filename = os.path.join(save_dir, f'roc_curve_{class_labels[i].replace(" ", "_").replace("/", "_")}.png')
        plt.savefig(plot_filename, bbox_inches='tight')
        plt.close()  # Close the plot to free memory
        print(f"Saved ROC curve for {class_labels[i]} to {plot_filename}")

    # --- Optional: Plot all ROC curves on a single graph ---
    plt.figure(figsize=(10, 8))
    has_valid_roc_curves = False
    for i in range(num_classes_to_plot):
        if len(np.unique(y_targets[:, i])) < 2:
            continue # Skip if no valid ROC curve can be drawn
        
        fpr, tpr, _ = roc_curve(y_targets[:, i], y_preds[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, color=colors[i], lw=1.5, label=f'{class_labels[i]} (area = {roc_auc:.2f})')
        has_valid_roc_curves = True

    if has_valid_roc_curves:
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (All Classes)')
        plt.legend(loc="lower right", fontsize='small', ncol=2, bbox_to_anchor=(1.05, 0), borderaxespad=0.)
        plt.grid(True)
        
        all_plots_filename = os.path.join(save_dir, 'roc_curve_all_classes.png')
        plt.savefig(all_plots_filename, bbox_inches='tight')
        plt.close()
        print(f"Saved combined ROC curves to {all_plots_filename}")
    else:
        print("No valid ROC curves could be plotted for any class to create a combined plot.")


    print(f"\nAll ROC curves saved to the '{save_dir}' directory.")


if __name__ == "__main__":
    # --- IMPORTANT: Configure these paths and labels ---
    # Replace with the actual paths to your generated .npy files
    # E.g., "path/to/your/results_output_dir/raw_outputs/your_eval_run_name_preds.npy"
    PREDS_FILE = "path/to/your/raw_predictions.npy"
    TARGETS_FILE = "path/to/your/raw_targets.npy"

    # Replace with the exact, ordered list of your disease labels.
    # This order must match the column order in your .npy arrays.
    DISEASE_LABELS = [
        'Atelectasis',
        'Cardiomegaly',
        'Effusion',
        'Infiltration',
        'Mass',
        'Nodule',
        'Pneumonia',
        'Pneumothorax',
        'Consolidation',
        'Edema',
        'Emphysema',
        'Fibrosis',
        'Pleural_Thickening',
        'Hernia'
        # Add all your specific disease labels here
    ]
    # --- End of Configuration ---

    plot_roc_curves(PREDS_FILE, TARGETS_FILE, DISEASE_LABELS, save_dir="roc_curve_plots")