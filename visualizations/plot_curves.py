import matplotlib.pyplot as plt
import pandas as pd
import os

def plot_single_history(csv_path, title, save_dir='plots'):
    """
    Plots training and validation curves from a single history CSV file.

    Args:
        csv_path (str): Path to the _training_history.csv file.
        title (str): Title for the plot.
        save_dir (str): Directory to save the plot.
    """
    if not os.path.exists(csv_path):
        print(f"Error: History file not found at {csv_path}")
        return

    try:
        history_df = pd.read_csv(csv_path)
    except Exception as e:
        print(f"Error reading CSV file {csv_path}: {e}")
        return

    os.makedirs(save_dir, exist_ok=True)
    plot_filename = os.path.join(save_dir, f"{title.replace(' ', '_').replace('/', '')}_curves.png")

    plt.figure(figsize=(12, 6))

    # Plot Training Loss
    if 'train_loss' in history_df.columns:
        plt.plot(history_df['epoch'], history_df['train_loss'], label='Training Loss', color='blue')
    else:
        print(f"Warning: 'train_loss' column not found in {csv_path}")

    # Plot Validation Loss (if available)
    if 'val_loss' in history_df.columns:
        plt.plot(history_df['epoch'], history_df['val_loss'], label='Validation Loss', color='orange')
    else:
        print(f"Warning: 'val_loss' column not found in {csv_path}")

    # Plot Validation AUC Macro (if available)
    if 'val_auc_macro' in history_df.columns:
        # Create a second Y-axis for AUC
        ax2 = plt.gca().twinx()
        ax2.plot(history_df['epoch'], history_df['val_auc_macro'], label='Validation AUC (Macro)', color='green', linestyle='--')
        ax2.set_ylabel('AUC (Macro)', color='green')
        ax2.tick_params(axis='y', labelcolor='green')
        ax2.grid(False) # Disable grid for the second axis to avoid clutter
    else:
        print(f"Warning: 'val_auc_macro' column not found in {csv_path}")

    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title(f'{title} Training and Validation Curves')
    plt.legend(loc='upper left') # Combine legends from both axes
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(plot_filename)
    print(f"Plot saved to {plot_filename}")
    plt.show()

def plot_training_histories():
    """
    Main function to orchestrate plotting of various training histories.
    Add your CSV file paths here.
    """
    # --- IMPORTANT: ADD YOUR CSV FILE PATHS HERE ---
    # Example:
    # cdsp_pretrain_history_path = './results/checkpoints/cdsp_pretrained/cdsp_pretrain_history.csv'
    # finetune_history_path = './results/checkpoints/finetuned/NIH_ViT_ATS_CDSP_Finetune_training_history.csv'
    # resnet_baseline_history_path = './results/checkpoints/baselines/NIH_ResNet50_Baseline_training_history.csv'
    # densenet_baseline_history_path = './results/checkpoints/baselines/NIH_DenseNet121_Baseline_training_history.csv'
    # vit_baseline_history_path = './results/checkpoints/baselines/NIH_ViT-B_Baseline_training_history.csv'

    cdsp_pretrain_history_path = '' # <--- REPLACE WITH ACTUAL PATH
    finetune_history_path = ''       # <--- REPLACE WITH ACTUAL PATH
    resnet_baseline_history_path = '' # <--- REPLACE WITH ACTUAL PATH
    densenet_baseline_history_path = '' # <--- REPLACE WITH ACTUAL PATH
    vit_baseline_history_path = ''    # <--- REPLACE WITH ACTUAL PATH


    # Call the plotting function for each history file
    if cdsp_pretrain_history_path:
        plot_single_history(cdsp_pretrain_history_path, 'CDSP Pretraining')
    if finetune_history_path:
        plot_single_history(finetune_history_path, 'Fine-tuning (ViT ATS CDSP)')
    if resnet_baseline_history_path:
        plot_single_history(resnet_baseline_history_path, 'ResNet50 Baseline')
    if densenet_baseline_history_path:
        plot_single_history(densenet_baseline_history_path, 'DenseNet121 Baseline')
    if vit_baseline_history_path:
        plot_single_history(vit_baseline_history_path, 'ViT-B Baseline')


if __name__ == '__main__':
    plot_training_histories()
