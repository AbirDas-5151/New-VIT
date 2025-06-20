# src/visualizations/representation_viz.py
import torch
import torch.nn as nn
import numpy as np
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import seaborn as sns
import os
from tqdm import tqdm
import argparse
import yaml

# Assuming these are available in your project structure
from src.evaluation.evaluate_model import load_model_for_evaluation
from src.data_processing.data_loader import get_data_loaders
from src.utils import setup_logging

# Define the NIH disease labels for consistent indexing and naming
# This list MUST match the order of labels in your dataset's CSV and model's output
NIH_DISEASE_LABELS = [
    'Atelectasis', 'Cardiomegaly', 'Effusion', 'Infiltration', 'Mass', 'Nodule', 'Pneumonia',
    'Pneumothorax', 'Consolidation', 'Edema', 'Emphysema', 'Fibrosis', 'Pleural_Thickening', 'Hernia'
]

def visualize_tsne_representations(model, data_loader, device, num_samples=500, save_path="tsne_representations.png", target_label_name_for_coloring=None, disease_labels_all=None):
    """
    Generates a t-SNE plot of image representations from the model.
    Args:
        model (nn.Module): Trained model.
        data_loader (DataLoader): DataLoader for a subset of data.
        device (torch.device): PyTorch device.
        num_samples (int): Max number of samples to plot.
        save_path (str): Path to save the t-SNE plot.
        target_label_name_for_coloring (str): Name of the disease label to use for coloring.
                                                e.g., 'Atelectasis'. If None, defaults to the first label.
        disease_labels_all (list of str): Full list of disease names corresponding to label dimensions.
    """
    logger = setup_logging()
    model.eval()
    
    all_features = []
    all_labels_for_plot = [] 
    
    # Determine the index for coloring based on the target label name
    plot_label_name = "No Specific Label (All Unified)" # Default if no specific label is used for coloring
    chosen_label_idx = None
    if target_label_name_for_coloring and disease_labels_all:
        try:
            chosen_label_idx = disease_labels_all.index(target_label_name_for_coloring)
            plot_label_name = target_label_name_for_coloring
            logger.info(f"Plotting t-SNE colored by '{plot_label_name}' (index: {chosen_label_idx}).")
        except ValueError:
            logger.warning(f"Target label '{target_label_name_for_coloring}' not found in disease_labels_all. Defaulting to no specific coloring.")
            chosen_label_idx = None
    elif disease_labels_all:
        chosen_label_idx = 0 # Default to the first label if none specified
        plot_label_name = disease_labels_all[0]
        logger.info(f"No target label specified for coloring. Defaulting to '{plot_label_name}' (index: {chosen_label_idx}).")
    else:
        logger.warning("No disease labels provided. t-SNE plot will not be colored by specific labels.")


    count = 0
    # Calculate batches needed for tqdm progress bar
    num_batches_to_process = min(len(data_loader), (num_samples + data_loader.batch_size - 1) // data_loader.batch_size)

    logger.info(f"Extracting features for t-SNE (up to {num_samples} samples)...")
    with torch.no_grad():
        for images, labels in tqdm(data_loader, total=num_batches_to_process):
            if count >= num_samples:
                break
            images = images.to(device)
            
            features = None
            try:
                # Preferred: Model's forward method explicitly returns features
                features = model(images, return_features=True)
                if features.ndim == 3 and features.shape[1] > 1: # If ViT backbone output (B, N_tokens, D)
                    features = features[:, 0, :] # Take CLS token for representation
                    logger.debug(f"Model(return_features=True) returned ViT tokens. Using CLS token. Shape: {features.shape}")
                elif features.ndim == 4: # If CNN feature map output (B, C, H, W)
                    features = nn.functional.adaptive_avg_pool2d(features, (1,1)).flatten(1)
                    logger.debug(f"Model(return_features=True) returned CNN feature map. Pooled to shape: {features.shape}")
                logger.debug(f"Features from model(return_features=True): {features.shape}")

            except TypeError: # Fallback if model doesn't support return_features directly
                base_model = model.module if hasattr(model, 'module') else model
                if hasattr(base_model, 'backbone'):
                    backbone_output = base_model.backbone(images)
                    if isinstance(backbone_output, torch.Tensor):
                        if backbone_output.ndim == 3 and backbone_output.shape[1] > 1: # Assumed ViT backbone output (B, N_tokens, D)
                            features = backbone_output[:, 0, :] # Take the CLS token
                            logger.debug(f"Extracted ViT CLS token features from backbone directly. Shape: {features.shape}")
                        elif backbone_output.ndim == 4: # Assumed CNN feature map output (B, C, H, W)
                            features = nn.functional.adaptive_avg_pool2d(backbone_output, (1,1)).flatten(1)
                            logger.debug(f"Extracted CNN features from backbone directly. Pooled to shape: {features.shape}")
                        elif backbone_output.ndim == 2: # Already a feature vector (B, D)
                            features = backbone_output
                            logger.debug(f"Extracted 2D features from backbone directly. Shape: {features.shape}")
                        else:
                            logger.error(f"Unexpected backbone output shape: {backbone_output.shape}. Cannot extract features for t-SNE.")
                            continue
                    else:
                        logger.error(f"Backbone did not return a Tensor. Type: {type(backbone_output)}")
                        continue
                else:
                    logger.error(f"Could not extract features for t-SNE: model has no 'backbone' or 'return_features' capability.")
                    continue

            if features is None:
                continue

            all_features.append(features.cpu().numpy())
            
            # Prepare labels for coloring
            current_batch_labels_for_plot = np.zeros(labels.shape[0], dtype=int)
            if chosen_label_idx is not None and chosen_label_idx < labels.shape[1]:
                current_batch_labels_for_plot = labels[:, chosen_label_idx].cpu().numpy()
            
            all_labels_for_plot.append(current_batch_labels_for_plot)
            count += images.size(0)

    if not all_features:
        logger.warning("No features extracted for t-SNE. Check model forward pass and data loader.")
        return

    all_features = np.concatenate(all_features, axis=0)[:num_samples]
    all_labels_for_plot = np.concatenate(all_labels_for_plot, axis=0)[:num_samples]
    
    if all_features.shape[0] < 2:
        logger.error(f"Not enough samples ({all_features.shape[0]}) for t-SNE. Need at least 2.")
        return

    logger.info(f"Running t-SNE on {all_features.shape[0]} samples with feature dim {all_features.shape[1]}...")
    perplexity_val = min(30, all_features.shape[0] - 1 if all_features.shape[0] > 1 else 1)
    if perplexity_val <= 1:
        logger.warning(f"Perplexity value ({perplexity_val}) is too small for t-SNE. Skipping t-SNE.")
        return

    tsne = TSNE(n_components=2, verbose=0, perplexity=perplexity_val, n_iter=300, random_state=42)
    tsne_results = tsne.fit_transform(all_features)
    
    logger.info("Plotting t-SNE results...")
    plt.figure(figsize=(12, 10))
    unique_labels = np.unique(all_labels_for_plot)
    
    if len(unique_labels) == 2 and 0 in unique_labels and 1 in unique_labels:
        legend_map = {0: f'Negative for {plot_label_name}', 1: f'Positive for {plot_label_name}'}
        labels_for_legend = np.array([legend_map[l] for l in all_labels_for_plot])
        
        sns.scatterplot(
            x=tsne_results[:,0], y=tsne_results[:,1],
            hue=labels_for_legend,
            palette=sns.color_palette("bright", 2),
            legend="full",
            alpha=0.7
        )
    elif len(unique_labels) > 1 and len(unique_labels) <= 20:
        sns.scatterplot(
            x=tsne_results[:,0], y=tsne_results[:,1],
            hue=all_labels_for_plot,
            palette=sns.color_palette("hsv", len(unique_labels)),
            legend="full",
            alpha=0.7
        )
    else:
        sns.scatterplot(
            x=tsne_results[:,0], y=tsne_results[:,1],
            color='blue',
            alpha=0.7
        )
        if len(unique_labels) > 20:
            logger.warning("Too many unique labels for a clear categorical legend. Plotting without detailed hue legend.")


    plt.title(f"t-SNE of Image Representations (Colored by: {plot_label_name if plot_label_name != 'No Specific Label (All Unified)' else 'Overall Embedding Similarity'})")
    plt.xlabel("t-SNE Component 1")
    plt.ylabel("t-SNE Component 2")
    
    if len(unique_labels) <= 20 and len(unique_labels) > 1 : 
        plt.legend(title=f'{plot_label_name} Status' if chosen_label_idx is not None else 'Label Status', 
                   bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0.)
    
    plt.tight_layout(rect=[0, 0, 0.88, 1])
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    logger.info(f"t-SNE plot saved to {save_path}")
    plt.close()

# --- Main execution block ---
def main():
    logger = setup_logging()
    parser = argparse.ArgumentParser(description="Generate t-SNE visualizations of model representations.")
    parser.add_argument('--model_checkpoint_path', type=str, required=True,
                        help='Path to the model checkpoint (.pth file).')
    parser.add_argument('--model_config_path', type=str, required=True,
                        help='Path to the model configuration (.yaml file).')
    parser.add_argument('--data_config_path', type=str, 
                        help='Path to the data configuration (.yaml file), or inferred from model_config_path.')
    parser.add_argument('--output_dir', type=str, default='tsne_output',
                        help='Directory to save the t-SNE visualization results.')
    parser.add_argument('--study_name', type=str, default='tsne_viz',
                        help='Name for the study/run, affects output directory naming.')
    parser.add_argument('--num_samples', type=int, default=1000,
                        help='Number of samples to use for t-SNE visualization.')
    parser.add_argument('--target_label_name_for_coloring', type=str, default=None,
                        help='Name of the disease label to use for coloring the t-SNE plot (e.g., "Effusion"). '
                             'If None, defaults to the first label in the dataset.')
    
    args = parser.parse_args()

    output_base_dir = os.path.join(args.output_dir, args.study_name)
    os.makedirs(output_base_dir, exist_ok=True)
    logger.info(f"Saving t-SNE visualizations to: {output_base_dir}")

    full_model_config = None 
    try:
        with open(args.model_config_path, 'r') as f:
            full_model_config = yaml.safe_load(f)
        logger.info(f"Loaded full model configuration from {args.model_config_path}")
    except FileNotFoundError:
        logger.error(f"Model config file not found at {args.model_config_path}")
        return
    except yaml.YAMLError as e:
        logger.error(f"Error parsing model config YAML at {args.model_config_path}: {e}")
        return
    
    if 'model_definition' not in full_model_config or not isinstance(full_model_config['model_definition'], dict):
        logger.error("Configuration must contain a 'model_definition' dictionary key.")
        return
    
    model_config_params = full_model_config['model_definition']

    if 'architecture_class' not in model_config_params:
        logger.error("The 'model_definition' section of the configuration must contain 'architecture_class' key.")
        return
    
    model_class_id = model_config_params['architecture_class']

    data_config_path = args.data_config_path if args.data_config_path else args.model_config_path
    full_data_config = None
    try:
        with open(data_config_path, 'r') as f:
            full_data_config = yaml.safe_load(f)
        logger.info(f"Loaded data configuration from {data_config_path}")
    except FileNotFoundError:
        logger.error(f"Data config file not found at {data_config_path}")
        return
    except yaml.YAMLError as e:
        logger.error(f"Error parsing data config YAML at {data_config_path}: {e}")
        return

    if 'test_data' not in full_data_config or not isinstance(full_data_config['test_data'], dict):
        logger.error("Data configuration must contain a 'test_data' dictionary key.")
        return
    
    test_data_config_params = full_data_config['test_data']
    
    # Use a specific batch size for t-SNE feature extraction, could be larger than training batch size
    test_data_config_params['batch_size'] = 64
    test_data_config_params['shuffle'] = False

    disease_labels = NIH_DISEASE_LABELS
    if 'nih_disease_labels' in full_data_config.get('test_data', {}):
        disease_labels = full_data_config['test_data']['nih_disease_labels']
        logger.info(f"Using disease labels from data config: {disease_labels}")
    elif 'chexpert_disease_labels_subset' in full_data_config.get('test_data', {}):
        disease_labels = full_data_config['test_data']['chexpert_disease_labels_subset']
        logger.info(f"Using CheXpert disease labels from data config: {disease_labels}")
    else:
        logger.info(f"No specific disease labels found in data config. Using default NIH_DISEASE_LABELS: {disease_labels}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    logger.info(f"Loading model '{model_class_id}' with checkpoint: {args.model_checkpoint_path}")
    
    model = None
    try:
        model = load_model_for_evaluation(
            model_config_params=model_config_params, 
            model_class_identifier=model_class_id,
            checkpoint_path=args.model_checkpoint_path,
            device=device
        )
        if model is None:
            raise RuntimeError("load_model_for_evaluation returned None.")
        logger.info("Model loaded successfully.")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        return

    logger.info(f"Setting up data loader for t-SNE visualization.")
    
    # Extract data paths from the nested 'data_config' in your evaluation_config.yaml
    data_source_params = test_data_config_params.get('data_config', {})
    if not data_source_params:
        logger.error("'data_config' not found within 'test_data' in your data configuration. Cannot load dataset.")
        return

    # Check for presence of the specific keys from your YAML
    if 'test_list_csv' not in data_source_params:
        logger.error(f"Missing required key 'test_list_csv' in 'test_data.data_config' of your data configuration. Cannot load dataset.")
        return
    if 'image_dir' not in data_source_params:
        logger.error(f"Missing required key 'image_dir' in 'test_data.data_config' of your data configuration. Cannot load dataset.")
        return

    # --- FINAL FIX STARTS HERE ---
    # Pass your test CSV/image directory to the 'train' arguments of get_data_loaders.
    # get_data_loaders will then create the train_dataset using these paths,
    # and because `val_csv` is None, `test_dataset` will be assigned to `train_dataset`.
    train_loader, val_loader, test_loader, actual_disease_labels = get_data_loaders(
        dataset_name=test_data_config_params['dataset_name'],
        train_csv=data_source_params['test_list_csv'], # Pass your test_list_csv here
        val_csv=None, # Set val_csv to None so test_dataset defaults to train_dataset
        train_image_dir=data_source_params['image_dir'], # Pass your image_dir here
        val_image_dir=None, # Set val_image_dir to None
        batch_size=test_data_config_params['batch_size'],
        image_size=test_data_config_params.get('image_size', 224),
        num_workers=test_data_config_params.get('num_workers', 2),
        self_supervised=False, # Set to False for supervised evaluation (even if model is SS-pretrained)
        nih_disease_labels=disease_labels,
        chexpert_uncertainty_mode=test_data_config_params.get('chexpert_uncertainty_mode', 'ignore'),
        num_classes=model_config_params.get('num_classes', 14) # Pass num_classes to data loader
    )
    # --- FINAL FIX ENDS HERE ---

    # For t-SNE, we want the `test_loader` which will now contain your data from test_list_csv
    data_loader_for_tsne = test_loader
    if data_loader_for_tsne is None:
        logger.error("Could not get a valid test data loader for t-SNE. Ensure `test_list_csv` and `image_dir` are correctly specified.")
        return

    # Use actual_disease_labels returned by get_data_loaders, which should be consistent
    if actual_disease_labels:
        disease_labels = actual_disease_labels
        logger.info(f"Using disease labels returned by data loader: {disease_labels}")

    save_file_name = f"tsne_plot_{args.num_samples}_samples"
    if args.target_label_name_for_coloring:
        save_file_name += f"_colored_by_{args.target_label_name_for_coloring.replace(' ', '_')}"
    save_file_name += ".png"

    visualize_tsne_representations(
        model=model,
        data_loader=data_loader_for_tsne,
        device=device,
        num_samples=args.num_samples,
        save_path=os.path.join(output_base_dir, save_file_name),
        target_label_name_for_coloring=args.target_label_name_for_coloring,
        disease_labels_all=disease_labels # Pass the potentially updated disease labels
    )

    logger.info(f"t-SNE visualization complete. Results saved in: {output_base_dir}")

if __name__ == "__main__":
    main()