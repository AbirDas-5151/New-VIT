import torch
import matplotlib.pyplot as plt
import numpy as np
import os
from PIL import Image
import argparse
import yaml # For loading model config
import logging # For setup_logging

# Assuming these are available in your project structure and PYTHONPATH is set correctly
from src.evaluation.evaluate_model import load_model_for_evaluation
from src.data_processing.augmentations import get_transforms

# --- Logging Setup (Minimal for standalone script) ---
def setup_logging(name="attention_maps_logger"):
    """
    Sets up a basic logger. In a full project, this would likely be more sophisticated.
    """
    logger = logging.getLogger(name)
    if not logger.handlers: # Prevent adding multiple handlers if called multiple times
        logger.setLevel(logging.INFO)
        handler = logging.StreamHandler()
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger

# --- Global Storage for Hooks ---
# This dictionary will store the outputs from our forward hooks
attention_maps_storage = {} 

# --- ViT Attention Map Extraction Hooks ---
def get_attention_hook(name):
    """
    Returns a forward hook function to capture the output of an attention module.
    For standard timm ViT Attention modules, the output often includes
    processed tokens (output[0]) and raw attention weights (output[1]).
    However, if the module directly outputs the processed tokens as a single tensor,
    this hook is adapted to capture that.
    """
    def hook(model, input, output):
        logger = setup_logging() 

        # Based on previous logs, 'output' from block.attn is a single torch.Tensor
        # This tensor is likely the processed tokens after the attention operation (e.g., (B, N_tokens, C)).
        if isinstance(output, torch.Tensor):
            attention_maps_storage[name] = output.detach().cpu()
            # Use debug level for frequent messages to keep INFO clean
            logger.debug(f"Hook '{name}' captured raw tensor with shape: {attention_maps_storage[name].shape}")
        elif isinstance(output, tuple) and len(output) > 1 and isinstance(output[1], torch.Tensor):
            # This is the more typical timm ViT Attention module output (processed_tokens, attention_weights)
            attention_maps_storage[name] = output[1].detach().cpu()
            logger.debug(f"Hook '{name}' captured attention weights from tuple output[1] with shape: {attention_maps_storage[name].shape}")
        else:
            # Fallback for unexpected output formats
            logger.warning(f"Hook '{name}' returned unexpected output format: {type(output)} (shape: {output.shape if hasattr(output, 'shape') else 'N/A'}). Storing None.")
            attention_maps_storage[name] = None # Store None to indicate failure

    return hook

def add_attention_hooks(model, block_indices='all'):
    """Adds hooks to specified ViT blocks to capture attention maps."""
    logger = setup_logging()
    handles = []
    
    # Try to get the backbone from the model, handling DataParallel case
    vit_backbone = None
    try:
        if hasattr(model, 'module'): # Handles DataParallel
            vit_backbone = model.module.backbone
        else:
            vit_backbone = model.backbone
    except AttributeError:
        logger.error("Model does not have a 'backbone' attribute. Cannot add ViT attention hooks.")
        return []

    if not hasattr(vit_backbone, 'blocks'):
        logger.error("ViT backbone does not have 'blocks' attribute. Cannot add ViT attention hooks.")
        return []

    try:
        if block_indices == 'all':
            block_indices_list = range(len(vit_backbone.blocks))
        elif isinstance(block_indices, int):
            block_indices_list = [block_indices]
        elif isinstance(block_indices, list):
            block_indices_list = block_indices
        else:
            logger.error(f"Invalid block_indices type: {type(block_indices)}. Must be 'all', int, or list of int.")
            return []

        for i in block_indices_list:
            if i < len(vit_backbone.blocks):
                # Ensure the block has an 'attn' module
                if hasattr(vit_backbone.blocks[i], 'attn'):
                    handle = vit_backbone.blocks[i].attn.register_forward_hook(get_attention_hook(f'block_{i}_attn'))
                    handles.append(handle)
                else:
                    logger.warning(f"Block {i} does not have an 'attn' module. Skipping attention hook for this block.")
            else:
                logger.warning(f"Block index {i} out of bounds for ViT backbone with {len(vit_backbone.blocks)} blocks. Skipping.")
        logger.info(f"Added attention hooks to ViT blocks: {block_indices_list}")
    except Exception as e:
        logger.error(f"An unexpected error occurred while adding attention hooks: {e}")
    return handles

def remove_hooks(handles):
    """Removes all registered hooks and clears the stored attention maps."""
    for handle in handles:
        handle.remove()
    attention_maps_storage.clear()

# --- Helper to find suitable grid dimensions for non-square patches ---
def get_rectangular_grid_dims(num_elements):
    """
    Finds two factors of num_elements that are as close to each other as possible,
    suitable for a rectangular grid. Prefers wider over taller if choices are equally close.
    """
    if num_elements == 0:
        return 0, 0
    
    sqrt_n = int(np.sqrt(num_elements))
    for i in range(sqrt_n, 0, -1): # Iterate downwards from sqrt_n
        if num_elements % i == 0:
            return i, num_elements // i # (height, width)
    return 1, num_elements # Fallback for prime numbers or 1

# --- ViT Attention Map Visualization ---
def visualize_vit_attention_per_block(model, input_tensor, image_size, save_dir="vit_attention_maps", block_indices='all'):
    """
    Visualizes attention maps (or similarity scores) from each hooked block of a ViT.
    The visualization method adapts based on whether raw attention weights or processed
    token features are captured by the hook.
    
    Args:
        model (nn.Module): The ViT model.
        input_tensor (torch.Tensor): Single image tensor (1, C, H, W).
        image_size (tuple): (H, W) of the original image for resizing attention.
        save_dir (str): Directory to save visualizations.
        block_indices (str or int or list): 'all' or specific block index/indices to hook.
    """
    os.makedirs(save_dir, exist_ok=True)
    logger = setup_logging()
    model.eval()
    attention_maps_storage.clear() # Clear previous maps before new forward pass
    
    # Add hooks to capture attention maps
    handles = add_attention_hooks(model, block_indices=block_indices) 

    if not handles:
        logger.warning("No ViT attention hooks added, cannot visualize ViT attention. Check model architecture or 'layer_to_viz' argument.")
        return

    with torch.no_grad():
        _ = model(input_tensor) # Forward pass to trigger hooks and fill attention_maps_storage

    for name, hooked_output_tensor in attention_maps_storage.items():
        if hooked_output_tensor is None:
            logger.warning(f"Skipping visualization for {name} as hooked output was not captured correctly.")
            continue

        logger.info(f"Processing hooked output for {name}. Shape: {hooked_output_tensor.shape}")
        
        tokens_features = None
        if len(hooked_output_tensor.shape) == 4:
            # This case applies if the hook captured raw attention weights (B, Heads, Q, K)
            logger.info("Hooked output interpreted as raw attention weights (B, Heads, Q, K).")
            # For simplicity, we average over heads and take the CLS token's attention to patches
            if hooked_output_tensor.shape[0] != 1:
                logger.warning(f"Batch size is not 1 for {name}, taking only the first image's attention map.")
            
            attn_map_single_image = hooked_output_tensor[0] # (Heads, Q, K)
            avg_head_attn = attn_map_single_image.mean(dim=0) # (Q, K)

            if avg_head_attn.shape[0] > 0 and avg_head_attn.shape[1] > 1:
                # Assuming CLS token is at index 0 and patches start at index 1
                similarity_scores = avg_head_attn[0, 1:] # (Num_Patches,)
                viz_title_prefix = "CLS Token Attention"
            else:
                logger.warning(f"Attention map {name} has insufficient tokens for CLS token extraction from raw attention weights (Q:{avg_head_attn.shape[0]}, K:{avg_head_attn.shape[1]}). Skipping visualization.")
                continue

        elif len(hooked_output_tensor.shape) == 3 and hooked_output_tensor.shape[0] == 1:
            # This is the most common case based on previous logs: (1, Num_Tokens, Embedding_Dim)
            logger.info("Hooked output interpreted as processed tokens (B, N_tokens, C).")
            tokens_features = hooked_output_tensor[0] # Shape: (Num_Tokens, Embedding_Dim)
            logger.info(f"Shape after batch dim removal: {tokens_features.shape}")
            viz_title_prefix = "CLS Token Similarity"

        elif len(hooked_output_tensor.shape) == 2:
            # If batch dim was already squeezed by the module: (Num_Tokens, Embedding_Dim)
            logger.info("Hooked output interpreted as processed tokens (N_tokens, C).")
            tokens_features = hooked_output_tensor 
            viz_title_prefix = "CLS Token Similarity"

        else:
            logger.warning(f"Unexpected hooked output shape for {name}: {hooked_output_tensor.shape}. Skipping visualization.")
            continue
            
        # Process tokens_features if it was assigned (for Similarity visualization)
        if tokens_features is not None:
            num_tokens = tokens_features.shape[0]
            if num_tokens < 2: # Need at least CLS and one patch token
                logger.warning(f"Insufficient tokens ({num_tokens}) for {name}. Skipping {viz_title_prefix} visualization.")
                continue

            # Extract CLS token features and patch token features
            cls_token_feature = tokens_features[0] # Shape: (Embedding_Dim,)
            patch_token_features = tokens_features[1:] # Shape: (Num_Patches, Embedding_Dim)
            
            num_patches = patch_token_features.shape[0]
            if num_patches == 0:
                logger.warning(f"No patch tokens found for {name}. Skipping {viz_title_prefix} visualization.")
                continue

            # Calculate a similarity score between CLS token and each patch token
            # Normalize for better visualization across different embedding scales
            # Add a small epsilon to avoid division by zero if norm is zero (very rare, but safe)
            cls_token_norm = cls_token_feature / (cls_token_feature.norm(p=2) + 1e-6)
            patch_token_norms = patch_token_features / (patch_token_features.norm(p=2, dim=1, keepdim=True) + 1e-6)
            
            # Dot product gives a scalar similarity per patch
            similarity_scores = torch.matmul(patch_token_norms, cls_token_norm) # Shape: (Num_Patches,)
            logger.info(f"Similarity scores shape: {similarity_scores.shape}")
        
        # --- Visualization for both raw attention weights and similarity scores ---
        num_patches = similarity_scores.shape[0] # This will be consistent now
        grid_height, grid_width = get_rectangular_grid_dims(num_patches)
        
        if grid_height * grid_width != num_patches: # Sanity check for the helper
            logger.warning(f"Could not form a perfect rectangular grid for {name} with {num_patches} patches. Skipping viz.")
            continue
        
        logger.info(f"Reshaping {num_patches} patches into a {grid_height}x{grid_width} grid.")
        attention_grid = similarity_scores.reshape(grid_height, grid_width)
        
        plt.figure(figsize=(grid_width * 0.5, grid_height * 0.5)) # Adjust figure size for better aspect ratio
        plt.imshow(attention_grid.numpy(), cmap='viridis')
        plt.title(f"{viz_title_prefix} - {name}")
        plt.axis('off')
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f"{name}_{viz_title_prefix.replace(' ', '_').lower()}.png"))
        plt.close()
    
    remove_hooks(handles) # Remove hooks after processing all attention maps
    logger.info(f"ViT attention maps saved to {save_dir}")


# --- ATS Token Visualization ---
ats_token_scores_storage = {}
ats_kept_indices_storage = {}

def get_ats_hook(name):
    """
    Returns a forward hook function to capture the output of an ATS module.
    Assumes ATS module output is (selected_tokens, keep_indices, scores).
    """
    def hook(module, input, output):
        # ATS module output: selected_tokens, keep_indices, scores
        selected_tokens, keep_indices, scores = output
        ats_token_scores_storage[name] = scores.detach().cpu() # (B, N_original_tokens)
        ats_kept_indices_storage[name] = keep_indices.detach().cpu() # (B, N_kept_tokens)
    return hook

def add_ats_hooks(model):
    """Adds hooks to ATS modules within the model to capture token suppression data."""
    handles = []
    logger = setup_logging()
    try:
        # Access SelfSupervisedViTWithATS.ats_modules (nn.ModuleList)
        base_model = model.module if hasattr(model, 'module') else model
        if hasattr(base_model, 'ats_modules') and base_model.ats_modules:
            for i, ats_mod in enumerate(base_model.ats_modules):
                handle = ats_mod.register_forward_hook(get_ats_hook(f'ats_module_{i}'))
                handles.append(handle)
            logger.info(f"Added ATS hooks to {len(base_model.ats_modules)} ATS modules.")
        else:
            logger.info("No ATS modules found in model to hook. This is expected for non-ATS models.")
    except AttributeError as e:
        logger.error(f"Could not add ATS hooks. Model structure error: {e}")
    except Exception as e:
        logger.error(f"An unexpected error occurred while adding ATS hooks: {e}")
    return handles

def visualize_ats_token_suppression(model, input_tensor, image_size, save_dir="ats_visualizations"):
    """
    Visualizes token importance scores and kept tokens from ATS modules.
    
    Args:
        model (nn.Module): The model containing ATS modules.
        input_tensor (torch.Tensor): Single image tensor (1, C, H, W).
        image_size (tuple): (H, W) of the original image for inferring patch grid.
        save_dir (str): Directory to save visualizations.
    """
    os.makedirs(save_dir, exist_ok=True)
    logger = setup_logging()
    model.eval()
    ats_token_scores_storage.clear()
    ats_kept_indices_storage.clear()
    handles = add_ats_hooks(model)

    if not handles:
        logger.info("No ATS hooks added, cannot visualize ATS. This is expected for non-ATS models.")
        return

    with torch.no_grad():
        _ = model(input_tensor)

    # Determine patch size from the model's backbone (assuming ViT-like structure for ATS)
    patch_size = None
    try:
        base_model = model.module if hasattr(model, 'module') else model
        # Try to get patch_size from ViT's patch_embed or similar
        if hasattr(base_model, 'backbone') and hasattr(base_model.backbone, 'patch_embed') and hasattr(base_model.backbone.patch_embed, 'patch_size'):
            patch_size = base_model.backbone.patch_embed.patch_size
            if isinstance(patch_size, tuple): patch_size = patch_size[0] # Assume square patches
        elif hasattr(base_model, 'patch_embed') and hasattr(base_model.patch_embed, 'patch_size'): # For models that might have it directly
            patch_size = base_model.patch_embed.patch_size
            if isinstance(patch_size, tuple): patch_size = patch_size[0]
    except AttributeError:
        logger.error("Could not determine patch size from model. Cannot visualize ATS scores on a grid. Ensure model has a 'patch_embed' or similar.")
        remove_hooks(handles)
        return

    if patch_size is None:
        logger.error("Patch size could not be determined. Skipping ATS visualization.")
        remove_hooks(handles)
        return

    num_patches_h_orig = image_size[0] // patch_size
    num_patches_w_orig = image_size[1] // patch_size
    expected_num_patches_orig = num_patches_h_orig * num_patches_w_orig

    for name, scores_batch in ats_token_scores_storage.items():
        # scores_batch is (B, N_original_tokens), take for single image
        scores = scores_batch[0] 
        logger.info(f"ATS scores for {name} shape: {scores.shape}")

        # Attempt to reshape scores to original grid if possible, otherwise use flexible grid
        if scores.shape[0] == expected_num_patches_orig:
            scores_grid_height, scores_grid_width = num_patches_h_orig, num_patches_w_orig
            logger.info(f"ATS scores {name} reshaped to original grid {scores_grid_height}x{scores_grid_width}.")
        else:
            # Use flexible grid for ATS visualization if original count doesn't match
            # This is likely due to previous ATS modules reducing tokens, and subsequent
            # ATS modules operating on that reduced set.
            scores_grid_height, scores_grid_width = get_rectangular_grid_dims(scores.shape[0])
            logger.warning(f"ATS scores from {name} ({scores.shape[0]} tokens) do not match original image patch count ({expected_num_patches_orig}). Reshaping to flexible grid: {scores_grid_height}x{scores_grid_width}.")

        if scores_grid_height * scores_grid_width != scores.shape[0]:
             logger.warning(f"Could not form a perfect rectangular grid for ATS scores from {name} with {scores.shape[0]} patches. Skipping scores viz.")
             continue # Skip scores viz if not rectangular

        scores_grid = scores.reshape(scores_grid_height, scores_grid_width).numpy()
        
        plt.figure(figsize=(scores_grid_width * 0.5, scores_grid_height * 0.5)) # Adjust figure size
        plt.imshow(scores_grid, cmap='hot', interpolation='nearest')
        plt.colorbar(label="Token Importance Score")
        plt.title(f"ATS Token Scores - {name}")
        plt.xticks(np.arange(scores_grid_width))
        plt.yticks(np.arange(scores_grid_height))
        plt.grid(True, which='both', color='gray', linewidth=0.5)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f"{name}_token_scores.png"))
        plt.close()

        # Optionally, visualize kept tokens if indices are available
        if name in ats_kept_indices_storage:
            kept_indices = ats_kept_indices_storage[name][0].numpy() # 1D array of kept indices
            
            # Create a mask on the same grid as the scores
            mask = np.zeros_like(scores.numpy(), dtype=float) # Use float for colormap
            mask[kept_indices] = 1.0 # Mark kept tokens
            mask_grid = mask.reshape(scores_grid_height, scores_grid_width)
            
            plt.figure(figsize=(scores_grid_width * 0.5, scores_grid_height * 0.5))
            plt.imshow(mask_grid, cmap='Greys', interpolation='nearest', vmin=0, vmax=1)
            plt.title(f"ATS Kept Tokens Mask - {name}")
            plt.xticks(np.arange(scores_grid_width))
            plt.yticks(np.arange(scores_grid_height))
            plt.grid(True, which='both', color='lightgray', linewidth=0.5)
            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, f"{name}_kept_tokens_mask.png"))
            plt.close()


    remove_hooks(handles) # Clean up hooks
    logger.info(f"ATS token visualizations saved to {save_dir}")


# --- Main execution block ---
def main():
    logger = setup_logging()
    parser = argparse.ArgumentParser(description="Visualize ViT attention maps and ATS token suppression.")
    parser.add_argument('--model_checkpoint_path', type=str, required=True,
                        help='Path to the model checkpoint (.pth file).')
    parser.add_argument('--model_config_path', type=str, required=True,
                        help='Path to the model configuration (.yaml file).')
    parser.add_argument('--image_path', type=str, required=True,
                        help='Path to the input image for visualization.')
    parser.add_argument('--output_dir', type=str, default='attention_maps_output',
                        help='Directory to save the visualization results.')
    parser.add_argument('--layer_to_viz', type=str, default='all',
                        help='Specific ViT layer(s) to visualize attention for. "all" for all, or comma-separated indices (e.g., "0,5,11").')
    parser.add_argument('--heads_to_viz', type=str, default='all', # Not directly used in current viz logic (averages heads)
                        help='Specific attention heads to visualize (e.g., "0,1" or "all"). Currently averages all heads.')
    parser.add_argument('--study_name', type=str, default='visualization',
                        help='Name for the study/run, affects output directory naming.')

    args = parser.parse_args()

    # Parse layer_to_viz
    if args.layer_to_viz.lower() == 'all':
        viz_layers = 'all'
    else:
        try:
            viz_layers = [int(x.strip()) for x in args.layer_to_viz.split(',')]
        except ValueError:
            logger.error(f"Invalid format for --layer_to_viz: {args.layer_to_viz}. Please use 'all' or comma-separated integers (e.g., '0,5,11').")
            return

    # Create specific output directory
    output_base_dir = os.path.join(args.output_dir, args.study_name)
    vit_output_dir = os.path.join(output_base_dir, "vit_attention_maps")
    ats_output_dir = os.path.join(output_base_dir, "ats_visualizations")
    os.makedirs(vit_output_dir, exist_ok=True)
    os.makedirs(ats_output_dir, exist_ok=True)
    logger.info(f"Saving visualizations to: {output_base_dir}")


    # Load the full configuration from the YAML file
    full_config = None 
    try:
        with open(args.model_config_path, 'r') as f:
            full_config = yaml.safe_load(f)
        logger.info(f"Loaded full configuration from {args.model_config_path}")
    except FileNotFoundError:
        logger.error(f"Model config file not found at {args.model_config_path}")
        return
    except yaml.YAMLError as e:
        logger.error(f"Error parsing model config YAML at {args.model_config_path}: {e}")
        return
    
    # Extract the 'model' sub-dictionary which contains architecture_class and other model parameters
    if 'model' not in full_config or not isinstance(full_config['model'], dict):
        logger.error("Configuration must contain a 'model' dictionary key.")
        return
    
    # This is the dictionary expected by load_model_for_evaluation as model_config_params
    model_config_params = full_config['model'] 

    # Check for 'architecture_class' within the extracted 'model' dictionary
    if 'architecture_class' not in model_config_params:
        logger.error("The 'model' section of the configuration must contain 'architecture_class' key.")
        return
    
    model_class_id = model_config_params['architecture_class']


    # Load model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    logger.info(f"Loading model '{model_class_id}' with checkpoint: {args.model_checkpoint_path}")
    
    model = None
    try:
        # Pass the extracted model_config_params (the 'model' sub-dictionary)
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

    # Load and preprocess image
    logger.info(f"Loading image from {args.image_path}")
    try:
        image = Image.open(args.image_path).convert("RGB")
    except FileNotFoundError:
        logger.error(f"Image not found at {args.image_path}")
        return
    except Exception as e:
        logger.error(f"Error loading image {args.image_path}: {e}")
        return

    # Determine image size from model_config_params or infer from model
    # Use model_config_params here, as image_size is part of the 'model' section in your YAML
    img_size = model_config_params.get('image_size')
    if img_size is None:
        # Attempt to get from model's patch_embed, common for ViT
        try:
            base_model = model.module if hasattr(model, 'module') else model
            if hasattr(base_model, 'backbone') and hasattr(base_model.backbone, 'patch_embed') and hasattr(base_model.backbone.patch_embed, 'img_size'):
                img_size = base_model.backbone.patch_embed.img_size
                if isinstance(img_size, int): img_size = (img_size, img_size) # Ensure tuple (H, W)
                logger.info(f"Inferred image size from model's patch_embed: {img_size}")
            else:
                img_size = (224, 224) # Common default for ViTs if not found
                logger.warning(f"Could not infer image_size from model or config. Using default: {img_size}")
        except AttributeError:
            img_size = (224, 224) # Fallback default
            logger.warning(f"Could not infer image_size from model. Using default: {img_size}")
    elif isinstance(img_size, int):
        img_size = (img_size, img_size) # Ensure tuple (H, W)

    transforms = get_transforms(image_size=img_size, is_train=False) 
    input_tensor = transforms(image).unsqueeze(0).to(device) # Add batch dimension

    # Call visualization functions
    logger.info(f"Starting ViT attention map visualization for image: {args.image_path}")
    visualize_vit_attention_per_block(model, input_tensor, image_size=img_size,
                                      save_dir=vit_output_dir, block_indices=viz_layers)

    # Check if the model is an ATS-enabled model by checking for 'ats_modules'
    is_ats_model = False
    try:
        base_model = model.module if hasattr(model, 'module') else model
        # Additionally check if 'ats' configuration exists and is not empty in the model_config_params
        if hasattr(base_model, 'ats_modules') and base_model.ats_modules and \
           'ats' in model_config_params and model_config_params['ats'] is not None:
            is_ats_model = True
    except Exception:
        pass # Ignore errors if attributes don't exist, it simply means it's not an ATS model

    if is_ats_model:
        logger.info(f"Starting ATS token suppression visualization for image: {args.image_path}")
        visualize_ats_token_suppression(model, input_tensor, image_size=img_size,
                                        save_dir=ats_output_dir)
    else:
        logger.info("Model does not appear to be an ATS-enabled model or ATS modules are empty. Skipping ATS visualization.")
    
    logger.info(f"All visualizations complete. Results saved in: {output_base_dir}")

if __name__ == "__main__":
    main()