import torch
import torch.nn as nn
from captum.attr import LayerAttribution
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import os
import argparse
import yaml

from src.utils import setup_logging
from src.evaluation.evaluate_model import load_model_for_evaluation
from src.data_processing.augmentations import get_transforms

# --- Helper to get rectangular grid dims ---
def get_rectangular_grid_dims(num_elements):
    """
    Finds two factors of num_elements that are as close to each other as possible,
    suitable for a rectangular grid. Prefers wider over taller if choices are equally close.
    """
    if num_elements == 0:
        return 0, 0
    
    sqrt_n = int(np.sqrt(num_elements))
    for i in range(sqrt_n, 0, -1):
        if num_elements % i == 0:
            return i, num_elements // i
    return 1, num_elements

# Global variables to store activations and gradients
_activations = None
_gradients = None

def _capture_activations_hook(model, input, output):
    """Hook to capture the output (activations) of the target layer."""
    global _activations
    _activations = output.detach()

def _capture_gradients_hook(model, grad_input, grad_output):
    """Hook to capture the gradients flowing into the target layer."""
    global _gradients
    _gradients = grad_output[0].detach()

# --- Grad-CAM for ViT Models (Manual Implementation) ---
def visualize_grad_cam_vit(model, input_tensor, target_class_idx, image_size, save_path="grad_cam_vit.png"):
    """
    Generates Grad-CAM for a ViT model using a manual hook-based approach.
    Args:
        model (nn.Module): The Vision Transformer model.
        input_tensor (torch.Tensor): Single image tensor (1, C, H, W), preprocessed.
        target_class_idx (int): Index of the target class for attribution.
        image_size (tuple): (H, W) of the original image for upsampling.
        save_path (str): Path to save the visualization.
    """
    logger = setup_logging()
    model.eval()
    
    input_tensor.requires_grad_(True)

    try:
        base_model = model.module if hasattr(model, 'module') else model
        if hasattr(base_model.backbone, 'norm'):
            target_layer = base_model.backbone.norm
            logger.info(f"Targeting the final backbone normalization layer (model.backbone.norm).")
        else:
            logger.error("Could not find model.backbone.norm. Manual Grad-CAM requires a specific target layer.")
            return
    except AttributeError as e:
        logger.error(f"Error finding target layer: {e}")
        return

    global _activations, _gradients
    _activations = None
    _gradients = None

    fwd_handle = target_layer.register_forward_hook(_capture_activations_hook)
    bwd_handle = target_layer.register_full_backward_hook(_capture_gradients_hook)

    output = model(input_tensor)
    
    if target_class_idx >= output.size(-1):
        logger.error(f"Target class index {target_class_idx} is out of bounds for model output shape {output.size()}.")
        fwd_handle.remove()
        bwd_handle.remove()
        return

    target_score = output[:, target_class_idx]
    
    model.zero_grad()
    target_score.backward(torch.ones_like(target_score), retain_graph=True)

    fwd_handle.remove()
    bwd_handle.remove()

    if _activations is None or _gradients is None:
        logger.error("Failed to capture activations or gradients. Check target layer and hook registration.")
        return

    activations = _activations[0]
    gradients = _gradients[0]

    logger.info(f"Captured activations shape: {activations.shape}")
    logger.info(f"Captured gradients shape: {gradients.shape}")

    if activations.shape[0] > 1:
        patch_activations = activations[1:] 
        patch_gradients = gradients[1:]
        logger.info(f"Patch activations shape: {patch_activations.shape}")
        logger.info(f"Patch gradients shape: {patch_gradients.shape}")
    else:
        logger.warning("Only CLS token found in activations. Cannot perform spatial patch visualization.")
        return

    weights = torch.mean(patch_gradients, dim=1)

    cam_per_patch = weights.unsqueeze(1) * patch_activations
    cam_per_patch = cam_per_patch.sum(dim=1)
    cam_per_patch = torch.relu(cam_per_patch)
    
    num_patches = cam_per_patch.shape[0]
    logger.info(f"Computed {num_patches} CAM scores per patch.")

    grid_height, grid_width = get_rectangular_grid_dims(num_patches)
    try:
        cam_grid = cam_per_patch.reshape(grid_height, grid_width)
        attribution_for_interp = cam_grid.unsqueeze(0).unsqueeze(0)
    except RuntimeError as e:
        logger.error(f"Error reshaping CAM to grid (num_patches={num_patches}, grid_dims=({grid_height}, {grid_width})): {e}. Cannot generate heatmap.")
        return

    # --- FIX: Removed align_corners=False ---
    upsampled_attribution = LayerAttribution.interpolate(attribution_for_interp, 
                                                         image_size,
                                                         interpolate_mode='bilinear') 
    
    upsampled_attribution = upsampled_attribution.squeeze().cpu().detach().numpy()
    
    upsampled_attribution = np.maximum(upsampled_attribution, 0)
    if upsampled_attribution.max() > 0:
        upsampled_attribution = upsampled_attribution / upsampled_attribution.max()
    logger.info(f"Upsampled attribution shape: {upsampled_attribution.shape}")

    original_image = input_tensor.squeeze(0).permute(1, 2, 0).cpu().detach().numpy()
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    original_image = std * original_image + mean
    original_image = np.clip(original_image, 0, 1)

    fig, axs = plt.subplots(1, 2, figsize=(10, 5))
    axs[0].imshow(original_image)
    axs[0].set_title("Original Image")
    axs[0].axis('off')
    
    axs[1].imshow(original_image)
    axs[1].imshow(upsampled_attribution, cmap='jet', alpha=0.5)
    axs[1].set_title(f"ViT Grad-CAM (Class {target_class_idx})")
    axs[1].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path)
    logger.info(f"ViT Grad-CAM saved to {save_path}")
    plt.close(fig)


# --- Grad-CAM for CNN Models (Fixing align_corners here too) ---
def visualize_grad_cam_cnn(model, input_tensor, target_class_idx, target_cnn_layer, image_size, save_path="grad_cam_cnn.png"):
    """
    Generates Grad-CAM for a CNN model.
    Args:
        model (nn.Module): The CNN model.
        input_tensor (torch.Tensor): Single image tensor (1, C, H, W), preprocessed.
        target_class_idx (int): Index of the target class for attribution.
        target_cnn_layer (nn.Module): The specific CNN layer to target for Grad-CAM (e.g., model.backbone.layer4).
        image_size (tuple): (H, W) of the original image for upsampling.
        save_path (str): Path to save the visualization.
    """
    logger = setup_logging()
    model.eval()
    if not input_tensor.requires_grad:
        input_tensor.requires_grad = True 

    if not isinstance(target_cnn_layer, torch.nn.Module):
        logger.error("target_cnn_layer must be a PyTorch nn.Module instance (e.g., model.backbone.layer4[-1]), not its name.")
        return

    layer_gc = LayerGradCam(model, target_cnn_layer)
    attribution = layer_gc.attribute(input_tensor, target=target_class_idx, attribute_to_layer_input=False, relu_attributions=True)
    
    logger.info(f"Raw attribution shape from LayerGradCam for CNN: {attribution.shape}")

    # --- FIX: Removed align_corners=False ---
    upsampled_attribution = LayerAttribution.interpolate(attribution, 
                                                         image_size,
                                                         interpolate_mode='bilinear')
    upsampled_attribution = upsampled_attribution.squeeze().cpu().detach().numpy()

    upsampled_attribution = np.maximum(upsampled_attribution, 0)
    if upsampled_attribution.max() > 0:
        upsampled_attribution = upsampled_attribution / upsampled_attribution.max()
    logger.info(f"Upsampled attribution shape: {upsampled_attribution.shape}")

    original_image = input_tensor.squeeze(0).permute(1, 2, 0).cpu().detach().numpy()
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    original_image = std * original_image + mean
    original_image = np.clip(original_image, 0, 1)

    fig, axs = plt.subplots(1, 2, figsize=(10, 5))
    axs[0].imshow(original_image)
    axs[0].set_title("Original Image")
    axs[0].axis('off')
    
    axs[1].imshow(original_image)
    axs[1].imshow(upsampled_attribution, cmap='jet', alpha=0.5)
    axs[1].set_title(f"LayerGradCAM (Class {target_class_idx})")
    axs[1].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path)
    logger.info(f"CNN Grad-CAM saved to {save_path}")
    plt.close(fig)

# --- Main execution block (Unchanged) ---
def main():
    logger = setup_logging()
    parser = argparse.ArgumentParser(description="Generate Grad-CAM visualizations for ViT or CNN models.")
    parser.add_argument('--model_checkpoint_path', type=str, required=True,
                        help='Path to the model checkpoint (.pth file).')
    parser.add_argument('--model_config_path', type=str, required=True,
                        help='Path to the model configuration (.yaml file).')
    parser.add_argument('--image_path', type=str, required=True,
                        help='Path to the input image for visualization.')
    parser.add_argument('--output_dir', type=str, default='grad_cam_output',
                        help='Directory to save the Grad-CAM visualization results.')
    parser.add_argument('--study_name', type=str, default='grad_cam_viz',
                        help='Name for the study/run, affects output directory naming.')
    parser.add_argument('--target_class_idx', type=int, required=True,
                        help='Index of the target class for which to generate Grad-CAM (e.g., 0, 1, ...).')
    parser.add_argument('--vit_block_index', type=int, default=-1,
                        help='(For ViT models) Index of the ViT block to target for Grad-CAM. -1 for the last block.')
    parser.add_argument('--cnn_target_layer_name', type=str, default=None,
                        help='(For CNN models) Name of the target layer within the model (e.g., "backbone.layer4").')
    
    args = parser.parse_args()

    output_base_dir = os.path.join(args.output_dir, args.study_name)
    os.makedirs(output_base_dir, exist_ok=True)
    logger.info(f"Saving Grad-CAM visualizations to: {output_base_dir}")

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
    
    if 'model' not in full_config or not isinstance(full_config['model'], dict):
        logger.error("Configuration must contain a 'model' dictionary key.")
        return
    
    model_config_params = full_config['model'] 

    if 'architecture_class' not in model_config_params:
        logger.error("The 'model' section of the configuration must contain 'architecture_class' key.")
        return
    
    model_class_id = model_config_params['architecture_class']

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

    logger.info(f"Loading image from {args.image_path}")
    try:
        image = Image.open(args.image_path).convert("RGB")
    except FileNotFoundError:
        logger.error(f"Image not found at {args.image_path}")
        return
    except Exception as e:
        logger.error(f"Error loading image {args.image_path}: {e}")
        return

    img_size = model_config_params.get('image_size')
    if img_size is None:
        try:
            base_model = model.module if hasattr(model, 'module') else model
            if hasattr(base_model, 'backbone') and hasattr(base_model.backbone, 'patch_embed') and hasattr(base_model.backbone.patch_embed, 'img_size'):
                img_size = base_model.backbone.patch_embed.img_size
                if isinstance(img_size, int): img_size = (img_size, img_size)
                logger.info(f"Inferred image size from model's patch_embed: {img_size}")
            else:
                img_size = (224, 224) 
                logger.warning(f"Could not infer image_size from model or config. Using default: {img_size}")
        except AttributeError:
            img_size = (224, 224)
            logger.warning(f"Could not infer image_size from model. Using default: {img_size}")
    elif isinstance(img_size, int):
        img_size = (img_size, img_size)

    transforms = get_transforms(image_size=img_size, is_train=False) 
    input_tensor = transforms(image).unsqueeze(0).to(device)


    is_vit = "vit" in model_class_id.lower() or "transformer" in model_class_id.lower()
    
    if is_vit:
        logger.info(f"Model identified as ViT. Generating Grad-CAM.")
        output_file_name = f"grad_cam_vit_manual_class_{args.target_class_idx}.png" 
        visualize_grad_cam_vit(model, input_tensor, args.target_class_idx, image_size=img_size,
                               save_path=os.path.join(output_base_dir, output_file_name))
    else:
        logger.info(f"Model identified as CNN. Generating Grad-CAM.")
        target_cnn_layer = None
        if args.cnn_target_layer_name:
            try:
                base_model = model.module if hasattr(model, 'module') else model
                parts = args.cnn_target_layer_name.split('.')
                current_layer = base_model
                for part in parts:
                    if hasattr(current_layer, part):
                        current_layer = getattr(current_layer, part)
                    else:
                        logger.error(f"Layer part '{part}' not found in {args.cnn_target_layer_name}.")
                        target_cnn_layer = None
                        break
                target_cnn_layer = current_layer
                if not isinstance(target_cnn_layer, torch.nn.Module):
                    logger.error(f"Resolved target layer '{args.cnn_target_layer_name}' is not an nn.Module. Found: {type(target_cnn_layer)}")
                    target_cnn_layer = None
            except Exception as e:
                logger.error(f"Failed to find CNN target layer '{args.cnn_target_layer_name}': {e}")
                target_cnn_layer = None
        
        if target_cnn_layer is None:
            logger.warning("CNN target layer not explicitly provided or resolved. Attempting to use a common default like 'backbone.layer4' (last convolutional block in many ResNets).")
            try:
                base_model = model.module if hasattr(model, 'module') else model
                if hasattr(base_model, 'backbone') and hasattr(base_model.backbone, 'layer4'):
                    target_cnn_layer = base_model.backbone.layer4[-1] 
                    logger.info("Using 'model.backbone.layer4[-1]' as default CNN target layer.")
                elif hasattr(base_model, 'backbone') and hasattr(base_model.backbone, 'conv_head'):
                    target_cnn_layer = base_model.backbone.conv_head
                    logger.info("Using 'model.backbone.conv_head' as default CNN target layer.")
                else:
                    logger.error("Could not find a default CNN target layer (e.g., layer4 or conv_head) in the backbone. Please specify via --cnn_target_layer_name.")
                    return 
            except AttributeError as e:
                 logger.error(f"Failed to find default CNN target layer: {e}. Please specify via --cnn_target_layer_name.")
                 return 


        if target_cnn_layer:
            output_file_name = f"grad_cam_cnn_{target_cnn_layer.__class__.__name__}_class_{args.target_class_idx}.png"
            visualize_grad_cam_cnn(model, input_tensor, args.target_class_idx, target_cnn_layer=target_cnn_layer,
                                   image_size=img_size, save_path=os.path.join(output_base_dir, output_file_name))
        else:
            logger.error("No suitable CNN target layer found or specified. Skipping CNN Grad-CAM.")

    logger.info(f"Grad-CAM visualization complete. Results saved in: {output_base_dir}")

if __name__ == "__main__":
    main()