import torch
import os
import shutil
import logging # Import logging

# Get a logger instance. This will typically be configured by setup_logging in main scripts.
# If this file is used standalone, it will fall back to basic logging.
logger = logging.getLogger(__name__)

def save_checkpoint(state, is_best, filename='checkpoint.pth', best_filename=None):
    """
    Saves training checkpoint.
    Args:
        state (dict): Dictionary containing model, optimizer, scheduler states, epoch, etc.
        is_best (bool): True if this is the best model so far based on validation metric.
        filename (str): Base filename for the current checkpoint (e.g., 'model_epoch_XX.pth').
                        This file is always saved.
        best_filename (str, optional): Full path where the 'best' model checkpoint should be saved.
                                       If is_best is True and this is provided, the current checkpoint
                                       will be copied to this path.
    """
    # Always save the current checkpoint to 'filename'
    torch.save(state, filename)
    logger.info(f"Checkpoint saved locally to {filename}")

    # If this is the best model, also save a copy to the designated best_filename path
    if is_best:
        if best_filename is None:
            # Fallback if best_filename is not explicitly provided, derive from filename
            best_filename = filename.replace('.pth', '_best.pth')

        try:
            # Ensure the directory for the best_filename exists
            os.makedirs(os.path.dirname(best_filename), exist_ok=True)
            shutil.copyfile(filename, best_filename)
            logger.info(f"Saved new best model to {best_filename}")
        except Exception as e:
            logger.error(f"Error copying best checkpoint to {best_filename}: {e}")

def load_pretrained_weights(model, checkpoint_path, module_key='model_state_dict', main_logger=None):
    """
    Loads pretrained weights into the model.
    Handles DataParallel wrapped models and common key mismatches.

    Args:
        model (nn.Module): The model to load weights into.
        checkpoint_path (str): Path to the .pth checkpoint file.
        module_key (str): The key in the checkpoint dictionary that holds the model's state_dict.
                          (e.g., 'model_state_dict', 'state_dict', 'backbone_state_dict')
        main_logger (logging.Logger, optional): The primary logger instance from the main script.
                                                If None, a basic logger will be used.
    Returns:
        nn.Module: The model with loaded weights.
    """
    if main_logger is None:
        current_logger = logger # Use the module's logger if no main_logger provided
        current_logger.setLevel(logging.INFO)
        if not current_logger.handlers: # Ensure there's at least one handler for output
            handler = logging.StreamHandler()
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            handler.setFormatter(formatter)
            current_logger.addHandler(handler)
    else:
        current_logger = main_logger


    if not os.path.exists(checkpoint_path):
        current_logger.error(f"Checkpoint file not found at: {checkpoint_path}")
        return model

    current_logger.info(f"Loading pretrained weights from: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location='cpu') # Load to CPU first

    # Extract the state_dict from the checkpoint
    # Prioritize the specified module_key, then common alternatives
    pretrained_dict = checkpoint.get(module_key)
    if pretrained_dict is None:
        # Fallback for common keys
        pretrained_dict = checkpoint.get('state_dict')
    if pretrained_dict is None:
        pretrained_dict = checkpoint.get('model_state_dict')
    if pretrained_dict is None and 'epoch' in checkpoint: # If it's a full checkpoint but no explicit model_state_dict key
        pretrained_dict = checkpoint # Assume the checkpoint itself is the state_dict if it has 'epoch'

    if not pretrained_dict:
        current_logger.warning(f"No state_dict found with key '{module_key}' or common alternatives in checkpoint {checkpoint_path}")
        return model

    # Create a clean state_dict without 'module.' prefix if it was saved from DataParallel
    # and adapt to target model's expected keys
    target_state_dict = model.state_dict()
    new_pretrained_dict = {}

    for k, v in pretrained_dict.items():
        # Remove 'module.' prefix from checkpoint keys if present
        if k.startswith('module.'):
            k = k[len('module.'):]

        # Handle specific case for ViT (timm models are often wrapped)
        # If the target model has a `backbone` attribute and the key starts with 'backbone.'
        # This handles cases where pre-trained model was saved as `model.backbone.state_dict()`
        # and fine-tune model is `SelfSupervisedViTWithATS` with `self.backbone`.
        # The key should already match.

        # If the checkpoint key still has an *extra* 'backbone.' like `backbone.backbone.xxx`
        # but the current model expects `backbone.xxx`
        if k.startswith('backbone.backbone.'):
            adjusted_k = 'backbone.' + k[len('backbone.backbone.'):]
            if adjusted_k in target_state_dict and target_state_dict[adjusted_k].shape == v.shape:
                new_pretrained_dict[adjusted_k] = v
                continue # Move to next key
        
        # Direct match or if `backbone.` needs to be added (less common if `module_key` points to backbone)
        # For SelfSupervisedViTWithATS, it has a `self.backbone` attribute.
        # If `module_key` was `model_state_dict` and it contains keys for the full CDSPModule,
        # then we are trying to load the CDSPModule's state dict into the fine-tune model.
        # The keys `backbone.patch_embed.proj.weight` etc. should already match if CDSP module's state dict is loaded.

        # If it's `cdsp_pretrained_epoch_100.pth`, it saved the full `cdsp_model` state_dict.
        # So keys will be `backbone.backbone.patch_embed...`, `head.fc.weight`, `projection_head.0.weight` etc.
        # Your `SelfSupervisedViTWithATS` only has `backbone` and `head`. It does NOT have `projection_head` directly.
        # And its `backbone` is the timm model directly. So its keys will be `backbone.patch_embed...`.

        # Let's align the keys from pretrain (cdsp_model) to finetune (SelfSupervisedViTWithATS)
        # Checkpoint keys: `backbone.backbone.patch_embed.proj.weight` (from CDSPModule.backbone.backbone)
        # Target model keys: `backbone.patch_embed.proj.weight` (from SelfSupervisedViTWithATS.backbone)
        if k.startswith('backbone.'): # This means the key is for the backbone within the CDSPModule
            # Remove the first 'backbone.' prefix if it's there
            key_without_cdsp_backbone_prefix = k[len('backbone.'):]
            # Now, prepend the fine-tune model's `backbone.` prefix
            final_key = f"backbone.{key_without_cdsp_backbone_prefix}"
            if final_key in target_state_dict and target_state_dict[final_key].shape == v.shape:
                new_pretrained_dict[final_key] = v
            else:
                # If it's not a backbone key, or doesn't match, try direct match
                if k in target_state_dict and target_state_dict[k].shape == v.shape:
                    new_pretrained_dict[k] = v
                else:
                    current_logger.debug(f"Skipping key {k} from pretrained checkpoint due to mismatch (after prefix handling).")
        else: # Direct match for other keys (like 'head.fc.weight')
            if k in target_state_dict and target_state_dict[k].shape == v.shape:
                new_pretrained_dict[k] = v
            else:
                current_logger.debug(f"Skipping key {k} from pretrained checkpoint due to mismatch (direct).")

    # Load the filtered and adjusted state dictionary
    try:
        # Use strict=False to ignore keys that are not present in the model or have shape mismatches
        model.load_state_dict(new_pretrained_dict, strict=False)
        current_logger.info("Pretrained weights loaded successfully (strict=False).")

        # Log which keys were missing or unexpected *after* loading
        model_keys = set(target_state_dict.keys())
        loaded_keys = set(new_pretrained_dict.keys())
        
        missing_keys = model_keys - loaded_keys
        unexpected_keys = loaded_keys - model_keys # These are keys in new_pretrained_dict but not in target_state_dict (should be empty with strict=False)

        if missing_keys:
            current_logger.warning(f"Missing keys in model state_dict (not loaded from checkpoint): {missing_keys}")
        if unexpected_keys:
            current_logger.warning(f"Unexpected keys in checkpoint state_dict (not present in model): {unexpected_keys}")

    except Exception as e:
        current_logger.error(f"Critical error during load_state_dict: {e}")
        current_logger.warning("Failed to load pretrained weights due to critical error. Model will train from scratch (or timm default if applicable).")

    return model
