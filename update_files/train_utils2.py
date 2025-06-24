#train_utils2.py

import torch
import os
import shutil

def save_checkpoint(state, is_best, filename='checkpoint.pth.tar', best_filename='model_best.pth.tar'):
    torch.save(state, filename)
    if is_best:
        shutil.copyfile(filename, best_filename)
        print(f"Saved new best model to {best_filename}")

def load_pretrained_weights(model, checkpoint_path, module_key='backbone_state_dict'):
    """
    Loads pretrained weights into the model, specifically the backbone.
    Handles DataParallel wrapped models.
    """
    if not os.path.exists(checkpoint_path):
        print(f"Warning: Pretrained checkpoint not found at {checkpoint_path}")
        return model

    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    pretrained_dict = checkpoint.get(module_key, checkpoint.get('state_dict', checkpoint.get('model_state_dict')))

    if not pretrained_dict:
        print(f"Warning: Key '{module_key}' (or alternatives) not found in checkpoint {checkpoint_path}")
        return model
        
    model_dict = model.state_dict()

    # 1. Filter out unnecessary keys (e.g. if pretrained model had a different head)
    # This part is crucial if loading from a model saved with a different final layer
    # or if the CDSP pretraining saved the whole CDSP model instead of just the backbone.
    # Our `cdsp_pretrain.py` saves `backbone_state_dict`, so this should be fine.
    
    # If loading backbone weights into SelfSupervisedViTWithATS.backbone
    # We need to make sure keys match. The saved `backbone_state_dict` should directly map.
    # Example: if saved keys are "block.0..." and model keys are "backbone.block.0...", adjust.
    
    # Heuristic to strip "module." prefix if checkpoint was saved from DataParallel
    if all(key.startswith('module.') for key in pretrained_dict.keys()):
        print("Stripping 'module.' prefix from pretrained_dict keys.")
        pretrained_dict = {k[len('module.'):]: v for k, v in pretrained_dict.items()}

    # Heuristic to strip "backbone." prefix if the model receiving weights already has a 'backbone' attribute
    # and the saved dict also has keys starting with 'backbone.'
    # This depends on how the SelfSupervisedViTWithATS is structured and how CDSP saved weights.
    # If we saved `cdsp_model.module.backbone.state_dict()`, the keys are already for the backbone.
    # If we load into `target_model.backbone`, then no prefix needed for pretrained_dict.

    final_pretrained_dict = {}
    for k, v in pretrained_dict.items():
        # If `model` is the full `SelfSupervisedViTWithATS`, and `pretrained_dict` is for its `backbone`
        model_key = f"backbone.{k}" # Prepend "backbone."
        if model_key in model_dict and model_dict[model_key].shape == v.shape:
            final_pretrained_dict[model_key] = v
        elif k in model_dict and model_dict[k].shape == v.shape: # Direct match (e.g. loading into backbone directly)
             final_pretrained_dict[k] = v
        else:
            print(f"Skipping key {k} from pretrained checkpoint due to mismatch.")
            
    model_dict.update(final_pretrained_dict)
    model.load_state_dict(model_dict, strict=False) # strict=False to allow loading partial (e.g. just backbone)
    print(f"Loaded {len(final_pretrained_dict)} weights from {checkpoint_path}")
    return model

# TODO: Add more utilities like learning rate schedulers setup, etc.