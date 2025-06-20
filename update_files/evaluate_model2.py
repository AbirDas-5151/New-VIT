import torch
import os
import yaml
import numpy as np
import json
from tqdm import tqdm
import importlib

from src.data_processing.data_loader import get_data_loaders
from src.evaluation.metrics import calculate_metrics, get_optimal_threshold_j_statistic
from src.evaluation.statistical_tests import calculate_confidence_interval
from src.utils import setup_logging

import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)

# Configure logging for this module
logger = setup_logging(os.path.join("./logs/", 'evaluate_model.log'))

# NEW: Mapping for architecture_class to module path
MODEL_MODULE_MAP = {
    "SelfSupervisedViTWithATS": "src.models.custom_vit_ats",
    "ResNetWithATS": "src.models.custom_resnet_ats",
    "BaselineResNet": "src.baselines.baseline_models",
    "BaselineDenseNet": "src.baselines.baseline_models",
    "BaselineViT": "src.baselines.baseline_models",
}

def _get_model_class(model_class_name: str):
    """
    Dynamically loads a model class from its specified module path using MODEL_MODULE_MAP.
    """
    module_path = MODEL_MODULE_MAP.get(model_class_name)
    if not module_path:
        raise ValueError(
            f"Unknown model architecture class: '{model_class_name}'. "
            f"Please add it to the MODEL_MODULE_MAP in evaluate_model.py (or relevant utility file)."
        )

    try:
        module = importlib.import_module(module_path)
        model_class = getattr(module, model_class_name)
        return model_class
    except (ImportError, AttributeError) as e:
        raise RuntimeError(
            f"Could not load model class '{model_class_name}' from module '{module_path}'. "
            f"Error: {e}. Please ensure the module path is correct and the class name matches."
        )


def load_model_for_evaluation(model_config_params, model_class_identifier, checkpoint_path, device):
    """
    Loads a model for evaluation based on its configuration and checkpoint.
    Args:
        model_config_params (dict): Dictionary of parameters for model initialization
                                   (e.g., name, num_classes, ats_config, etc.).
        model_class_identifier (str): String to identify the model class
                                     (e.g., 'SelfSupervisedViTWithATS', 'BaselineResNet').
        checkpoint_path (str): Path to the model checkpoint (.pth file).
        device (torch.device): Device to load the model onto.
    Returns:
        torch.nn.Module or None: The loaded model, or None if loading fails.
    """
    
    if not checkpoint_path or not os.path.exists(checkpoint_path):
        logger.error(f"Checkpoint path {checkpoint_path} not found or not provided.")
        return None
    
    # --- Load Checkpoint ONCE and Extract State Dict ---
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    logger.info(f"Loaded checkpoint from {checkpoint_path}")

    # Determine if the checkpoint contains a wrapper dictionary or just the state_dict
    if isinstance(checkpoint, dict) and ('model_state_dict' in checkpoint or 'state_dict' in checkpoint):
        state_dict = checkpoint.get('model_state_dict') or checkpoint.get('state_dict')
    elif isinstance(checkpoint, dict) and any(k.endswith('.weight') or k.endswith('.bias') for k in checkpoint.keys()):
        state_dict = checkpoint
    else:
        state_dict = checkpoint

    if state_dict is None:
        logger.error(f"Could not extract a state_dict from checkpoint: {checkpoint_path}. Check its content and format.")
        return None

    # --- Infer num_classes from checkpoint if not reliably in model_config_params ---
    # This part is crucial as num_classes is a direct argument for ResNetWithATS
    if 'disease_labels' in checkpoint and 'num_classes' not in model_config_params:
        model_config_params['num_classes'] = len(checkpoint['disease_labels'])
    elif 'num_classes' not in model_config_params:
        logger.error("Cannot determine num_classes for model instantiation. Not in config or checkpoint.")
        return None

    # --- Model Instantiation based on identifier using the new helper ---
    model = None
    try:
        ModelClass = _get_model_class(model_class_identifier) # Get the class dynamically
        
        # Instantiate the model with appropriate parameters based on the class
        # Ensure that model_config_params contains all necessary keys for the constructor
        if model_class_identifier == 'SelfSupervisedViTWithATS':
            model = ModelClass(
                model_name=model_config_params.get('name', 'vit_base_patch16_224'),
                num_classes=model_config_params['num_classes'],
                pretrained=model_config_params.get('pretrained_timm', False),
                ats_suppression_ratio=model_config_params.get('ats', {}).get('suppression_ratio', 0.5),
                ats_locations=model_config_params.get('ats', {}).get('locations', []),
                global_pool=model_config_params.get('global_pool', 'cls')
            )
        elif model_class_identifier == 'ResNetWithATS':
            # FIX: Pass the entire model_config_params as 'config'
            # and 'num_classes' as a separate argument.
            # 'model_name' and 'pretrained' are handled internally by ResNetWithATS from 'config'.
            model = ModelClass(
                config=model_config_params, # Pass the full config dictionary
                num_classes=model_config_params['num_classes'] # Pass num_classes separately
            )
        elif model_class_identifier in ['BaselineResNet', 'BaselineDenseNet', 'BaselineViT']:
            # These baseline models have simpler constructors
            model_args = {
                'model_name': model_config_params.get('name'),
                'num_classes': model_config_params['num_classes'],
                'pretrained': model_config_params.get('pretrained_timm', False),
            }
            # The 'global_pool' argument is only applicable and accepted by BaselineViT.
            # Conditionally add it to the arguments passed to the model constructor.
            if model_class_identifier == 'BaselineViT':
                model_args['global_pool'] = model_config_params.get('global_pool', 'cls')
            
            # Instantiate the model by unpacking the prepared dictionary of arguments.
            model = ModelClass(**model_args)

        else:
            logger.error(f"Unknown model_class_identifier: {model_class_identifier}. Cannot instantiate model.")
            return None

    except Exception as e:
        logger.error(f"Error during model instantiation for {model_class_identifier}: {e}")
        return None


    # --- Handle DataParallel prefix 'module.' if model was saved from DataParallel wrapper ---
    is_currently_dp = isinstance(model, torch.nn.DataParallel)
    is_saved_dp = all(k.startswith('module.') for k in state_dict.keys())

    if is_saved_dp and not is_currently_dp:
        from collections import OrderedDict
        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            name = k[7:] # remove `module.`
            new_state_dict[name] = v
        state_dict = new_state_dict
    elif not is_saved_dp and is_currently_dp:
        logger.warning("Model is DataParallel but checkpoint is not. Loading into model.module if possible, or expect errors.")
        pass

    # --- Load state_dict into the model ---
    try:
        model.load_state_dict(state_dict, strict=True)
        logger.info(f"Successfully loaded model weights from {checkpoint_path}")
    except RuntimeError as e:
        logger.error(f"Error loading state_dict: {e}. Check model architecture and checkpoint compatibility.")
        logger.info("Attempting to load with strict=False as a fallback (may indicate issues).")
        try:
            model.load_state_dict(state_dict, strict=False)
            logger.info(f"Successfully loaded model weights from {checkpoint_path} with strict=False.")
        except Exception as e2:
            logger.error(f"Failed to load state_dict even with strict=False: {e2}")
            return None

    model.to(device)
    model.eval()
    return model


def evaluate_model_on_test_set(model_config, model_class_identifier, checkpoint_path, test_loader_config, device, output_dir, eval_run_name="eval_results"):
    """
    Main function to evaluate a trained model on a test set.
    Args:
        model_config (dict): Configuration dictionary for the model architecture.
        model_class_identifier (str): String to identify the model class for instantiation.
        checkpoint_path (str): Path to the trained model checkpoint.
        test_loader_config (dict): Configuration for creating the test data loader.
                                   (dataset_name, data_config, batch_size, image_size, etc.)
        device (torch.device): PyTorch device.
        output_dir (str): Directory to save the JSON results.
        eval_run_name (str): Name for the output JSON file.
    Returns:
        dict or None: Dictionary of evaluation metrics, or None if evaluation fails.
    """
    logger.info(f"--- Starting Evaluation: {eval_run_name} ---")
    logger.info(f"Model Class: {model_class_identifier}, Checkpoint: {checkpoint_path}")
    logger.info(f"Test Loader Config: {test_loader_config}")

    # --- Load Model ---
    model = load_model_for_evaluation(
        model_config_params=model_config,
        model_class_identifier=model_class_identifier,
        checkpoint_path=checkpoint_path,
        device=device
    )
    if model is None:
        logger.error("Model loading failed. Aborting evaluation.")
        return None

    # --- Load Test Data ---
    if 'image_size' not in test_loader_config or test_loader_config['image_size'] is None:
         test_loader_config['image_size'] = model_config.get('image_size', 224)

    test_image_dir_path = test_loader_config['data_config'].get('test_image_dir')
    if not test_image_dir_path:
        test_image_dir_path = test_loader_config['data_config'].get('official_test_image_dir')
    if not test_image_dir_path:
        test_image_dir_path = test_loader_config['data_config'].get('val_image_dir')
    if not test_image_dir_path:
        test_image_dir_path = test_loader_config['data_config'].get('train_image_dir')
    
    if not test_image_dir_path:
        logger.error("Error: No valid test_image_dir, official_test_image_dir, val_image_dir, or train_image_dir found in data_config.")
        return None

    temp_loader_for_eval, _, _, disease_labels = get_data_loaders(
        dataset_name=test_loader_config['dataset_name'],
        train_csv=test_loader_config['data_config']['test_list_csv'],
        val_csv=None,
        train_image_dir=test_image_dir_path,
        val_image_dir=None,
        batch_size=test_loader_config['batch_size'],
        image_size=test_loader_config['image_size'],
        num_workers=test_loader_config.get('num_workers', 4),
        self_supervised=False,
        label_smoothing_epsilon=0.0,
        chexpert_uncertainty_mode=test_loader_config.get('chexpert_uncertainty_mode', 'ignore'),
        nih_disease_labels=test_loader_config.get('nih_disease_labels'),
        chexpert_disease_labels_subset=test_loader_config.get('chexpert_disease_labels_subset')
    )
    test_loader = temp_loader_for_eval
    
    if test_loader is None:
        logger.error("Failed to create test data loader.") # Corrected indentation here
        return None

    logger.info(f"Test data loaded. Num classes: {len(disease_labels)}. Labels: {disease_labels}")
    
    # --- Inference Loop ---
    all_preds_probs = []
    all_targets = []
    model.eval()
    
    use_amp_eval = test_loader_config.get('use_amp_eval', True)

    progress_bar = tqdm(test_loader, desc="Evaluating on Test Set", leave=False)
    with torch.no_grad():
        for images, labels in progress_bar:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            
            with torch.cuda.amp.autocast(enabled=use_amp_eval):
                outputs = model(images)
            
            preds_probs = torch.sigmoid(outputs)
            all_preds_probs.append(preds_probs.cpu().numpy())
            all_targets.append(labels.cpu().numpy())

    all_preds_probs = np.concatenate(all_preds_probs, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)

    # NEW CODE START: Save raw predictions and targets for ROC curves
    raw_outputs_dir = os.path.join(output_dir, 'raw_outputs')
    os.makedirs(raw_outputs_dir, exist_ok=True)

    preds_path = os.path.join(raw_outputs_dir, f'{eval_run_name}_preds.npy')
    targets_path = os.path.join(raw_outputs_dir, f'{eval_run_name}_targets.npy')

    np.save(preds_path, all_preds_probs)
    np.save(targets_path, all_targets)
    logger.info(f"Saved raw predictions to {preds_path}")
    logger.info(f"Saved raw targets to {targets_path}")
    # NEW CODE END

    # --- Calculate Metrics ---
    eval_threshold_strategy = model_config.get('evaluation_threshold', 0.5)
    
    logger.info(f"Calculating metrics using threshold strategy: {eval_threshold_strategy}")
    results = calculate_metrics(all_targets, all_preds_probs, disease_labels, threshold=eval_threshold_strategy, detailed=True)
    
    # --- Calculate Confidence Intervals for key metrics (e.g., Macro AUC) ---
    if 'auc_per_class' in results:
        auc_scores_for_ci = [auc for auc in results['auc_per_class'] if not np.isnan(auc)]
        if auc_scores_for_ci:
            ci_auc_macro_on_classes = calculate_confidence_interval(auc_scores_for_ci, method='bootstrap')
            results['auc_macro_ci_on_classes_95'] = list(ci_auc_macro_on_classes)

    logger.info("--- Evaluation Metrics ---")
    for key, value in results.items():
        if key not in ['pr_curves', 'roc_curves', 'disease_labels', 'optimal_thresholds_per_class']:
            if isinstance(value, list) and len(value) > 0 and isinstance(value[0], (float, np.floating)):
                 logger.info(f"  {key}: {[f'{v:.4f}' for v in value]}")
            elif isinstance(value, (float, np.floating, np.ndarray)):
                 logger.info(f"  {key}: {float(value):.4f}")
            else:
                 logger.info(f"  {key}: {value}")
    
    # --- Save Results ---
    os.makedirs(output_dir, exist_ok=True)
    json_path = os.path.join(output_dir, f"{eval_run_name}.json")
    
    serializable_results = {}
    for k, v in results.items():
        if isinstance(v, np.ndarray):
            serializable_results[k] = v.tolist()
        elif isinstance(v, list) and v and isinstance(v[0], np.floating):
            serializable_results[k] = [float(item) for item in v]
        elif isinstance(v, (np.floating, np.integer)):
            serializable_results[k] = float(v) if isinstance(v, np.floating) else int(v)
        elif k == 'pr_curves' or k == 'roc_curves':
            serializable_curves = []
            if v is not None:
                for curve_data_dict in v:
                    if curve_data_dict is None:
                        serializable_curves.append(None)
                        continue
                    s_curve_item = {}
                    for ck, cv in curve_data_dict.items():
                        if isinstance(cv, np.ndarray): s_curve_item[ck] = cv.tolist()
                        else: s_curve_item[ck] = cv
                    serializable_curves.append(s_curve_item)
            serializable_results[k] = serializable_curves
        else:
            serializable_results[k] = v
            
    with open(json_path, 'w') as f:
        json.dump(serializable_results, f, indent=4)
    logger.info(f"Evaluation results saved to {json_path}")

    return results


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description="Evaluate a Trained Model")
    parser.add_argument('--eval_config_path', type=str, required=True,
                        help="Path to YAML config file for evaluation. This file specifies model path, data, etc.")
    args = parser.parse_args()

    with open(args.eval_config_path, 'r') as f:
        eval_config = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    evaluate_model_on_test_set(
        model_config=eval_config['model_definition'],
        model_class_identifier=eval_config['model_definition']['architecture_class'],
        checkpoint_path=eval_config['checkpoint_path'],
        test_loader_config=eval_config['test_data'],
        device=device,
        output_dir=eval_config['results_output_dir'],
        eval_run_name=eval_config.get('eval_run_name', "evaluation_results")
    )
