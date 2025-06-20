import torch
import os
import yaml
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.data_processing.data_loader import get_data_loaders
from src.evaluation.metrics import calculate_metrics
from src.utils import setup_logging
from src.evaluation.evaluate_model import load_model_for_evaluation # Reusing this logic

def cross_dataset_eval_main(config_path):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    logger = setup_logging(os.path.join(config['logging']['log_dir'], 'cross_dataset_eval.log'))
    logger.info(f"Starting Cross-Dataset Evaluation with config: {config}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    all_cross_eval_results = []

    for eval_task in config['evaluation_tasks']:
        logger.info(f"\n--- Evaluating Task: {eval_task['name']} ---")
        logger.info(f"Source Dataset (Train): {eval_task['source_dataset_name']}")
        logger.info(f"Target Dataset (Test): {eval_task['target_dataset_name']}")
        logger.info(f"Model Checkpoint: {eval_task['model_checkpoint_path']}")

        # --- Load Model ---
        try:
            # Explicitly set weights_only=False to handle NumPy globals in older checkpoints
            checkpoint = torch.load(eval_task['model_checkpoint_path'], map_location='cpu', weights_only=False)
        except Exception as e:
            logger.error(f"Task {eval_task['name']}: Failed to load checkpoint from {eval_task['model_checkpoint_path']}. Error: {e}. Skipping.")
            continue

        # Get the full configuration used to train this model (from the checkpoint)
        model_config_from_checkpoint = checkpoint.get('config', {})
        
        if not model_config_from_checkpoint:
            logger.error(f"Task {eval_task['name']}: 'config' dictionary not found in checkpoint. Cannot instantiate model. Skipping.")
            continue
            
        # --- START OF MODIFIED LOGIC FOR MODEL ARCHITECTURE PARAMETER EXTRACTION ---
        model_architecture_params = {}

        # Prioritize 'model_params' if it exists at the top level of the config (common for baselines)
        if 'model_params' in model_config_from_checkpoint:
            model_architecture_params.update(model_config_from_checkpoint['model_params'])
            logger.debug(f"Task {eval_task['name']}: Using 'model_params' from checkpoint config for architecture parameters.")
        else:
            # Fallback to using the entire config if 'model_params' is not present
            # (common for CDSP/Finetune configs where model details are at the top level 'model' key)
            model_architecture_params.update(model_config_from_checkpoint)
            logger.debug(f"Task {eval_task['name']}: Using entire checkpoint config for architecture parameters (no 'model_params' found).")
            
            # If the model config is nested under a 'model' key, flatten it for easier access
            # This handles cases like `model: { name: 'vit_base_patch16_224', ats: ... }`
            if 'model' in model_architecture_params and isinstance(model_architecture_params['model'], dict):
                model_architecture_params.update(model_architecture_params['model'])
                logger.debug(f"Task {eval_task['name']}: Flattened nested 'model' config into architecture parameters.")

        # Determine number of classes the model was trained on (source classes)
        source_disease_labels = checkpoint.get('disease_labels')
        if source_disease_labels is None:
            logger.error(f"Task {eval_task['name']}: 'disease_labels' not found in checkpoint. Cannot map labels. Skipping.")
            continue
        model_architecture_params['num_classes'] = len(source_disease_labels) # Critical: model output dim


        # Infer 'architecture_class' based on model_architecture_params content
        model_class_identifier = None

        # 1. Check for ATS model (explicit 'ats' key)
        if 'ats' in model_architecture_params:
            model_class_identifier = 'SelfSupervisedViTWithATS'
            logger.info(f"Task {eval_task['name']}: Inferred model type as 'SelfSupervisedViTWithATS' (due to 'ats' key).")
        
        # 2. If not ATS, try to infer baselines from 'name'
        if model_class_identifier is None:
            model_name = model_architecture_params.get('name')
            if model_name:
                if 'resnet' in model_name.lower():
                    model_class_identifier = 'BaselineResNet'
                    logger.info(f"Task {eval_task['name']}: Inferred model type as 'BaselineResNet' (from model name '{model_name}').")
                elif 'densenet' in model_name.lower():
                    model_class_identifier = 'BaselineDenseNet'
                    logger.info(f"Task {eval_task['name']}: Inferred model type as 'BaselineDenseNet' (from model name '{model_name}').")
                elif 'vit' in model_name.lower():
                    # This handles ViT baselines without ATS
                    model_class_identifier = 'BaselineViT' 
                    logger.info(f"Task {eval_task['name']}: Inferred model type as 'BaselineViT' (from model name '{model_name}' and no 'ats' key).")
                # Add more conditions for other baseline models if you have them
        
        # --- END OF MODIFIED LOGIC ---

        if model_class_identifier is None:
            logger.error(f"Task {eval_task['name']}: Could not infer 'architecture_class' from checkpoint config. Skipping. Architecture Params: {model_architecture_params}")
            continue

        model = load_model_for_evaluation(
            model_config_params=model_architecture_params,
            model_class_identifier=model_class_identifier,
            checkpoint_path=eval_task['model_checkpoint_path'],
            device=device
        )
        
        if model is None:
            logger.error(f"Task {eval_task['name']}: Failed to load model. Skipping.")
            continue
        model.eval()
        
        if torch.cuda.device_count() > 1 and not isinstance(model, torch.nn.DataParallel):
             pass # This section is fine as is for now


        # --- Target Dataset Loader ---
        target_data_cfg = eval_task['target_dataset_config']
        
        eval_image_size = model_architecture_params.get('image_size', 224)

        _, _, test_loader, target_disease_labels = get_data_loaders(
            dataset_name=eval_task['target_dataset_name'],
            train_csv=target_data_cfg['paths'].get('test_list_csv'),
            train_image_dir=target_data_cfg['paths'].get('image_dir_root') or target_data_cfg['paths'].get('image_dir'), # Handles either key
            val_csv=target_data_cfg['paths'].get('test_list_csv'),
            val_image_dir=target_data_cfg['paths'].get('image_dir_root') or target_data_cfg['paths'].get('image_dir'), # Handles either key
            batch_size=eval_task.get('batch_size', 32),
            image_size=eval_image_size,
            num_workers=config['data_defaults']['num_workers'],
            self_supervised=False,
            label_smoothing_epsilon=0.0,
            chexpert_uncertainty_mode=target_data_cfg.get('chexpert_uncertainty_mode', 'to_negative'),
            nih_disease_labels = target_data_cfg.get('nih_disease_labels'),
            chexpert_disease_labels_subset = target_data_cfg.get('chexpert_disease_labels_subset'),
            num_classes=model_architecture_params['num_classes']
        )
        logger.info(f"Task {eval_task['name']}: Target dataset '{eval_task['target_dataset_name']}' loaded. Labels: {target_disease_labels}")

        # --- Label Mapping ---
        common_labels = []
        source_indices = []
        target_indices = []

        for i, s_label in enumerate(source_disease_labels):
            if s_label in target_disease_labels:
                common_labels.append(s_label)
                source_indices.append(i)
                target_indices.append(target_disease_labels.index(s_label))
        
        if not common_labels:
            logger.error(f"Task {eval_task['name']}: No common labels found between source ({source_disease_labels}) and target ({target_disease_labels}). Skipping.")
            continue
        logger.info(f"Task {eval_task['name']}: Evaluating on common labels: {common_labels}")
        logger.info(f"Source indices (model output): {source_indices}")
        logger.info(f"Target indices (dataset labels): {target_indices}")


        # --- Evaluation Loop ---
        all_preds_mapped = []
        all_targets_mapped = []
        
        progress_bar_test = tqdm(test_loader, desc=f"Evaluating {eval_task['name']}", leave=False)
        with torch.no_grad():
            for images, current_target_labels_full in progress_bar_test:
                images = images.to(device, non_blocking=True)
                
                with torch.cuda.amp.autocast(enabled=config.get('use_amp_eval', True)):
                    outputs_full = model(images)
                
                preds_common = torch.sigmoid(outputs_full[:, source_indices]).cpu().numpy()
                targets_common = current_target_labels_full[:, target_indices].cpu().numpy()
                
                all_preds_mapped.append(preds_common)
                all_targets_mapped.append(targets_common)
        
        all_preds_mapped = np.concatenate(all_preds_mapped, axis=0)
        all_targets_mapped = np.concatenate(all_targets_mapped, axis=0)

        # --- Calculate Metrics on Common Labels ---
        test_metrics = calculate_metrics(all_targets_mapped, all_preds_mapped, common_labels, threshold=0.5, detailed=True)
        
        logger.info(f"--- Test Results for Task: {eval_task['name']} (on common labels) ---")
        task_summary = {'task_name': eval_task['name']}
        for k, v in test_metrics.items():
            if isinstance(v, (float, np.float64)):
                logger.info(f"  {k}: {v:.4f}")
                task_summary[k] = v
            elif isinstance(v, list) and common_labels and k.endswith("_per_class"):
                logger.info(f"  {k} (per-class):")
                for i, label_name in enumerate(common_labels):
                    logger.info(f"    {label_name}: {v[i]:.4f}")
                    task_summary[f"{k}_{label_name}"] = v[i]
        all_cross_eval_results.append(task_summary)

    # Save all cross-evaluation results to a CSV
    if all_cross_eval_results:
        results_df = pd.DataFrame(all_cross_eval_results)
        csv_path = os.path.join(config['results']['domain_transfer_dir'], "cross_dataset_evaluation_summary.csv")
        os.makedirs(config['results']['domain_transfer_dir'], exist_ok=True)
        results_df.to_csv(csv_path, index=False)
        logger.info(f"All cross-dataset evaluation results saved to {csv_path}")

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description="Cross-Dataset Generalization Evaluation")
    parser.add_argument('--config_path', type=str, required=True, help="Path to the cross-dataset evaluation config YAML file.")
    args = parser.parse_args()
    cross_dataset_eval_main(args.config_path)