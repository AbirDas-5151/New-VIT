import torch
import os
import yaml
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.data_processing.data_loader import get_data_loaders
from src.evaluation.metrics import calculate_metrics
from src.utils import setup_logging
from src.evaluation.evaluate_model import load_model_for_evaluation

from torch.serialization import safe_globals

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
            # Allow loading older checkpoints with NumPy globals safely
            with safe_globals([np.core.multiarray.scalar]):
                checkpoint = torch.load(
                    eval_task['model_checkpoint_path'],
                    map_location='cpu',
                    weights_only=False
                )
        except Exception as e:
            logger.error(f"Task {eval_task['name']}: Failed to load checkpoint from {eval_task['model_checkpoint_path']}. Error: {e}. Skipping.")
            continue

        # Use architecture_class if provided in config
        model_class_identifier = eval_task.get('architecture_class')

        if model_class_identifier is None:
            # Attempt to infer from checkpoint config if missing
            model_config_from_checkpoint = checkpoint.get('config', {})
            model_architecture_params = model_config_from_checkpoint.get('model_params', model_config_from_checkpoint)
            if 'ats' in model_architecture_params:
                model_class_identifier = 'SelfSupervisedViTWithATS'
            elif 'name' in model_architecture_params:
                model_name = model_architecture_params['name']
                if 'resnet' in model_name.lower():
                    model_class_identifier = 'BaselineResNet'
                elif 'densenet' in model_name.lower():
                    model_class_identifier = 'BaselineDenseNet'
                elif 'vit' in model_name.lower():
                    model_class_identifier = 'BaselineViT'
            else:
                logger.error(f"Task {eval_task['name']}: Could not infer model architecture. Skipping.")
                continue
        else:
            logger.info(f"Task {eval_task['name']}: Using provided architecture_class '{model_class_identifier}'")

        model_architecture_params = checkpoint.get('config', {})
        # Ensure num_classes is set correctly
        source_disease_labels = eval_task.get('disease_labels', checkpoint.get('disease_labels'))
        if source_disease_labels is None:
            logger.error(f"Task {eval_task['name']}: No disease labels found. Skipping.")
            continue
        model_architecture_params['num_classes'] = len(source_disease_labels)

        # Instantiate model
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

        # --- Target Dataset Loader ---
        target_data_cfg = eval_task['target_dataset_config']
        eval_image_size = model_architecture_params.get('image_size', 224)

        _, _, test_loader, target_disease_labels = get_data_loaders(
            dataset_name=eval_task['target_dataset_name'],
            train_csv=target_data_cfg['paths'].get('test_list_csv'),
            train_image_dir=target_data_cfg['paths'].get('image_dir_root') or target_data_cfg['paths'].get('image_dir'),
            val_csv=target_data_cfg['paths'].get('test_list_csv'),
            val_image_dir=target_data_cfg['paths'].get('image_dir_root') or target_data_cfg['paths'].get('image_dir'),
            batch_size=eval_task.get('batch_size', 32),
            image_size=eval_image_size,
            num_workers=config['data_defaults']['num_workers'],
            self_supervised=False,
            label_smoothing_epsilon=0.0,
            chexpert_uncertainty_mode=target_data_cfg.get('chexpert_uncertainty_mode', 'to_negative'),
            nih_disease_labels=target_data_cfg.get('nih_disease_labels'),
            chexpert_disease_labels_subset=target_data_cfg.get('chexpert_disease_labels_subset'),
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
            logger.error(f"Task {eval_task['name']}: No common labels found. Skipping.")
            continue
        logger.info(f"Task {eval_task['name']}: Common labels: {common_labels}")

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

        # --- Calculate Metrics ---
        test_metrics = calculate_metrics(all_targets_mapped, all_preds_mapped, common_labels, threshold=0.5, detailed=True)

        logger.info(f"--- Test Results for Task: {eval_task['name']} ---")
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

    # --- Save Results ---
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
