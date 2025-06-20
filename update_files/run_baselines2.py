import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
import os
import yaml
from tqdm import tqdm
import numpy as np
import pandas as pd # Added for saving history

from src.data_processing.data_loader import get_data_loaders
from src.baselines.baseline_models import BaselineResNet, BaselineDenseNet, BaselineViT
from src.evaluation.metrics import calculate_metrics # For validation metrics
from src.utils import setup_logging, EarlyStopping
from src.training.train_utils import save_checkpoint # Reusing checkpoint logic

import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)

def train_baseline_model(model, model_name_str, config, device, logger):
    experiment_name = f"{config['data']['dataset_name']}_{model_name_str}_Baseline"
    logger.info(f"--- Starting Training for: {experiment_name} ---")

    # --- Data Loaders ---
    img_size = config['model_params'].get('image_size', 224)
    if 'vit' in model_name_str.lower():
        try:
            img_size = int(config['model_params']['name'].split('_')[-1])
        except ValueError: # Changed to ValueError to catch int conversion errors
            logger.warning(f"Could not parse image size from ViT name {config['model_params']['name']}, using default {img_size}")

    train_loader, val_loader, test_loader_for_final_eval, disease_labels = get_data_loaders(
        dataset_name=config['data']['dataset_name'],
        train_csv=config['data']['paths']['train_val_list_csv'],
        val_csv=config['data']['paths']['test_list_csv'],
        train_image_dir=config['data']['paths']['image_dir'], # Using image_dir from config
        val_image_dir=config['data']['paths']['official_test_list_csv'].replace('.csv', '/'), # Assuming validation images are in a directory derived from the test_list_csv path
        batch_size=config['training']['batch_size'],
        image_size=img_size,
        num_workers=config['data']['num_workers'],
        use_rand_augment=config['training']['augmentations']['use_rand_augment'],
        rand_augment_n=config['training']['augmentations']['rand_augment_n'],
        rand_augment_m=config['training']['augmentations']['rand_augment_m'],
        self_supervised=False,
        label_smoothing_epsilon=config['training']['label_smoothing_epsilon'],
        chexpert_uncertainty_mode=config['data'].get('chexpert_uncertainty_mode', 'ignore'),
        num_classes=config['data']['num_classes']
    )
    num_classes = len(disease_labels)
    logger.info(f"Data loaders created. Num classes: {num_classes}. Image size: {img_size}")

    if torch.cuda.device_count() > 1:
        logger.info(f"Using {torch.cuda.device_count()} GPUs with DataParallel.")
        model = torch.nn.DataParallel(model)

    # --- Loss Function, Optimizer, Scheduler ---
    pos_weight = None
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.AdamW(model.parameters(), lr=config['training']['optimizer']['lr'], weight_decay=config['training']['optimizer']['weight_decay'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.1, patience=config['training']['scheduler']['patience'], verbose=True)

    scaler = GradScaler(enabled=config['training']['use_amp'])
    early_stopping = None
    if config['training']['early_stopping']['patience'] > 0:
        early_stopping = EarlyStopping(patience=config['training']['early_stopping']['patience'],
                                       verbose=True, delta=config['training']['early_stopping']['delta'],
                                       path=os.path.join(config['results']['checkpoint_dir'], f"{experiment_name}_best_earlystop.pth"),
                                       trace_func=logger.info)

    best_val_metric = 0.0
    history = [] # List to store training and validation history for this baseline

    for epoch in range(config['training']['epochs']):
        # --- Training Phase ---
        model.train()
        total_train_loss = 0
        progress_bar_train = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config['training']['epochs']} [{model_name_str} Train]", leave=False)
        for images, labels in progress_bar_train:
            if isinstance(images, list):
                try:
                    images = torch.stack(images)
                except RuntimeError as e:
                    logger.error(f"Error stacking images: {e}. Batch contents (shapes): {[img.shape for img in images] if all(hasattr(img, 'shape') for img in images) else images}")
                    raise
            if isinstance(labels, list):
                try:
                    labels = torch.stack(labels)
                except RuntimeError as e:
                    logger.error(f"Error stacking labels: {e}. Batch contents (shapes): {[lbl.shape for lbl in labels] if all(hasattr(lbl, 'shape') for lbl in labels) else labels}")
                    raise

            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            optimizer.zero_grad()
            with autocast(enabled=config['training']['use_amp']):
                outputs = model(images)
                loss = criterion(outputs, labels.float()) # Ensure labels are float for BCEWithLogitsLoss
            if isinstance(model, torch.nn.DataParallel): loss = loss.mean()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_train_loss += loss.item()
            progress_bar_train.set_postfix({'loss': loss.item()})
        avg_train_loss = total_train_loss / len(train_loader)
        logger.info(f"Epoch {epoch+1} [{model_name_str}] Train Loss: {avg_train_loss:.4f}")

        # --- Validation Phase ---
        model.eval()
        all_preds, all_targets, total_val_loss = [], [], 0
        progress_bar_val = tqdm(val_loader, desc=f"Epoch {epoch+1}/{config['training']['epochs']} [{model_name_str} Val]", leave=False)
        with torch.no_grad():
            for images, labels in progress_bar_val:
                if isinstance(images, list):
                    try:
                        images = torch.stack(images)
                    except RuntimeError as e:
                        logger.error(f"Error stacking images in VAL: {e}. Batch contents (shapes): {[img.shape for img in images] if all(hasattr(img, 'shape') for img in images) else images}")
                        raise
                if isinstance(labels, list):
                    try:
                        labels = torch.stack(labels)
                    except RuntimeError as e:
                        logger.error(f"Error stacking labels in VAL: {e}. Batch contents (shapes): {[lbl.shape for lbl in labels] if all(hasattr(lbl, 'shape') for lbl in labels) else labels}")
                        raise
                images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
                with autocast(enabled=config['training']['use_amp']):
                    outputs = model(images)
                    loss = criterion(outputs, labels.float()) # Ensure labels are float
                if isinstance(model, torch.nn.DataParallel): loss = loss.mean()
                total_val_loss += loss.item()
                all_preds.append(torch.sigmoid(outputs).cpu().numpy())
                all_targets.append(labels.cpu().numpy())
        avg_val_loss = total_val_loss / len(val_loader)
        all_preds, all_targets = np.concatenate(all_preds), np.concatenate(all_targets)

        val_metrics = calculate_metrics(all_targets, all_preds, disease_labels, threshold=0.5)
        val_auc_macro = val_metrics.get('auc_macro', 0.0)
        logger.info(f"Epoch {epoch+1} [{model_name_str}] Val Loss: {avg_val_loss:.4f}, Val AUC Macro: {val_auc_macro:.4f}")

        # --- Save History for this epoch ---
        history_entry = {
            'epoch': epoch + 1,
            'train_loss': avg_train_loss,
            'val_loss': avg_val_loss,
            'val_auc_macro': val_auc_macro
        }
        history.append(history_entry)
        history_df = pd.DataFrame(history)
        history_filename = os.path.join(config['results']['checkpoint_dir'], f"{experiment_name}_training_history.csv")
        os.makedirs(os.path.dirname(history_filename), exist_ok=True) # Ensure dir exists
        history_df.to_csv(history_filename, index=False)
        logger.info(f"Training history for {model_name_str} saved to {history_filename}")

        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(val_auc_macro)
        else:
            scheduler.step()

        is_best = val_auc_macro > best_val_metric
        if is_best:
            best_val_metric = val_auc_macro
            current_model_module = model.module if isinstance(model, torch.nn.DataParallel) else model
            save_checkpoint({
                'epoch': epoch + 1, 'model_state_dict': current_model_module.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(), 'scheduler_state_dict': scheduler.state_dict(),
                'best_val_metric': best_val_metric, 'disease_labels': disease_labels, 'config': config,
                'model_name_str': model_name_str, 'num_classes': num_classes
            }, is_best,
            best_filename=os.path.join(config['results']['checkpoint_dir'], f"{experiment_name}_best.pth"))

        if early_stopping:
            early_stopping(val_auc_macro, current_model_module, epoch)
            if early_stopping.early_stop:
                logger.info("Early stopping triggered.")
                break

    logger.info(f"Training finished for {model_name_str}. Best Val AUC Macro: {best_val_metric:.4f}")

    # --- Final Evaluation on Test Set ---
    logger.info(f"Loading best model for {model_name_str} for final test evaluation.")
    best_model_path = os.path.join(config['results']['checkpoint_dir'], f"{experiment_name}_best.pth")

    if early_stopping and os.path.exists(early_stopping.path):
        logger.info(f"Using early stopping best model from: {early_stopping.path}")
        best_model_path = early_stopping.path
    elif not os.path.exists(best_model_path):
        logger.warning(f"Neither {experiment_name}_best.pth nor early stopping model found. Attempting to load from initial best_model_path: {best_model_path}")

    if os.path.exists(best_model_path):
        if model_name_str == 'ResNet50':
            final_model = BaselineResNet(model_name=config['model_params']['name'], num_classes=num_classes, pretrained=False).to(device)
        elif model_name_str == 'DenseNet121':
            final_model = BaselineDenseNet(model_name=config['model_params']['name'], num_classes=num_classes, pretrained=False).to(device)
        elif model_name_str == 'ViT-B':
            final_model = BaselineViT(model_name=config['model_params']['name'], num_classes=num_classes, pretrained=False, global_pool=config['model_params'].get('global_pool', 'cls')).to(device)
        else:
            raise ValueError(f"Unknown baseline model string: {model_name_str}")

        checkpoint = torch.load(best_model_path, map_location=device, weights_only=False)

        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            state_dict_to_load = checkpoint['model_state_dict']
            logger.info(f"Loaded checkpoint at {best_model_path} includes 'model_state_dict'.")
        else:
            state_dict_to_load = checkpoint
            logger.warning(f"Checkpoint at {best_model_path} does not contain 'model_state_dict' key. Assuming it's a raw state_dict.")

        if isinstance(final_model, nn.DataParallel) and not list(state_dict_to_load.keys())[0].startswith('module.'):
            new_state_dict = {'module.' + k: v for k, v in state_dict_to_load.items()}
            final_model.load_state_dict(new_state_dict)
        elif not isinstance(final_model, nn.DataParallel) and list(state_dict_to_load.keys())[0].startswith('module.'):
            new_state_dict = {k.replace('module.', ''): v for k, v in state_dict_to_load.items()}
            final_model.load_state_dict(new_state_dict)
        else:
            final_model.load_state_dict(state_dict_to_load)

        if torch.cuda.device_count() > 1: final_model = torch.nn.DataParallel(final_model)
        final_model.eval()

        all_preds_test, all_targets_test = [], []
        progress_bar_test = tqdm(test_loader_for_final_eval, desc=f"Final Test [{model_name_str}]", leave=False)
        with torch.no_grad():
            for images, labels in progress_bar_test:
                if isinstance(images, list):
                    try:
                        images = torch.stack(images)
                    except RuntimeError as e:
                        logger.error(f"Error stacking images in TEST: {e}. Batch contents (shapes): {[img.shape for img in images] if all(hasattr(img, 'shape') for img in images) else images}")
                        raise
                if isinstance(labels, list):
                    try:
                        labels = torch.stack(labels)
                    except RuntimeError as e:
                        logger.error(f"Error stacking labels in TEST: {e}. Batch contents (shapes): {[lbl.shape for lbl in labels] if all(hasattr(lbl, 'shape') for lbl in labels) else labels}")
                        raise
                images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
                with autocast(enabled=config['training']['use_amp']):
                    outputs = final_model(images)
                all_preds_test.append(torch.sigmoid(outputs).cpu().numpy())
                all_targets_test.append(labels.cpu().numpy())
        all_preds_test, all_targets_test = np.concatenate(all_preds_test), np.concatenate(all_targets_test)
        test_metrics = calculate_metrics(all_targets_test, all_preds_test, disease_labels, threshold=0.5, detailed=True)
        logger.info(f"--- Test Results for {model_name_str} ---")
        for k, v in test_metrics.items():
            if isinstance(v, (float, np.float64)):
                logger.info(f"  {k}: {v:.4f}")
            elif isinstance(v, list):
                formatted_list = []
                for x in v:
                    if isinstance(x, (float, np.float64, int, np.int64)) and not (isinstance(x, float) and np.isnan(x)):
                        formatted_list.append(f'{x:.4f}')
                    else:
                        formatted_list.append(str(x))
                logger.info(f"  {k} (per-class): {formatted_list}")
        return test_metrics, disease_labels


def run_baselines_main(config_path):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    log_dir = config['logging'].get('log_dir', './results/logs/')
    os.makedirs(log_dir, exist_ok=True)
    logger = setup_logging(os.path.join(log_dir, 'run_baselines.log'))
    logger.info(f"Starting Baseline Comparisons with config: {config}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(config['results']['checkpoint_dir'], exist_ok=True)
    os.makedirs(config['results']['csv_dir'], exist_ok=True)

    all_results_summary = []
    disease_labels_list = None

    baselines_to_run = config.get('baselines_to_run', ['ResNet50', 'DenseNet121', 'ViT-B'])

    for baseline_key in baselines_to_run:
        logger.info(f"\n=== Processing Baseline: {baseline_key} ===")
        baseline_config = config['baseline_specific_configs'][baseline_key]
        model_params = baseline_config.get('model_params', {})
        num_classes_overall = config['data'].get('num_classes', 14)

        if baseline_key == 'ResNet50':
            model = BaselineResNet(model_name=model_params.get('name', 'resnet50'),
                                   num_classes=num_classes_overall,
                                   pretrained=model_params.get('pretrained', True)).to(device)
        elif baseline_key == 'DenseNet121':
            model = BaselineDenseNet(model_name=model_params.get('name', 'densenet121'),
                                     num_classes=num_classes_overall,
                                     pretrained=model_params.get('pretrained', True)).to(device)
        elif baseline_key == 'ViT-B':
            model = BaselineViT(model_name=model_params.get('name', 'vit_base_patch16_224'),
                                num_classes=num_classes_overall,
                                pretrained=model_params.get('pretrained', True),
                                global_pool=model_params.get('global_pool', 'cls')).to(device)
        else:
            logger.warning(f"Unknown baseline key: {baseline_key}. Skipping.")
            continue

        current_run_config = config.copy()
        current_run_config['model_params'] = model_params

        test_metrics, current_disease_labels = train_baseline_model(model, baseline_key, current_run_config, device, logger)

        if disease_labels_list is None and current_disease_labels:
            disease_labels_list = current_disease_labels

        if test_metrics:
            flat_metrics = {'model': baseline_key}
            for k, v in test_metrics.items():
                if isinstance(v, list) and k.endswith('_per_class') and disease_labels_list and len(disease_labels_list) == len(v):
                    for i, score in enumerate(v):
                        if isinstance(score, (float, np.float64, int, np.int64)) and not (isinstance(score, float) and np.isnan(score)):
                            flat_metrics[f"{k}_{disease_labels_list[i]}"] = score
                        else:
                            flat_metrics[f"{k}_{disease_labels_list[i]}"] = str(score)
                elif isinstance(v, (float, np.float64, int, np.int64)):
                    flat_metrics[k] = v
                else:
                    flat_metrics[k] = str(v)

            all_results_summary.append(flat_metrics)

    if all_results_summary:
        results_df = pd.DataFrame(all_results_summary)
        csv_path = os.path.join(config['results']['csv_dir'], f"{config['data']['dataset_name']}_baselines_summary.csv")
        results_df.to_csv(csv_path, index=False)
        logger.info(f"All baseline results saved to {csv_path}")
    else:
        logger.info("No baseline results were generated.")

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description="Run Baseline Model Comparisons")
    parser.add_argument('--config_path', type=str, required=True, help="Path to the baseline run config YAML file")
    args = parser.parse_args()
    run_baselines_main(args.config_path)