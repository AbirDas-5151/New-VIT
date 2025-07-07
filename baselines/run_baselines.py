import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
import os
import yaml
from tqdm import tqdm
import numpy as np
import pandas as pd
import shutil # NEW: Import shutil for file copying

from src.data_processing.data_loader import get_data_loaders
from src.baselines.baseline_models import BaselineResNet, BaselineDenseNet, BaselineViT
from src.evaluation.metrics import calculate_metrics # For validation metrics
from src.utils import setup_logging, EarlyStopping
from src.training.train_utils import save_checkpoint # Reusing checkpoint logic

import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)

# This training function is very similar to finetune_main, consider refactoring into a general trainer class/function
def train_baseline_model(model, model_name_str, config, device, logger):
    experiment_name = f"{config['data']['dataset_name']}_{model_name_str}_Baseline"
    logger.info(f"--- Starting Training for: {experiment_name} ---")

    # --- Data Loaders ---
    # Reusing get_data_loaders, ensure image_size in config matches model expectations
    img_size = config['model_params'].get('image_size', 224) # Default or specific per baseline
    if 'vit' in model_name_str.lower(): # ViT often uses specific image sizes from its name
        try:
            img_size = int(config['model_params']['name'].split('_')[-1])
        except:
            logger.warning(f"Could not parse image size from ViT name {config['model_params']['name']}, using default {img_size}")


    # NOTE: self_supervised=False is the default in get_data_loaders if not explicitly passed.
    # Your current call implicitly uses self_supervised=False, meaning TwoViewsTransform is not used.
    train_loader, val_loader, test_loader_for_final_eval, disease_labels = get_data_loaders(
        dataset_name=config['data']['dataset_name'],
        train_csv=config['data']['paths']['train_val_list_csv'],
        val_csv=config['data']['paths']['test_list_csv'],
        # Explicitly pass separate image directories for train and val
        train_image_dir=config['data']['paths']['image_dir'], # Hardcoded correct path
        val_image_dir = config['data']['paths']['image_dir'],   # Hardcoded correct path
        batch_size=config['training']['batch_size'],
        image_size=img_size,
        num_workers=config['data']['num_workers'],
        use_rand_augment=config['training']['augmentations']['use_rand_augment'],
        rand_augment_n=config['training']['augmentations']['rand_augment_n'],
        rand_augment_m=config['training']['augmentations']['rand_augment_m'],
        self_supervised=False, # Corrected based on previous discussion, not SSL
        label_smoothing_epsilon=config['training']['label_smoothing_epsilon'],
        chexpert_uncertainty_mode=config['data'].get('chexpert_uncertainty_mode', 'ignore'),
        num_classes=config['data']['num_classes'] # Pass num_classes
    )
    num_classes = len(disease_labels)
    logger.info(f"Data loaders created. Num classes: {num_classes}. Image size: {img_size}")

    # Ensure model's num_classes matches (should be passed during model init)
    # model = model.to(device) # model is already passed and on device

    if torch.cuda.device_count() > 1:
        logger.info(f"Using {torch.cuda.device_count()} GPUs with DataParallel.")
        model = torch.nn.DataParallel(model)

    # --- Loss Function, Optimizer, Scheduler ---
    pos_weight = None # Optional class balancing
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.AdamW(model.parameters(), lr=config['training']['optimizer']['lr'], weight_decay=config['training']['optimizer']['weight_decay'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.1, patience=config['training']['scheduler']['patience'], verbose=True)

    scaler = GradScaler(enabled=config['training']['use_amp'])
    early_stopping = None
    if config['training']['early_stopping']['patience'] > 0:
        # Pass the Google Drive backup directory to EarlyStopping
        early_stopping = EarlyStopping(patience=config['training']['early_stopping']['patience'],
                                       verbose=True, delta=config['training']['early_stopping']['delta'],
                                       path=os.path.join(config['results']['checkpoint_dir'], f"{experiment_name}_best_earlystop.pth"),
                                       trace_func=logger.info,
                                       drive_backup_dir=config['results'].get('drive_backup_checkpoint_dir')) # NEW: Pass Drive path

    best_val_metric = 0.0
    for epoch in range(config['training']['epochs']):
        model.train()
        total_train_loss = 0
        progress_bar_train = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config['training']['epochs']} [{model_name_str} Train]", leave=False)
        for images, labels in progress_bar_train:
            # --- START OF PREVIOUS FIX (for list of tensors) ---
            # Ensure images and labels are stacked tensors, not lists of tensors
            if isinstance(images, list):
                try:
                    images = torch.stack(images)
                except RuntimeError as e:
                    logger.error(f"Error stacking images: {e}. Batch contents (shapes): {[img.shape for img in images] if all(hasattr(img, 'shape') for img in images) else images}")
                    raise # Re-raise to halt execution if stacking fails unexpectedly

            if isinstance(labels, list):
                try:
                    labels = torch.stack(labels)
                except RuntimeError as e:
                    logger.error(f"Error stacking labels: {e}. Batch contents (shapes): {[lbl.shape for lbl in labels] if all(hasattr(lbl, 'shape') for lbl in labels) else labels}")
                    raise # Re-raise to halt execution if stacking fails unexpectedly
            # --- END OF PREVIOUS FIX ---

            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            optimizer.zero_grad()
            with autocast(enabled=config['training']['use_amp']):
                outputs = model(images)
                loss = criterion(outputs, labels)
            if isinstance(model, torch.nn.DataParallel): loss = loss.mean()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_train_loss += loss.item()
            progress_bar_train.set_postfix({'loss': loss.item()})
        avg_train_loss = total_train_loss / len(train_loader)
        logger.info(f"Epoch {epoch+1} [{model_name_str}] Train Loss: {avg_train_loss:.4f}")

        # Validation
        model.eval()
        all_preds, all_targets, total_val_loss = [], [], 0
        progress_bar_val = tqdm(val_loader, desc=f"Epoch {epoch+1}/{config['training']['epochs']} [{model_name_str} Val]", leave=False)
        with torch.no_grad():
            for images, labels in progress_bar_val:
                # --- START OF PREVIOUS FIX (for validation loop too) ---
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
                # --- END OF PREVIOUS FIX ---
                images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
                with autocast(enabled=config['training']['use_amp']):
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                if isinstance(model, torch.nn.DataParallel): loss = loss.mean()
                total_val_loss += loss.item()
                all_preds.append(torch.sigmoid(outputs).cpu().numpy())
                all_targets.append(labels.cpu().numpy())
        avg_val_loss = total_val_loss / len(val_loader)
        all_preds, all_targets = np.concatenate(all_preds), np.concatenate(all_targets)

        val_metrics = calculate_metrics(all_targets, all_preds, disease_labels, threshold=0.5)
        val_auc_macro = val_metrics.get('auc_macro', 0.0)
        logger.info(f"Epoch {epoch+1} [{model_name_str}] Val Loss: {avg_val_loss:.4f}, Val AUC Macro: {val_auc_macro:.4f}")

        # --- START OF NEW FIX FOR NUMPY 2.0 AND ROBUST LOGGING FOR VAL ---
        for k, v in val_metrics.items():
            if isinstance(v, (float, np.float64)):
                logger.info(f"  Val {k}: {v:.4f}")
            elif isinstance(v, list):
                formatted_list = []
                for x in v:
                    if isinstance(x, (float, np.float64, int, np.int64)) and not (isinstance(x, float) and np.isnan(x)):
                        formatted_list.append(f'{x:.4f}')
                    else:
                        formatted_list.append(str(x)) # Convert non-numeric or NaN to string
                logger.info(f"  Val {k} (per-class): {formatted_list}")
        # --- END OF NEW FIX FOR NUMPY 2.0 AND ROBUST LOGGING FOR VAL ---

        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(val_auc_macro)
        else:
            scheduler.step()

        is_best = val_auc_macro > best_val_metric
        if is_best:
            best_val_metric = val_auc_macro
            # Only save the best.pth when there's an improvement
            current_model_module = model.module if isinstance(model, torch.nn.DataParallel) else model
            local_best_checkpoint_path = os.path.join(config['results']['checkpoint_dir'], f"{experiment_name}_best.pth")
            
            # Define a temporary filename for the current epoch's checkpoint
            # This ensures 'filename' always points to the current epoch's save,
            # and 'best_filename' is used for the best model copy.
            current_epoch_checkpoint_filename = os.path.join(config['results']['checkpoint_dir'], f"{experiment_name}_current_epoch.pth")

            save_checkpoint({
                'epoch': epoch + 1, 'model_state_dict': current_model_module.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(), 'scheduler_state_dict': scheduler.state_dict(),
                'best_val_metric': best_val_metric, 'disease_labels': disease_labels, 'config': config,
                'model_name_str': model_name_str, 'num_classes': num_classes
            }, is_best, # is_best will be True here if there's an improvement
            filename=current_epoch_checkpoint_filename, # Pass the temporary filename for current epoch
            best_filename=local_best_checkpoint_path) # Pass the full path for the best model

            logger.info(f"New best validation AUC Macro for {model_name_str}: {best_val_metric:.4f}")
            logger.info(f"Best model checkpoint saved locally to {local_best_checkpoint_path}")

            # --- START OF NEW AUTOMATIC BACKUP CODE for 'best' checkpoint ---
            drive_backup_dir = config['results'].get('drive_backup_checkpoint_dir')
            if drive_backup_dir and os.path.exists(local_best_checkpoint_path):
                try:
                    os.makedirs(drive_backup_dir, exist_ok=True)
                    backup_filename = os.path.basename(local_best_checkpoint_path)
                    drive_backup_path_full = os.path.join(drive_backup_dir, backup_filename)
                    shutil.copy(local_best_checkpoint_path, drive_backup_path_full)
                    logger.info(f"Successfully backed up 'best' checkpoint '{backup_filename}' to Google Drive.")
                except Exception as e:
                    logger.warning(f"Could not back up 'best' checkpoint to Google Drive. Error: {e}")
            # --- END OF NEW AUTOMATIC BACKUP CODE ---

        if early_stopping:
            # early_stopping handles saving its own best model (e.g., NIH_ResNet50_Baseline_best_earlystop.pth)
            early_stopping(val_auc_macro, current_model_module, epoch) # EarlyStopping handles its own path and backup
            if early_stopping.early_stop:
                logger.info("Early stopping triggered for this baseline.")
                break

    logger.info(f"Training finished for {model_name_str}. Best Val AUC Macro: {best_val_metric:.4f}")

    # --- Final Evaluation on Test Set ---
    logger.info(f"Loading best model for {model_name_str} for final test evaluation.")
    best_model_path = os.path.join(config['results']['checkpoint_dir'], f"{experiment_name}_best.pth")

    # Prioritize the early stopping path if it exists and is potentially more "up-to-date best"
    if early_stopping and os.path.exists(early_stopping.path):
        logger.info(f"Using early stopping best model from: {early_stopping.path}")
        best_model_path = early_stopping.path
    elif not os.path.exists(best_model_path): # If _best.pth doesn't exist but early_stopping path also doesn't
        logger.warning(f"Neither {experiment_name}_best.pth nor early stopping model found. Attempting to load from initial best_model_path: {best_model_path}")


    if os.path.exists(best_model_path):
        # Re-initialize model architecture for loading state dict
        if model_name_str == 'ResNet50':
            final_model = BaselineResNet(model_name=config['model_params']['name'], num_classes=num_classes, pretrained=False).to(device)
        elif model_name_str == 'DenseNet121':
            final_model = BaselineDenseNet(model_name=config['model_params']['name'], num_classes=num_classes, pretrained=False).to(device)
        elif model_name_str == 'ViT-B': # or config['model_params']['name']
            final_model = BaselineViT(model_name=config['model_params']['name'], num_classes=num_classes, pretrained=False, global_pool=config['model_params'].get('global_pool', 'cls')).to(device)
        else:
            raise ValueError(f"Unknown baseline model string: {model_name_str}")

        checkpoint = torch.load(best_model_path, map_location=device, weights_only=False)

        # --- START OF PREVIOUS FIX (for model state dict loading) ---
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            state_dict_to_load = checkpoint['model_state_dict']
            logger.info(f"Loaded checkpoint at {best_model_path} includes 'model_state_dict'.")
        else:
            state_dict_to_load = checkpoint
            logger.warning(f"Checkpoint at {best_model_path} does not contain 'model_state_dict' key. Assuming it's a raw state_dict.")
        # --- END OF PREVIOUS FIX ---

        # Handle DataParallel state_dict if necessary
        if isinstance(final_model, nn.DataParallel) and not list(state_dict_to_load.keys())[0].startswith('module.'):
            new_state_dict = {'module.' + k: v for k, v in state_dict_to_load.items()}
            final_model.load_state_dict(new_state_dict)
        elif not isinstance(final_model, nn.DataParallel) and list(state_dict_to_load.keys())[0].startswith('module.'):
            new_state_dict = {k.replace('module.', ''): v for k, v in state_dict_to_load.items()}
            final_model.load_state_dict(new_state_dict)
        else:
            final_model.load_state_dict(state_dict_to_load)

        if torch.cuda.device_count() > 1: final_model = torch.nn.DataParallel(final_model) # Wrap if trained with it
        final_model.eval()

        all_preds_test, all_targets_test = [], []
        progress_bar_test = tqdm(test_loader_for_final_eval, desc=f"Final Test [{model_name_str}]", leave=False)
        with torch.no_grad():
            for images, labels in progress_bar_test:
                # --- START OF PREVIOUS FIX (for test loop too) ---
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
                # --- END OF PREVIOUS FIX ---
                images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
                with autocast(enabled=config['training']['use_amp']):
                    outputs = final_model(images)
                all_preds_test.append(torch.sigmoid(outputs).cpu().numpy())
                all_targets_test.append(labels.cpu().numpy())
        all_preds_test, all_targets_test = np.concatenate(all_preds_test), np.concatenate(all_targets_test)
        test_metrics = calculate_metrics(all_targets_test, all_preds_test, disease_labels, threshold=0.5, detailed=True) # get detailed metrics
        logger.info(f"--- Test Results for {model_name_str} ---")
        for k, v in test_metrics.items():
            if isinstance(v, (float, np.float64)):
                logger.info(f"  {k}: {v:.4f}")
            elif isinstance(v, list):
                # --- START OF NEW FIX FOR ROBUST LOGGING FOR TEST ---
                formatted_list = []
                for x in v:
                    if isinstance(x, (float, np.float64, int, np.int64)) and not (isinstance(x, float) and np.isnan(x)):
                        formatted_list.append(f'{x:.4f}')
                    else:
                        formatted_list.append(str(x)) # Convert non-numeric or NaN to string directly
                logger.info(f"  {k} (per-class): {formatted_list}")
                # --- END OF NEW FIX FOR ROBUST LOGGING FOR TEST ---
        return test_metrics, disease_labels
    else:
        logger.error(f"Best model checkpoint not found at {best_model_path}. Cannot perform final evaluation for {model_name_str}.")
        return {}, disease_labels # Return empty metrics if model not found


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
    disease_labels_list = None # To store disease labels from one of the runs

    baselines_to_run = config.get('baselines_to_run', ['ResNet50', 'DenseNet121', 'ViT-B'])

    for baseline_key in baselines_to_run:
        logger.info(f"\n=== Processing Baseline: {baseline_key} ===")
        baseline_config = config['baseline_specific_configs'][baseline_key]
        model_params = baseline_config.get('model_params', {})
        num_classes_overall = config['data'].get('num_classes', 14) # Fallback, will be updated by data loader

        if baseline_key == 'ResNet50':
            model = BaselineResNet(model_name=model_params.get('name', 'resnet50'),
                                   num_classes=num_classes_overall, # Will be updated by actual dataset
                                   pretrained=model_params.get('pretrained', True)).to(device)
        elif baseline_key == 'DenseNet121':
            model = BaselineDenseNet(model_name=model_params.get('name', 'densenet121'),
                                     num_classes=num_classes_overall,
                                     pretrained=model_params.get('pretrained', True)).to(device)
        elif baseline_key == 'ViT-B': # Assuming 'ViT-B' implies 'vit_base_patch16_224' or similar
            model = BaselineViT(model_name=model_params.get('name', 'vit_base_patch16_224'),
                                num_classes=num_classes_overall,
                                pretrained=model_params.get('pretrained', True),
                                global_pool=model_params.get('global_pool', 'cls')).to(device)
        else:
            logger.warning(f"Unknown baseline key: {baseline_key}. Skipping.")
            continue

        # Merge general training config with baseline-specific model params for the trainer
        current_run_config = config.copy() # Shallow copy
        current_run_config['model_params'] = model_params # Add specific model params

        test_metrics, current_disease_labels = train_baseline_model(model, baseline_key, current_run_config, device, logger)

        if disease_labels_list is None and current_disease_labels:
            disease_labels_list = current_disease_labels

        if test_metrics:
            # Flatten per-class metrics for easier CSV storage if needed
            flat_metrics = {'model': baseline_key}
            for k, v in test_metrics.items():
                # Ensure disease_labels_list is not None and has enough elements
                if isinstance(v, list) and k.endswith('_per_class') and disease_labels_list and len(disease_labels_list) == len(v): # e.g. auc_per_class
                    for i, score in enumerate(v):
                        # --- START OF NEW FIX FOR NUMPY 2.0 AND ROBUST LOGGING FOR CSV ---
                        if isinstance(score, (float, np.float64, int, np.int64)) and not (isinstance(score, float) and np.isnan(score)):
                            flat_metrics[f"{k}_{disease_labels_list[i]}"] = score
                        else:
                            flat_metrics[f"{k}_{disease_labels_list[i]}"] = str(score) # Store as string if not numeric
                        # --- END OF NEW FIX FOR NUMPY 2.0 AND ROBUST LOGGING FOR CSV ---
                elif isinstance(v, (float, np.float64, int, np.int64)): # Also include int and np.int64 for scalar metrics
                    flat_metrics[k] = v
                else:
                    flat_metrics[k] = str(v) # Catch any other types and store as string

            all_results_summary.append(flat_metrics)

    # Save all baseline results to a single CSV
    if all_results_summary:
        results_df = pd.DataFrame(all_results_summary)
        csv_path = os.path.join(config['results']['csv_dir'], f"{config['data']['dataset_name']}_baselines_summary.csv")
        os.makedirs(os.path.dirname(csv_path), exist_ok=True) # Ensure CSV directory exists
        results_df.to_csv(csv_path, index=False)
        logger.info(f"All baseline results saved locally to {csv_path}")

        # --- START OF NEW AUTOMATIC BACKUP CODE for final CSV results ---
        drive_backup_csv_dir = config['results'].get('drive_backup_csv_dir', None) # Assuming you might add a separate CSV backup dir to YAML
        if not drive_backup_csv_dir: # If not specified, use the checkpoint backup dir
            drive_backup_csv_dir = config['results'].get('drive_backup_checkpoint_dir')

        if drive_backup_csv_dir and os.path.exists(csv_path):
            try:
                os.makedirs(drive_backup_csv_dir, exist_ok=True)
                backup_filename = os.path.basename(csv_path)
                drive_backup_path_full = os.path.join(drive_backup_csv_dir, backup_filename)
                shutil.copy(csv_path, drive_backup_path_full)
                logger.info(f"Successfully backed up '{backup_filename}' to Google Drive: {drive_backup_path_full}")
            except Exception as e:
                logger.warning(f"Could not back up final results CSV to Google Drive. Error: {e}")
        # --- END OF NEW AUTOMATIC BACKUP CODE ---
    else:
        logger.info("No baseline results were generated.")

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description="Run Baseline Model Comparisons")
    parser.add_argument('--config_path', type=str, required=True, help="Path to the baseline run config YAML file")
    args = parser.parse_args()
    run_baselines_main(args.config_path)