import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
import os
import yaml
from tqdm import tqdm
import numpy as np
from omegaconf import OmegaConf
import shutil
import logging 

# NEW IMPORT for CosineAnnealingWarmRestarts
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingWarmRestarts


# Assuming these are correctly set up in your project structure
from src.data_processing.data_loader import get_data_loaders
from src.models.custom_vit_ats import SelfSupervisedViTWithATS
from src.models.custom_resnet_ats import ResNetWithATS
from src.evaluation.metrics import calculate_metrics
from src.utils import setup_logging, EarlyStopping

# Explicitly import save_checkpoint and load_pretrained_weights with aliases
# from your train_utils.py file.
try:
    from .train_utils import save_checkpoint as util_save_checkpoint, load_pretrained_weights as util_load_pretrained_weights
except ImportError:
    # Fallback for direct script execution if .train_utils fails (e.g., when running from root)
    from src.train_utils import save_checkpoint as util_save_checkpoint, load_pretrained_weights as util_load_pretrained_weights

import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)

# --- Function to Calculate Positive Weights ---
def calculate_pos_weights(dataloader, num_classes, logger, device):
    """
    Calculates pos_weight for BCEWithLogitsLoss for each class.
    pos_weight = total_negative_samples / total_positive_samples for each class.
    This is suitable for multi-label classification.
    """
    logger.info("Calculating positive weights for BCEWithLogitsLoss from training data...")
    positive_counts = torch.zeros(num_classes, dtype=torch.float, device=device)
    total_samples = 0

    for _, labels in tqdm(dataloader, desc="Counting class labels for pos_weight"):
        labels = labels.to(device)
        positive_counts += torch.sum(labels, dim=0)
        total_samples += labels.size(0)

    negative_counts = total_samples - positive_counts

    pos_weights = torch.zeros(num_classes, dtype=torch.float, device=device)
    for i in range(num_classes):
        if positive_counts[i] > 0:
            pos_weights[i] = negative_counts[i] / positive_counts[i]
        else:
            pos_weights[i] = 1.0 
            logger.warning(f"Class {i} has zero positive samples in the training set. Setting pos_weight to 1.0.")

    logger.info(f"Calculated pos_weights (device={device}): {pos_weights.tolist()}")
    return pos_weights


def finetune_main(config_path, resume_from_checkpoint=None):
    config = OmegaConf.load(config_path)

    # Configure logging
    logger = setup_logging(os.path.join(config['logging']['log_dir'], 'finetune.log'))
    logger.info(f"Resume from checkpoint path provided: {resume_from_checkpoint if resume_from_checkpoint else 'None'}")

    # Set up device
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    logger.info(f"CUDA Available: {torch.cuda.is_available()}")
    if device.type == 'mps':
        logger.info(f"MPS Available: {torch.backends.mps.is_available()}")

    # --- Data Loaders ---
    train_loader, val_loader, _, disease_labels = get_data_loaders(
        dataset_name=config['data']['dataset_name'],
        train_csv=config['data']['paths']['train_list_csv'],
        val_csv=config['data']['paths']['val_list_csv'],
        train_image_dir=config['data']['paths']['train_image_dir'],
        val_image_dir=config['data']['paths']['val_image_dir'],
        batch_size=config['finetune']['batch_size'],
        num_workers=config['data']['num_workers'],
        image_size=config['model'].get('image_size', 224),
        use_rand_augment=config['finetune']['augmentations']['use_rand_augment'],
        rand_augment_n=config['finetune']['augmentations']['rand_augment_n'],
        rand_augment_m=config['finetune']['augmentations']['rand_augment_m'],
        label_smoothing_epsilon=config['finetune'].get('label_smoothing_epsilon', 0.0),
        chexpert_uncertainty_mode=config['data'].get('chexpert_uncertainty_mode', 'ignore'),
        self_supervised=False
    )
    num_classes = len(disease_labels)
    logger.info(f"Data loaders created. Num classes: {num_classes}. Labels: {disease_labels}")

    # --- Model Instantiation: Dynamic Selection ---
    model_architecture_class = config['model'].get('architecture_class', 'SelfSupervisedViTWithATS')

    model = None
    if model_architecture_class == 'SelfSupervisedViTWithATS':
        logger.info(f"Instantiating model: {model_architecture_class}")
        model = SelfSupervisedViTWithATS(
            model_name=config['model']['name'],
            num_classes=num_classes,
            pretrained=config['model'].get('pretrained_timm', False),
            ats_suppression_ratio=config['model'].get('ats', {}).get('suppression_ratio'),
            ats_locations=config['model'].get('ats', {}).get('locations'),
            global_pool=config['model'].get('global_pool')
        )
    elif model_architecture_class == 'ResNetWithATS':
        logger.info(f"Instantiating model: {model_architecture_class}")
        model = ResNetWithATS(
            config=config['model'],
            num_classes=num_classes
        )
    else:
        raise ValueError(f"Unknown model architecture class: {model_architecture_class}")
    
    # Move model to device here BEFORE loading weights, to ensure loaded weights are on correct device
    model = model.to(device)


    # --- Loss Function ---
    pos_weight = None
    if config['finetune']['loss'].get('use_class_balancing', False):
        pos_weight = calculate_pos_weights(train_loader, num_classes, logger, device)
        logger.info(f"Using class balancing with positive weights for BCEWithLogitsLoss.")
    else:
        logger.info("Class balancing is disabled. BCEWithLogitsLoss will be used without pos_weight.")

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    # --- Optimizer and Scheduler ---
    optimizer = optim.AdamW(model.parameters(), lr=config['finetune']['optimizer']['lr'], weight_decay=config['finetune']['optimizer']['weight_decay'])
    scheduler_type = config['finetune']['scheduler'].get('type', 'ReduceLROnPlateau')
    
    scheduler = None
    if scheduler_type == 'ReduceLROnPlateau':
        scheduler_params = config['finetune']['scheduler']['params'].get('ReduceLROnPlateau', {})
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode=scheduler_params.get('mode', 'max'),
            factor=scheduler_params.get('factor', 0.1),
            patience=scheduler_params.get('patience', 5),
            min_lr=scheduler_params.get('min_lr', 1e-7),
            verbose=scheduler_params.get('verbose', True)
        )
        logger.info(f"Using ReduceLROnPlateau LR scheduler with params: {scheduler_params}")
    elif scheduler_type == 'CosineAnnealingWarmRestarts':
        scheduler_params = config['finetune']['scheduler']['params'].get('CosineAnnealingWarmRestarts', {})
        scheduler = CosineAnnealingWarmRestarts(
            optimizer,
            T_0=scheduler_params.get('T_0', 10),
            T_mult=scheduler_params.get('T_mult', 2),
            eta_min=scheduler_params.get('eta_min', config['finetune']['optimizer']['lr'] * 0.01)
        )
        logger.info(f"Using CosineAnnealingWarmRestarts LR scheduler with params: {scheduler_params}")
    else:
        logger.warning(f"Unsupported scheduler type: {scheduler_type}. No LR scheduler will be used.")

    # Initialize GradScaler
    scaler = torch.amp.GradScaler(enabled=config['finetune']['use_amp'] and device.type == 'cuda')

    # --- Checkpoint Loading and Resumption Logic ---
    start_epoch = 0
    best_val_metric = -float('inf')

    evaluation_threshold_strategy = config.get('model', {}).get('evaluation_threshold', 'optimal_per_class')
    logger.info(f"Using evaluation threshold strategy for validation: {evaluation_threshold_strategy}")


    if resume_from_checkpoint:
        if os.path.exists(resume_from_checkpoint):
            logger.info(f"Attempting to resume fine-tuning from checkpoint: {resume_from_checkpoint}")
            
            try:
                checkpoint = torch.load(resume_from_checkpoint, map_location='cpu') 
                
                logger.debug(f"Loaded checkpoint keys: {checkpoint.keys()}")

                current_model_module = model.module if isinstance(model, torch.nn.DataParallel) else model
                
                if 'model_state_dict' in checkpoint:
                    current_model_module.load_state_dict(checkpoint['model_state_dict'])
                    logger.info("Model state loaded successfully from checkpoint.")
                else:
                    logger.warning("Model state_dict not found in checkpoint. Model will train from its current state (potentially from scratch or pre-trained CDSP).")
                
                if 'optimizer_state_dict' in checkpoint:
                    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                    logger.info("Optimizer state loaded successfully.")
                else:
                    logger.warning("Optimizer state not found in checkpoint. Optimizer will start from scratch.")

                if 'scheduler_state_dict' in checkpoint and scheduler is not None:
                    scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
                    logger.info("Scheduler state loaded successfully.")
                else:
                    logger.warning("Scheduler state not found in checkpoint or scheduler is None. Skipping scheduler state load.")

                start_epoch = checkpoint.get('epoch', 0) 
                
                if 'best_val_metric' in checkpoint:
                    best_val_metric = checkpoint['best_val_metric']
                    logger.info(f"Loaded best_val_metric from checkpoint: {best_val_metric:.4f}")
                else:
                    logger.warning("Best validation metric not found in checkpoint. Initializing best_val_metric to -inf.")

                logger.info(f"Resuming fine-tuning from epoch {start_epoch + 1} (checkpoint was saved at end of epoch {start_epoch}).")
                
            except FileNotFoundError:
                logger.error(f"Checkpoint file not found at {resume_from_checkpoint}. Starting fine-tuning from scratch.")
                start_epoch = 0
                best_val_metric = -float('inf')
            except (KeyError, RuntimeError) as e:
                logger.error(f"Error encountered while loading checkpoint {resume_from_checkpoint}: {e}. "
                             f"This usually means a required key (e.g., 'model_state_dict') is missing or state dicts are mismatched. Starting fine-tuning from scratch.")
                start_epoch = 0
                best_val_metric = -float('inf')
            except Exception as e:
                logger.error(f"An unexpected error occurred while loading checkpoint {resume_from_checkpoint}: {e}. "
                             f"Starting fine-tuning from scratch instead.")
                start_epoch = 0
                best_val_metric = -float('inf')

        else:
            logger.warning(f"Provided resume_from_checkpoint path '{resume_from_checkpoint}' not found. Starting fine-tuning from scratch.")
            if config['finetune']['pretrained_cdsp_path']:
                if model_architecture_class == 'SelfSupervisedViTWithATS':
                    logger.info(f"Attempting to load initial CDSP pretrained weights from: {config['finetune']['pretrained_cdsp_path']}")
                    current_model_module = model.module if isinstance(model, torch.nn.DataParallel) else model
                    try:
                        util_load_pretrained_weights(current_model_module, config['finetune']['pretrained_cdsp_path'], module_key='model_state_dict', main_logger=logger)
                        logger.info("CDSP pretrained weights loaded successfully.")
                    except Exception as e:
                        logger.error(f"Error loading initial CDSP pretrained weights from {config['finetune']['pretrained_cdsp_path']}: {e}")
                else:
                    logger.warning(f"CDSP pretrained path specified for {model_architecture_class}, but currently only ViT models are supported for CDSP weight loading here.")
            else:
                logger.info("No CDSP pretrained weights or fine-tuning checkpoint specified. Model will train from scratch or Timm default.")
    else:
        logger.info("No fine-tuning checkpoint specified. Checking for initial CDSP pre-trained weights.")
        if config['finetune']['pretrained_cdsp_path']:
            if model_architecture_class == 'SelfSupervisedViTWithATS':
                logger.info(f"Loading initial CDSP pretrained weights from: {config['finetune']['pretrained_cdsp_path']}")
                current_model_module = model.module if isinstance(model, torch.nn.DataParallel) else model
                try:
                    util_load_pretrained_weights(current_model_module, config['finetune']['pretrained_cdsp_path'], module_key='model_state_dict', main_logger=logger)
                    logger.info("CDSP pretrained weights loaded successfully.")
                except Exception as e:
                    logger.error(f"Error loading initial CDSP pretrained weights from {config['finetune']['pretrained_cdsp_path']}: {e}")
            else:
                logger.warning(f"CDSP pretrained path specified for {model_architecture_class}, but currently only ViT models are supported for CDSP weight loading here.")
        else:
            logger.info("No CDSP pretrained weights or fine-tuning checkpoint specified. Model will train from scratch or Timm default.")

    # Wrap model with DataParallel *after* loading initial/resumed weights and moving to device
    if torch.cuda.device_count() > 1 and device.type == 'cuda':
        logger.info(f"Using {torch.cuda.device_count()} GPUs with DataParallel.")
        model = torch.nn.DataParallel(model)

    # If early_stopping is enabled, initialize it
    early_stopping = None
    if config['finetune']['early_stopping']['patience'] > 0:
        early_stopping_mode = config['finetune']['early_stopping'].get('mode', 'max')
        early_stopping = EarlyStopping(
            patience=config['finetune']['early_stopping']['patience'],
            verbose=True,
            delta=config['finetune']['early_stopping']['delta'],
            path=os.path.join(config['results']['checkpoint_dir'], f"{config['experiment_name']}_best_earlystop.pth"),
            trace_func=logger.info,
            drive_backup_dir=config['results'].get('drive_backup_checkpoint_dir'),
            mode=early_stopping_mode
        )
        early_stopping.best_score = best_val_metric


    # --- Training & Validation Loop ---
    logger.info("Starting fine-tuning loop...")
    logger.info(f"Training will run from epoch {start_epoch + 1} to {config['finetune']['epochs']}") 

    for epoch in range(start_epoch, config['finetune']['epochs']):
        model.train()
        total_train_loss = 0

        progress_bar_train = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{config['finetune']['epochs']} [Train]", leave=False)

        for batch_idx, (images, labels) in enumerate(progress_bar_train):
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)

            optimizer.zero_grad()
            
            with torch.amp.autocast(device_type='cuda', enabled=config['finetune']['use_amp'] and device.type == 'cuda'):
                outputs = model(images)
                loss = criterion(outputs, labels.float())

            if isinstance(model, torch.nn.DataParallel):
                loss = loss.mean()

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_train_loss += loss.item()
            progress_bar_train.set_postfix({'loss': loss.item()})

        avg_train_loss = total_train_loss / len(train_loader)
        logger.info(f"Epoch {epoch+1} Train Loss: {avg_train_loss:.4f}, Current LR: {optimizer.param_groups[0]['lr']:.6f}")

        # Validation
        model.eval()
        all_preds = []
        all_targets = []
        total_val_loss = 0

        progress_bar_val = tqdm(val_loader, desc=f"Epoch {epoch+1}/{config['finetune']['epochs']} [Val]", leave=False)
        with torch.no_grad():
            for images, labels in progress_bar_val:
                images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
                
                with torch.amp.autocast(device_type='cuda', enabled=config['finetune']['use_amp'] and device.type == 'cuda'):
                    outputs = model(images)
                    loss = criterion(outputs, labels.float())

                if isinstance(model, torch.nn.DataParallel): 
                    loss = loss.mean()
                total_val_loss += loss.item()

                preds = torch.sigmoid(outputs)
                all_preds.append(preds.cpu().numpy())
                all_targets.append(labels.cpu().numpy())

        avg_val_loss = total_val_loss / len(val_loader)
        all_preds = np.concatenate(all_preds, axis=0)
        all_targets = np.concatenate(all_targets, axis=0)

        val_metrics = calculate_metrics(all_targets, all_preds, disease_labels, threshold=evaluation_threshold_strategy)
        val_auc_macro = val_metrics.get('auc_macro', 0.0)

        logger.info(f"Epoch {epoch+1} Val Loss: {avg_val_loss:.4f}, Val AUC Macro: {val_auc_macro:.4f}")
        for k, v in val_metrics.items():
            if isinstance(v, float) or isinstance(v, list):
                if isinstance(v, float):
                    logger.info(f"  {k}: {v:.4f}")
                else:
                    logger.info(f"  {k}: {v}")


        # Scheduler step
        if scheduler is not None:
            if isinstance(scheduler, ReduceLROnPlateau):
                scheduler.step(val_auc_macro)
            elif isinstance(scheduler, CosineAnnealingWarmRestarts):
                scheduler.step()
            logger.info(f"Current LR after scheduler step: {optimizer.param_groups[0]['lr']:.6f}")


        current_model_module_to_save = model.module if isinstance(model, torch.nn.DataParallel) else model
        
        checkpoint_dir = config['results']['checkpoint_dir']
        os.makedirs(checkpoint_dir, exist_ok=True)

        # --- Save 'last' checkpoint ---
        last_checkpoint_name = f"{config['experiment_name']}_last.pth"
        last_checkpoint_path = os.path.join(checkpoint_dir, last_checkpoint_name)
        util_save_checkpoint( # Use the imported utility
            state={
                'epoch': epoch + 1,
                'model_state_dict': current_model_module_to_save.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict() if scheduler is not None else None,
                'best_val_metric': best_val_metric,
                'disease_labels': disease_labels,
                'config': OmegaConf.to_container(config, resolve=True)
            },
            is_best=False, # This is NOT the best, explicitly set to False
            filename=last_checkpoint_path
        )
        logger.info(f"Last model checkpoint saved locally to {last_checkpoint_path}")

        drive_backup_dir = config['results'].get('drive_backup_checkpoint_dir')
        if drive_backup_dir:
            try:
                os.makedirs(drive_backup_dir, exist_ok=True)
                drive_backup_path_full = os.path.join(drive_backup_dir, last_checkpoint_name)
                shutil.copy(last_checkpoint_path, drive_backup_path_full)
                logger.info(f"Successfully backed up '{last_checkpoint_name}' to Google Drive.")
            except Exception as e:
                logger.warning(f"Could not back up '{last_checkpoint_name}' to Google Drive. Error: {e}")

        # --- Save 'epoch' checkpoints at defined frequency ---
        save_freq = config['finetune'].get('save_freq', 10)
        if (epoch + 1) % save_freq == 0 or (epoch + 1) == config['finetune']['epochs']:
            epoch_checkpoint_name = f"{config['experiment_name']}_epoch_{epoch + 1}.pth"
            epoch_checkpoint_path = os.path.join(checkpoint_dir, epoch_checkpoint_name)
            util_save_checkpoint( # Use the imported utility
                state={
                    'epoch': epoch + 1,
                    'model_state_dict': current_model_module_to_save.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict() if scheduler is not None else None,
                    'best_val_metric': best_val_metric,
                    'disease_labels': disease_labels,
                    'config': OmegaConf.to_container(config, resolve=True)
                },
                is_best=False, # This is NOT the best, explicitly set to False
                filename=epoch_checkpoint_path
            )
            logger.info(f"Checkpoint saved locally at epoch {epoch+1} to {epoch_checkpoint_path}")

            if drive_backup_dir:
                try:
                    os.makedirs(drive_backup_dir, exist_ok=True)
                    drive_backup_path_full = os.path.join(drive_backup_dir, epoch_checkpoint_name)
                    shutil.copy(epoch_checkpoint_path, drive_backup_path_full)
                    logger.info(f"Successfully backed up '{epoch_checkpoint_name}' to Google Drive.")
                except Exception as e:
                    logger.warning(f"Could not back up '{epoch_checkpoint_name}' to Google Drive. Error: {e}")

        # --- Logic for tracking and saving the BEST model (handled by EarlyStopping) ---
        if val_auc_macro > best_val_metric + config['finetune']['early_stopping']['delta']: # Use delta for comparison
            best_val_metric = val_auc_macro
            logger.info(f"New best validation AUC Macro: {best_val_metric:.4f}.")
            # The actual saving of the best model is handled by the EarlyStopping object
            # within its __call__ method if an improvement is detected.
            
        # Early stopping check
        if early_stopping:
            # The EarlyStopping object is responsible for saving the best model if improved.
            early_stopping(val_auc_macro, current_model_module_to_save, epoch)
            if early_stopping.early_stop:
                logger.info("Early stopping triggered.")
                break


    logger.info(f"Fine-tuning finished. Best Val AUC Macro achieved: {best_val_metric:.4f}")
    # Return path to the best model checkpoint that was saved by EarlyStopping
    return os.path.join(config['results']['checkpoint_dir'], f"{config['experiment_name']}_best_earlystop.pth")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description="Supervised Fine-tuning after CDSP")
    parser.add_argument('--config_path', type=str, required=True, help="Path to the fine-tuning config YAML file")
    parser.add_argument('--resume_from_checkpoint', type=str, default=None,
                        help="Path to a fine-tuning checkpoint file (.pth) to resume training from. "
                             "If not provided, training starts from `pretrained_cdsp_path` or scratch.")
    args = parser.parse_args()

    final_best_model_path = finetune_main(args.config_path, args.resume_from_checkpoint)

    try:
        temp_config = OmegaConf.load(args.config_path)
        final_logger = setup_logging(os.path.join(temp_config['logging']['log_dir'], 'finetune.log'), level=logging.INFO)
        final_logger.info("Fine-tuning process completed.")
        if final_best_model_path:
            final_logger.info(f"Best model saved at: {final_best_model_path}")
        final_logger.info("You can now run the evaluation script to test the model performance.")
        final_logger.info(f"Example command: python evaluation/evaluate.py --config_path {args.config_path} --model_checkpoint {final_best_model_path}")
    except Exception as e:
        print(f"Fine-tuning completed. Error during final logging setup: {e}")
        print("You can now run the evaluation script to test the model performance.")