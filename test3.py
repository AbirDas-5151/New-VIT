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

# Assuming these are correctly set up in your project structure
from src.data_processing.data_loader import get_data_loaders
from src.models.custom_vit_ats import SelfSupervisedViTWithATS
from src.models.custom_resnet_ats import ResNetWithATS
from src.evaluation.metrics import calculate_metrics
from src.utils import setup_logging, EarlyStopping
# Assuming train_utils is in the same package or correctly imported
try:
    from .train_utils import save_checkpoint, load_pretrained_weights
except ImportError:
    # Fallback for direct script execution if .train_utils fails
    from src.train_utils import save_checkpoint, load_pretrained_weights


import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)


def finetune_main(config_path, resume_from_checkpoint=None):
    config = OmegaConf.load(config_path)

    # Configure logging: Make sure this logs DEBUG messages if you want to see them
    # Ensure setup_logging allows DEBUG level output, e.g., setup_logging(..., level=logging.DEBUG)
    logger = setup_logging(os.path.join(config['logging']['log_dir'], 'finetune.log'))
    #logger.info(f"Starting Supervised Fine-tuning with config: {OmegaConf.to_yaml(config)}")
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
    # This also prepares it for DataParallel if applicable.
    model = model.to(device)


    # --- Loss Function ---
    pos_weight = None
    if config['finetune']['loss'].get('use_class_balancing', False) and hasattr(train_loader.dataset, 'get_class_weights'):
        pos_weight = train_loader.dataset.get_class_weights().to(device)
        logger.info(f"Using class balancing with positive weights: {pos_weight}")

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    # --- Optimizer and Scheduler ---
    optimizer = optim.AdamW(model.parameters(), lr=config['finetune']['optimizer']['lr'], weight_decay=config['finetune']['optimizer']['weight_decay'])
    scheduler_type = config['finetune']['scheduler'].get('type', 'ReduceLROnPlateau')
    if scheduler_type == 'ReduceLROnPlateau':
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode=config['finetune']['scheduler'].get('mode', 'max'),
            factor=config['finetune']['scheduler'].get('factor', 0.1),
            patience=config['finetune']['scheduler']['patience'],
            min_lr=config['finetune']['scheduler'].get('min_lr', 1e-7),
            verbose=config['finetune']['scheduler'].get('verbose', True)
        )
    elif scheduler_type == 'CosineAnnealingLR':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=config['finetune']['epochs'],
            eta_min=config['finetune']['optimizer']['lr'] * 0.01
        )
    else:
        raise ValueError(f"Unsupported scheduler type: {scheduler_type}")

    # Initialize GradScaler
    scaler = torch.amp.GradScaler(enabled=config['finetune']['use_amp'] and device.type == 'cuda')

    # --- Checkpoint Loading and Resumption Logic ---
    start_epoch = 0 # Initialize start_epoch
    best_val_metric = -float('inf') # Initialize with negative infinity for 'max' mode

    if resume_from_checkpoint:
        if os.path.exists(resume_from_checkpoint):
            logger.info(f"Attempting to resume fine-tuning from checkpoint: {resume_from_checkpoint}")
            
            # --- START MONKEY PATCH FOR TORCH.LOAD ---
            original_torch_load = torch.load
            def _patched_torch_load_for_resume(*args, **kwargs):
                kwargs['weights_only'] = False
                return original_torch_load(*args, **kwargs)
            torch.load = _patched_torch_load_for_resume
            logger.debug("Temporarily patched torch.load for resume checkpoint loading to use weights_only=False.")
            # --- END MONKEY PATCH ---

            try:
                # This `torch.load` (and any subsequent `torch.load` in `load_pretrained_weights`)
                # will now use the patched version.
                checkpoint = torch.load(resume_from_checkpoint, map_location='cpu') 
                
                # --- DEBUGGING PRINTS ---
                logger.debug(f"Loaded checkpoint keys: {checkpoint.keys()}")
                logger.debug(f"Loaded checkpoint 'epoch' value: {checkpoint.get('epoch', 'Epoch key not found in checkpoint')}")
                logger.debug(f"Loaded checkpoint 'best_val_metric' value: {checkpoint.get('best_val_metric', 'Best_val_metric key not found in checkpoint')}")
                # --- END DEBUGGING PRINTS ---

                # If model is DataParallel, get the underlying module for state_dict loading
                current_model_module = model.module if isinstance(model, torch.nn.DataParallel) else model
                
                # This call to `load_pretrained_weights` will internally call `torch.load`,
                # which will be our patched version, thus handling `weights_only=False`.
                load_pretrained_weights(current_model_module, resume_from_checkpoint, module_key='model_state_dict', main_logger=logger)
                logger.info("Model state loaded successfully from checkpoint (via patched torch.load).")
                
                # Load optimizer state dict
                if 'optimizer_state_dict' in checkpoint:
                    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                    logger.info("Optimizer state loaded successfully.")
                else:
                    logger.warning("Optimizer state not found in checkpoint. Optimizer will start from scratch.")

                # Load scheduler state dict
                if 'scheduler_state_dict' in checkpoint and scheduler is not None:
                    scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
                    logger.info("Scheduler state loaded successfully.")
                else:
                    logger.warning("Scheduler state not found in checkpoint or scheduler is None. Skipping scheduler state load.")

                # Set start_epoch for the training loop
                start_epoch = checkpoint.get('epoch', 0) 
                
                # Load best_val_metric from checkpoint if available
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
            except KeyError as ke:
                logger.error(f"KeyError encountered while loading checkpoint {resume_from_checkpoint}: {ke}. "
                             f"This usually means a required key (e.g., 'model_state_dict', 'epoch') is missing. Starting fine-tuning from scratch.")
                start_epoch = 0
                best_val_metric = -float('inf')
            except RuntimeError as re:
                logger.error(f"RuntimeError during checkpoint loading (e.g., mismatched keys/sizes) for {resume_from_checkpoint}: {re}. "
                             f"Ensure the model architecture and training setup match the checkpoint. Starting fine-tuning from scratch.")
                start_epoch = 0
                best_val_metric = -float('inf')
            except Exception as e:
                # Catch any other unexpected errors during loading
                logger.error(f"An unexpected error occurred while loading checkpoint {resume_from_checkpoint}: {e}. "
                             f"Starting fine-tuning from scratch instead.")
                start_epoch = 0
                best_val_metric = -float('inf')
            finally:
                # --- RESTORE ORIGINAL TORCH.LOAD ---
                torch.load = original_torch_load
                logger.debug("Restored original torch.load after resume attempt.")
                # --- END RESTORE ---

        else: # The provided resume_from_checkpoint path does not exist
            logger.warning(f"Provided resume_from_checkpoint path '{resume_from_checkpoint}' not found. Starting fine-tuning from scratch.")
            # If resume fails, still try to load initial CDSP weights if specified
            if config['finetune']['pretrained_cdsp_path']:
                if model_architecture_class == 'SelfSupervisedViTWithATS':
                    logger.info(f"Attempting to load initial CDSP pretrained weights from: {config['finetune']['pretrained_cdsp_path']}")
                    current_model_module = model.module if isinstance(model, torch.nn.DataParallel) else model
                    
                    # --- START MONKEY PATCH FOR TORCH.LOAD (CDSP) ---
                    original_torch_load = torch.load
                    def _patched_torch_load_for_cdsp(*args, **kwargs):
                        kwargs['weights_only'] = False
                        return original_torch_load(*args, **kwargs)
                    torch.load = _patched_torch_load_for_cdsp
                    logger.debug("Temporarily patched torch.load for CDSP weights loading to use weights_only=False.")
                    # --- END MONKEY PATCH ---

                    try:
                        load_pretrained_weights(current_model_module, config['finetune']['pretrained_cdsp_path'], module_key='model_state_dict', main_logger=logger)
                        logger.info("CDSP pretrained weights loaded successfully (via patched torch.load).")
                    except Exception as e:
                        logger.error(f"Error loading initial CDSP pretrained weights from {config['finetune']['pretrained_cdsp_path']}: {e}")
                    finally:
                        # --- RESTORE ORIGINAL TORCH.LOAD ---
                        torch.load = original_torch_load
                        logger.debug("Restored original torch.load after CDSP weights loading attempt.")
                        # --- END RESTORE ---
                else:
                    logger.warning(f"CDSP pretrained path specified for {model_architecture_class}, but currently only ViT models are supported for CDSP weight loading here.")
            else:
                logger.info("No CDSP pretrained weights or fine-tuning checkpoint specified. Model will train from scratch or Timm default.")
    else: # If no resume_from_checkpoint is provided, load initial pretrained CDSP weights
        logger.info("No fine-tuning checkpoint specified. Checking for initial CDSP pre-trained weights.")
        if config['finetune']['pretrained_cdsp_path']:
            if model_architecture_class == 'SelfSupervisedViTWithATS':
                logger.info(f"Loading initial CDSP pretrained weights from: {config['finetune']['pretrained_cdsp_path']}")
                current_model_module = model.module if isinstance(model, torch.nn.DataParallel) else model
                
                # --- START MONKEY PATCH FOR TORCH.LOAD (CDSP initial load) ---
                original_torch_load = torch.load
                def _patched_torch_load_for_cdsp_initial(*args, **kwargs):
                    kwargs['weights_only'] = False
                    return original_torch_load(*args, **kwargs)
                torch.load = _patched_torch_load_for_cdsp_initial
                logger.debug("Temporarily patched torch.load for initial CDSP weights loading to use weights_only=False.")
                # --- END MONKEY PATCH ---

                try:
                    load_pretrained_weights(current_model_module, config['finetune']['pretrained_cdsp_path'], module_key='model_state_dict', main_logger=logger)
                    logger.info("CDSP pretrained weights loaded successfully (via patched torch.load).")
                except Exception as e:
                    logger.error(f"Error loading initial CDSP pretrained weights from {config['finetune']['pretrained_cdsp_path']}: {e}")
                finally:
                    # --- RESTORE ORIGINAL TORCH.LOAD ---
                    torch.load = original_torch_load
                    logger.debug("Restored original torch.load after initial CDSP weights loading attempt.")
                    # --- END RESTORE ---
            else:
                logger.warning(f"CDSP pretrained path specified for {model_architecture_class}, but currently only ViT models are supported for CDSP weight loading here.")
        else:
            logger.info("No CDSP pretrained weights or fine-tuning checkpoint specified. Model will train from scratch or Timm default.")

    # Wrap model with DataParallel *after* loading initial/resumed weights and moving to device
    if torch.cuda.device_count() > 1 and device.type == 'cuda': # Only use DataParallel if on CUDA and multiple GPUs
        logger.info(f"Using {torch.cuda.device_count()} GPUs with DataParallel.")
        model = torch.nn.DataParallel(model)

    # If early_stopping is enabled, initialize it
    early_stopping = None
    if config['finetune']['early_stopping']['patience'] > 0:
        early_stopping = EarlyStopping(patience=config['finetune']['early_stopping']['patience'],
                                       verbose=True,
                                       delta=config['finetune']['early_stopping']['delta'],
                                       path=os.path.join(config['results']['checkpoint_dir'], f"{config['experiment_name']}_best_earlystop.pth"),
                                       trace_func=logger.info,
                                       drive_backup_dir=config['results'].get('drive_backup_checkpoint_dir'))
        # If resuming, update early_stopping with the best_val_metric loaded
        early_stopping.best_score = best_val_metric 


    # --- Training & Validation Loop ---
    logger.info("Starting fine-tuning loop...")
    logger.info(f"Training will run from epoch {start_epoch + 1} to {config['finetune']['epochs']}") 

    for epoch in range(start_epoch, config['finetune']['epochs']):
        # Ensure model is in train mode (important after potential eval in previous epoch)
        model.train()
        total_train_loss = 0

        # Reset progress bar for each epoch
        progress_bar_train = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{config['finetune']['epochs']} [Train]", leave=False)

        for batch_idx, (images, labels) in enumerate(progress_bar_train):
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)

            optimizer.zero_grad()
            
            with torch.amp.autocast(device_type='cuda', enabled=config['finetune']['use_amp'] and device.type == 'cuda'):
                outputs = model(images)
                loss = criterion(outputs, labels.float()) # Ensure labels are float32 for BCEWithLogitsLoss

            if isinstance(model, torch.nn.DataParallel):
                loss = loss.mean() # If DataParallel, loss is a tensor with loss per GPU, take mean

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_train_loss += loss.item()
            progress_bar_train.set_postfix({'loss': loss.item()})

        avg_train_loss = total_train_loss / len(train_loader)
        logger.info(f"Epoch {epoch+1} Train Loss: {avg_train_loss:.4f}, Current LR: {optimizer.param_groups[0]['lr']:.6f}")

        # Validation
        model.eval() # Set model to evaluation mode
        all_preds = []
        all_targets = []
        total_val_loss = 0

        progress_bar_val = tqdm(val_loader, desc=f"Epoch {epoch+1}/{config['finetune']['epochs']} [Val]", leave=False)
        with torch.no_grad(): # Disable gradient calculations for validation
            for images, labels in progress_bar_val:
                images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
                
                with torch.amp.autocast(device_type='cuda', enabled=config['finetune']['use_amp'] and device.type == 'cuda'):
                    outputs = model(images)
                    loss = criterion(outputs, labels.float())

                if isinstance(model, torch.nn.DataParallel): 
                    loss = loss.mean()
                total_val_loss += loss.item()

                preds = torch.sigmoid(outputs) # Apply sigmoid to get probabilities
                all_preds.append(preds.cpu().numpy())
                all_targets.append(labels.cpu().numpy())

        avg_val_loss = total_val_loss / len(val_loader)
        all_preds = np.concatenate(all_preds, axis=0)
        all_targets = np.concatenate(all_targets, axis=0)

        # Calculate evaluation metrics
        val_metrics = calculate_metrics(all_targets, all_preds, disease_labels, threshold=0.5)
        val_auc_macro = val_metrics.get('auc_macro', 0.0) # Ensure AUC macro is retrieved

        logger.info(f"Epoch {epoch+1} Val Loss: {avg_val_loss:.4f}, Val AUC Macro: {val_auc_macro:.4f}")
        for k, v in val_metrics.items():
            if isinstance(v, float) or isinstance(v, list):
                if isinstance(v, float):
                    logger.info(f"  {k}: {v:.4f}")
                else: # For list of values (e.g., per-class metrics)
                    logger.info(f"  {k}: {v}")


        # Scheduler step (after validation metrics are calculated)
        if scheduler_type == 'ReduceLROnPlateau':
            scheduler.step(val_auc_macro)
        else: # For CosineAnnealingLR (steps every epoch)
            scheduler.step()

        # Save checkpoint (consider save_freq for periodic saves, and always save last)
        # Get the actual model module if DataParallel is used
        current_model_module_to_save = model.module if isinstance(model, torch.nn.DataParallel) else model
        
        checkpoint_dir = config['results']['checkpoint_dir']
        os.makedirs(checkpoint_dir, exist_ok=True)

        # Always save 'last' checkpoint
        last_checkpoint_name = f"{config['experiment_name']}_last.pth"
        last_checkpoint_path = os.path.join(checkpoint_dir, last_checkpoint_name)
        save_checkpoint({
            'epoch': epoch + 1, # Save the epoch that *just completed*
            'model_state_dict': current_model_module_to_save.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'best_val_metric': best_val_metric, # Always save current best_val_metric
            'disease_labels': disease_labels,
            'config': OmegaConf.to_container(config, resolve=True) # Save resolved config
        }, is_best=False, filename=last_checkpoint_path)
        logger.info(f"Last model checkpoint saved locally to {last_checkpoint_path}")

        drive_backup_dir = config['results'].get('drive_backup_checkpoint_dir')
        if drive_backup_dir: # Only attempt backup if dir is specified
            try:
                os.makedirs(drive_backup_dir, exist_ok=True)
                drive_backup_path_full = os.path.join(drive_backup_dir, last_checkpoint_name)
                shutil.copy(last_checkpoint_path, drive_backup_path_full)
                logger.info(f"Successfully backed up '{last_checkpoint_name}' to Google Drive.")
            except Exception as e:
                logger.warning(f"Could not back up '{last_checkpoint_name}' to Google Drive. Error: {e}")

        # Save specific epoch checkpoint based on save_freq
        save_freq = config['finetune'].get('save_freq', 10) # Get save frequency from config, default 10
        if (epoch + 1) % save_freq == 0 or (epoch + 1) == config['finetune']['epochs']:
            epoch_checkpoint_name = f"{config['experiment_name']}_epoch_{epoch + 1}.pth"
            epoch_checkpoint_path = os.path.join(checkpoint_dir, epoch_checkpoint_name)
            save_checkpoint({
                'epoch': epoch + 1,
                'model_state_dict': current_model_module_to_save.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_val_metric': best_val_metric,
                'disease_labels': disease_labels,
                'config': OmegaConf.to_container(config, resolve=True)
            }, is_best=False, filename=epoch_checkpoint_path)
            logger.info(f"Checkpoint saved locally at epoch {epoch+1} to {epoch_checkpoint_path}")

            if drive_backup_dir:
                try:
                    os.makedirs(drive_backup_dir, exist_ok=True)
                    drive_backup_path_full = os.path.join(drive_backup_dir, epoch_checkpoint_name)
                    shutil.copy(epoch_checkpoint_path, drive_backup_path_full)
                    logger.info(f"Successfully backed up '{epoch_checkpoint_name}' to Google Drive.")
                except Exception as e:
                    logger.warning(f"Could not back up '{epoch_checkpoint_name}' to Google Drive. Error: {e}")

        # Logic for saving the BEST model (based on val_auc_macro)
        if val_auc_macro > best_val_metric: # For 'max' mode, if current is better than best
            best_val_metric = val_auc_macro # Update best metric
            # Save the new best model checkpoint
            best_checkpoint_name = f"{config['experiment_name']}_best.pth"
            best_checkpoint_path = os.path.join(checkpoint_dir, best_checkpoint_name)
            save_checkpoint({
                'epoch': epoch + 1,
                'model_state_dict': current_model_module_to_save.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_val_metric': best_val_metric,
                'disease_labels': disease_labels,
                'config': OmegaConf.to_container(config, resolve=True)
            }, is_best=True, filename=best_checkpoint_path) # is_best=True will typically copy to 'best' name
            logger.info(f"New best validation AUC Macro: {best_val_metric:.4f}. Best model checkpoint saved locally to {best_checkpoint_path}")

            if drive_backup_dir:
                try:
                    os.makedirs(drive_backup_dir, exist_ok=True)
                    drive_backup_path_full = os.path.join(drive_backup_dir, best_checkpoint_name)
                    shutil.copy(best_checkpoint_path, drive_backup_path_full)
                    logger.info(f"Successfully backed up '{best_checkpoint_name}' to Google Drive.")
                except Exception as e:
                    logger.warning(f"Could not back up '{best_checkpoint_name}' to Google Drive. Error: {e}")

        # Early stopping check
        if early_stopping:
            # Note: EarlyStopping typically expects the score to monitor.
            # It will save the model based on its internal logic.
            early_stopping(val_auc_macro, current_model_module_to_save, epoch)
            if early_stopping.early_stop:
                logger.info("Early stopping triggered.")
                break # Exit the training loop


    logger.info(f"Fine-tuning finished. Best Val AUC Macro achieved: {best_val_metric:.4f}")
    # Return path to the best model checkpoint that was saved
    return os.path.join(config['results']['checkpoint_dir'], f"{config['experiment_name']}_best.pth")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description="Supervised Fine-tuning after CDSP")
    parser.add_argument('--config_path', type=str, required=True, help="Path to the fine-tuning config YAML file")
    parser.add_argument('--resume_from_checkpoint', type=str, default=None,
                        help="Path to a fine-tuning checkpoint file (.pth) to resume training from. "
                             "If not provided, training starts from `pretrained_cdsp_path` or scratch.")
    args = parser.parse_args()

    # Pass the new resume_from_checkpoint argument to the main function
    final_best_model_path = finetune_main(args.config_path, args.resume_from_checkpoint)

    # Re-initialize logger for final print, as finetune_main might have completed.
    # This ensures log messages appear in console even if script ends.
    # This also needs to load the config to get the log_dir.
    try:
        temp_config = OmegaConf.load(args.config_path)
        # Ensure final_logger is set to info level, as debug logs might be too verbose at the end
        final_logger = setup_logging(os.path.join(temp_config['logging']['log_dir'], 'finetune.log'), level=logging.INFO)
        final_logger.info("Fine-tuning process completed.")
        if final_best_model_path:
            final_logger.info(f"Best model saved at: {final_best_model_path}")
        final_logger.info("You can now run the evaluation script to test the model performance.")
        final_logger.info(f"Example command: python evaluation/evaluate.py --config_path {args.config_path} --model_checkpoint {final_best_model_path}")
    except Exception as e:
        print(f"Fine-tuning completed. Error during final logging setup: {e}")
        print("You can now run the evaluation script to test the model performance.")