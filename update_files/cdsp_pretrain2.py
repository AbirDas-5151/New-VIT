import torch
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
import os
import yaml
import sys
from tqdm import tqdm
import pandas as pd
import shutil # Added for file copying
import logging # Ensure logging is imported here for direct use

from src.data_processing.data_loader import get_data_loaders
from src.models.custom_vit_ats import SelfSupervisedViTWithATS
from src.self_supervision.cdsp_module import CDSPModule
from src.utils import setup_logging, save_checkpoint # Assuming save_checkpoint is just a utility that saves, not handles backups

# Environment settings for debugging
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
#os.environ['CUDA_VISIBLE_DEVICES'] = ''  # Force CPU (optional for now)

def cdsp_pretrain_main(config_path, resume_from_checkpoint=None): # --- MODIFIED: Added resume_from_checkpoint argument ---
    # Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    logger = setup_logging(os.path.join(config['logging']['log_dir'], 'cdsp_pretrain.log'))
    logger.info(f"Starting CDSP Pretraining with config: {config}")

    # --- Device Setup ---
    # --- MODIFIED: Added MPS check for M1 Mac compatibility ---
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available(): # Check for Apple Silicon GPU (MPS)
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    
    # If using MPS, set default device for new tensors
    if device.type == "mps":
        torch.set_default_device(device)

    print("Using device:", device)
    if device.type == "cuda":
        print("CUDA Available:", torch.cuda.is_available())
    elif device.type == "mps":
        print("MPS Available:", torch.backends.mps.is_available())


    # --- Data Loaders ---
    train_loader, _, _, disease_labels = get_data_loaders(
        dataset_name=config['data']['dataset_name'],
        train_csv=config['data']['paths']['train_val_list_csv'],
        val_csv=None, # Val loader not used in pretrain, can be None
        train_image_dir=config['data']['paths']['image_dir'], # Use specific train image dir from provided config
        val_image_dir=None, # Val image dir not used
        batch_size=config['pretrain']['batch_size'],
        image_size=config['model']['image_size'],
        num_workers=config['data']['num_workers'],
        use_rand_augment=config['pretrain']['augmentations']['use_rand_augment'],
        rand_augment_n=config['pretrain']['augmentations']['rand_augment_n'],
        rand_augment_m=config['pretrain']['augmentations']['rand_augment_m'],
        self_supervised=True
    )
    logger.info(f"Data loaders created. Training on {config['data']['dataset_name']}.")

    # --- Model ---
    backbone_model = SelfSupervisedViTWithATS(
        model_name=config['model']['name'],
        num_classes=len(disease_labels),
        pretrained=config['model']['pretrained_timm'],
        ats_suppression_ratio=config['model']['ats']['suppression_ratio'],
        ats_locations=config['model']['ats']['locations'],
        global_pool=config['model']['global_pool']
    ).to(device)

    cdsp_model = CDSPModule(
        backbone_model=backbone_model,
        feature_dim=backbone_model.backbone.embed_dim,
        projection_hidden_dim=config['pretrain']['cdsp']['projection_hidden_dim'],
        projection_out_dim=config['pretrain']['cdsp']['projection_out_dim'],
        contrastive_loss_type=config['pretrain']['cdsp']['loss_type'],
        temperature=config['pretrain']['cdsp']['temperature'],
        barlow_lambda=config['pretrain']['cdsp']['barlow_lambda']
    ).to(device)

    if torch.cuda.device_count() > 1 and device.type == "cuda": # Ensure DataParallel only for CUDA
        logger.info(f"Using {torch.cuda.device_count()} GPUs with DataParallel.")
        cdsp_model = torch.nn.DataParallel(cdsp_model)

    optimizer = optim.AdamW(cdsp_model.parameters(), lr=config['pretrain']['optimizer']['lr'], weight_decay=config['pretrain']['optimizer']['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config['pretrain']['epochs'], eta_min=0)
    scaler = GradScaler(enabled=config['pretrain']['use_amp'] and device.type == "cuda") # --- MODIFIED: AMP only for CUDA ---

    start_epoch = 0 # --- NEW ADDITION: Default starting epoch ---

    # --- NEW ADDITION: Checkpoint Loading Logic ---
    if resume_from_checkpoint:
        if os.path.exists(resume_from_checkpoint):
            logger.info(f"Attempting to resume training from checkpoint: {resume_from_checkpoint}")
            try:
                checkpoint = torch.load(resume_from_checkpoint, map_location=device)

                # Load model state dict
                # If model is DataParallel, load into .module
                if isinstance(cdsp_model, torch.nn.DataParallel):
                    cdsp_model.module.load_state_dict(checkpoint['model_state_dict'])
                else:
                    cdsp_model.load_state_dict(checkpoint['model_state_dict'])
                logger.info("Model state loaded successfully.")

                optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

                if 'scheduler_state_dict' in checkpoint and scheduler is not None:
                    scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
                    logger.info("Scheduler state loaded.")
                else:
                    logger.warning("Scheduler state not found in checkpoint or scheduler is None. Skipping scheduler state load.")

                start_epoch = checkpoint['epoch'] # The checkpoint saves the epoch that was *just completed*
                logger.info(f"Resuming training from epoch {start_epoch + 1} (checkpoint was at end of epoch {start_epoch}).")
                print(f"[INFO] ✅ Resuming from epoch {start_epoch + 1}")


                # You might want to update config based on the loaded checkpoint's config if it matters
                # For example: config.update(checkpoint.get('config', {}))
                # But typically, you'd resume with the *current* config, only restoring weights/optim/scheduler/epoch

            except Exception as e:
                logger.error(f"Error loading checkpoint {resume_from_checkpoint}: {e}")
                logger.warning("Starting training from epoch 0 as checkpoint loading failed.")
                start_epoch = 0 # Fallback to starting from scratch if loading fails
        else:
            logger.warning(f"Checkpoint file not found at {resume_from_checkpoint}. Starting training from epoch 0.")
            start_epoch = 0
    # --- END NEW ADDITION: Checkpoint Loading Logic ---


    # --- Debug 1st Batch ---
    logger.info("Running 1st batch FOR DEBUG on GPU if available …")
    cdsp_model.train()
    it = iter(train_loader)
    try:
        (images1, images2), _ = next(it)
        images1 = images1.to(device)
        images2 = images2.to(device)
        with autocast(enabled=config['pretrain']['use_amp'] and device.type == "cuda"): # --- MODIFIED: AMP only for CUDA ---
            loss, z1, z2 = cdsp_model(images1, images2)
        #print("[DEBUG] images1.shape, images2.shape:", images1.shape, images2.shape)
        #print("[DEBUG] loss:", loss.item())
    except Exception:
        import traceback; traceback.print_exc()
        raise RuntimeError("❌ Debug run failed—inspect traceback above")

    # --- Training Loop ---
    total_epochs = config['pretrain']['epochs']
    history = [] # List to store training history

    # --- NEW ADDITION: Load existing history if resuming ---
    history_filename = os.path.join(config['results']['checkpoint_dir'], 'cdsp_pretrain_history.csv')
    if os.path.exists(history_filename) and start_epoch > 0:
        try:
            history_df = pd.read_csv(history_filename)
            history = history_df.to_dict('records') # Convert back to list of dicts
            logger.info(f"Loaded existing training history from {history_filename}.")
        except Exception as e:
            logger.warning(f"Could not load existing history from {history_filename}: {e}. Starting history anew.")
            history = []
    # --- END NEW ADDITION ---


    for epoch in range(start_epoch, total_epochs): # --- MODIFIED: Start loop from start_epoch ---
        print(f"\n--- Epoch {epoch+1}/{total_epochs} ---")  # 👈 Clear epoch print
        cdsp_model.train()
        total_loss = 0

        # --- MODIFIED: tqdm desc updated for current epoch number ---
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{total_epochs}", leave=False)
        for (images1, images2), _ in progress_bar:
            images1 = images1.to(device, non_blocking=True)
            images2 = images2.to(device, non_blocking=True)

            #print(f"[Train] images1.shape={images1.shape}, images2.shape={images2.shape}")
            optimizer.zero_grad()

            with autocast(enabled=config['pretrain']['use_amp'] and device.type == "cuda"): # --- MODIFIED: AMP only for CUDA ---
                loss, feat1, feat2 = cdsp_model(images1, images2)
            #print(f"[Model] loss={loss.item():.4f}, feat1.shape={feat1.shape}, feat2.shape={feat2.shape}")

            if isinstance(cdsp_model, torch.nn.DataParallel):
                loss = loss.mean()

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            progress_bar.set_postfix({'loss': loss.item(), 'lr': optimizer.param_groups[0]['lr']})

        avg_loss = total_loss / len(train_loader)
        logger.info(f"Epoch {epoch+1}/{total_epochs}, Avg Loss: {avg_loss:.4f}, LR: {optimizer.param_groups[0]['lr']:.6f}")
        scheduler.step()

        # --- Save History ---
        # The history CSV should also ideally be backed up, but for now, we'll keep it local
        # If you want to backup history, you'd add a similar shutil.copy logic here.
        history.append({'epoch': epoch + 1, 'train_loss': avg_loss})
        history_df = pd.DataFrame(history)
        # --- MODIFIED: history_filename defined once at the top
        os.makedirs(os.path.dirname(history_filename), exist_ok=True)
        history_df.to_csv(history_filename, index=False)
        logger.info(f"Training history saved to {history_filename}")


        # --- Save Checkpoint and Backup to Google Drive ---
        if (epoch + 1) % config['pretrain']['save_freq'] == 0 or (epoch + 1) == total_epochs:
            print(f"Saving checkpoint at epoch {epoch+1} ...")
            checkpoint_dir = config['results']['checkpoint_dir']
            os.makedirs(checkpoint_dir, exist_ok=True)
            checkpoint_path = os.path.join(checkpoint_dir, f"cdsp_pretrained_epoch_{epoch+1}.pth")

            # --- MODIFIED: Get model state dict correctly based on DataParallel or not ---
            model_to_save = cdsp_model.module if isinstance(cdsp_model, torch.nn.DataParallel) else cdsp_model
            
            save_checkpoint({
                'epoch': epoch + 1,
                'model_name': config['model']['name'],
                'model_state_dict': model_to_save.state_dict(),# --- MODIFIED: Save entire cdsp_model state_dict ---
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'config': config # Save config for reference
            }, filename=checkpoint_path)
            logger.info(f"Pretrained model checkpoint saved locally to {checkpoint_path}")

            # --- START OF NEW AUTOMATIC BACKUP CODE (already good, just including for completeness) ---
            drive_backup_dir = config['results'].get('drive_backup_checkpoint_dir')

            if drive_backup_dir and os.path.exists(checkpoint_path):
                try:
                    # Ensure the target directory on Drive exists
                    os.makedirs(drive_backup_dir, exist_ok=True)

                    # Construct the full path for the backup file on Drive
                    backup_filename = os.path.basename(checkpoint_path)
                    drive_backup_path_full = os.path.join(drive_backup_dir, backup_filename)

                    shutil.copy(checkpoint_path, drive_backup_path_full)
                    logger.info(f"Successfully backed up '{backup_filename}' to Google Drive: {drive_backup_path_full}")

                except Exception as e:
                    logger.warning(f"Could not back up checkpoint to Google Drive. Error: {e}")
            # --- END OF NEW AUTOMATIC BACKUP CODE ---

    logger.info("CDSP Pretraining finished.")

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description="CDSP Self-Supervised Pretraining")
    parser.add_argument('--config_path', type=str, required=True, help="Path to the pretraining config YAML file")
    # --- NEW ADDITION: Add resume_from_checkpoint argument ---
    parser.add_argument('--resume_from_checkpoint', type=str, default=None,
                        help='Path to a checkpoint file to resume training from.')
    args = parser.parse_args()
    
    # --- MODIFIED: Pass resume_from_checkpoint to the main function ---
    cdsp_pretrain_main(args.config_path, args.resume_from_checkpoint)
    print("Pretraining completed successfully.")