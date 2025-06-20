import torch
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
import os
import yaml
import sys
from tqdm import tqdm
import pandas as pd
import shutil # Added for file copying

from src.data_processing.data_loader import get_data_loaders
from src.models.custom_vit_ats import SelfSupervisedViTWithATS
from src.self_supervision.cdsp_module import CDSPModule
from src.utils import setup_logging, save_checkpoint # Assuming save_checkpoint is just a utility that saves, not handles backups

# Environment settings for debugging
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
#os.environ['CUDA_VISIBLE_DEVICES'] = ''  # Force CPU (optional for now)

def cdsp_pretrain_main(config_path):
    # Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    logger = setup_logging(os.path.join(config['logging']['log_dir'], 'cdsp_pretrain.log'))
    logger.info(f"Starting CDSP Pretraining with config: {config}")

    # --- Device Setup ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("CUDA Available:", torch.cuda.is_available())
    print("Using device:", device)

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

    if torch.cuda.device_count() > 1:
        logger.info(f"Using {torch.cuda.device_count()} GPUs with DataParallel.")
        cdsp_model = torch.nn.DataParallel(cdsp_model)

    optimizer = optim.AdamW(cdsp_model.parameters(), lr=config['pretrain']['optimizer']['lr'], weight_decay=config['pretrain']['optimizer']['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config['pretrain']['epochs'], eta_min=0)
    scaler = GradScaler(enabled=config['pretrain']['use_amp'])

    # --- Debug 1st Batch ---
    logger.info("Running 1st batch FOR DEBUG on GPU if available …")
    cdsp_model.train()
    it = iter(train_loader)
    try:
        (images1, images2), _ = next(it)
        images1 = images1.to(device)
        images2 = images2.to(device)
        loss, z1, z2 = cdsp_model(images1, images2)
        #print("[DEBUG] images1.shape, images2.shape:", images1.shape, images2.shape)
        #print("[DEBUG] loss:", loss.item())
    except Exception:
        import traceback; traceback.print_exc()
        raise RuntimeError("❌ Debug run failed—inspect traceback above")

    # --- Training Loop ---
    total_epochs = config['pretrain']['epochs']
    history = [] # List to store training history
    for epoch in range(total_epochs):
        print(f"\n--- Epoch {epoch+1}/{total_epochs} ---")  # 👈 Clear epoch print
        cdsp_model.train()
        total_loss = 0

        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{total_epochs}", leave=False)
        for (images1, images2), _ in progress_bar:
            images1 = images1.to(device, non_blocking=True)
            images2 = images2.to(device, non_blocking=True)

            #print(f"[Train] images1.shape={images1.shape}, images2.shape={images2.shape}")
            optimizer.zero_grad()

            with autocast(enabled=config['pretrain']['use_amp']):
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
        history_filename = os.path.join(config['results']['checkpoint_dir'], 'cdsp_pretrain_history.csv')
        os.makedirs(os.path.dirname(history_filename), exist_ok=True)
        history_df.to_csv(history_filename, index=False)
        logger.info(f"Training history saved to {history_filename}")


        # --- Save Checkpoint and Backup to Google Drive ---
        if (epoch + 1) % config['pretrain']['save_freq'] == 0 or (epoch + 1) == total_epochs:
            print(f"Saving checkpoint at epoch {epoch+1} ...")
            checkpoint_dir = config['results']['checkpoint_dir']
            os.makedirs(checkpoint_dir, exist_ok=True)
            checkpoint_path = os.path.join(checkpoint_dir, f"cdsp_pretrained_epoch_{epoch+1}.pth")

            backbone_state_dict = cdsp_model.module.backbone.state_dict() if isinstance(cdsp_model, torch.nn.DataParallel) else cdsp_model.backbone.state_dict()
            save_checkpoint({
                'epoch': epoch + 1,
                'model_name': config['model']['name'],
                'backbone_state_dict': backbone_state_dict,
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'config': config
            }, filename=checkpoint_path)
            logger.info(f"Pretrained backbone saved locally to {checkpoint_path}")

            # --- START OF NEW AUTOMATIC BACKUP CODE ---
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
    args = parser.parse_args()
    cdsp_pretrain_main(args.config_path)
    print("Pretraining completed successfully.")