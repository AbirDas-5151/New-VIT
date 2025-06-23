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
from torch.utils.tensorboard import SummaryWriter
import pandas as pd

from src.data_processing.data_loader import get_data_loaders
from src.models.custom_vit_ats import SelfSupervisedViTWithATS
from src.models.custom_resnet_ats import ResNetWithATS
from src.evaluation.metrics import calculate_metrics
from src.utils import setup_logging, EarlyStopping
try:
    from .train_utils import save_checkpoint, load_pretrained_weights
except ImportError:
    from src.train_utils import save_checkpoint, load_pretrained_weights

import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)

# Optional CutMix function
def cutmix_data(x, y, alpha=1.0):
    '''Returns mixed inputs, pairs of targets, and lambda'''
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1
    batch_size = x.size()[0]
    index = torch.randperm(batch_size).to(x.device)

    bbx1, bby1, bbx2, bby2 = rand_bbox(x.size(), lam)
    x[:, :, bbx1:bbx2, bby1:bby2] = x[index, :, bbx1:bbx2, bby1:bby2]
    y_a, y_b = y, y[index]
    lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (x.size()[-1] * x.size()[-2]))
    return x, y_a, y_b, lam

def rand_bbox(size, lam):
    W = size[2]
    H = size[3]
    cut_rat = np.sqrt(1. - lam)
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)

    # uniform
    cx = np.random.randint(W)
    cy = np.random.randint(H)

    bbx1 = np.clip(cx - cut_w // 2, 0, W)
    bby1 = np.clip(cy - cut_h // 2, 0, H)
    bbx2 = np.clip(cx + cut_w // 2, 0, W)
    bby2 = np.clip(cy + cut_h // 2, 0, H)

    return bbx1, bby1, bbx2, bby2

def finetune_main(config_path, resume_from_checkpoint=None):
    config = OmegaConf.load(config_path)

    experiment_log_dir = os.path.join(config['logging']['log_dir'], config['experiment_name'])
    os.makedirs(experiment_log_dir, exist_ok=True)

    logger = setup_logging(os.path.join(experiment_log_dir, 'finetune.log'))
    logger.info(f"Resume from checkpoint: {resume_from_checkpoint if resume_from_checkpoint else 'None'}")

    tb_writer = SummaryWriter(log_dir=os.path.join(experiment_log_dir, 'tensorboard'))
    logger.info(f"TensorBoard logs at: {os.path.join(experiment_log_dir, 'tensorboard')}")

    history_filename = os.path.join(experiment_log_dir, 'finetune_history.csv')
    history = []

    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    logger.info(f"CUDA Available: {torch.cuda.is_available()}")
    if device.type == 'mps':
        logger.info(f"MPS Available: {torch.backends.mps.is_available()}")

    # Data loaders
    train_loader, val_loader, _, disease_labels = get_data_loaders(
        dataset_name=config['data']['dataset_name'],
        train_csv=config['data']['paths']['train_list_csv'],
        val_csv=config['data']['paths']['val_list_csv'],
        train_image_dir=config['data']['paths']['train_image_dir'],
        val_image_dir=config['data']['paths']['val_image_dir'],
        batch_size=config['finetune']['batch_size'],  # Tune batch size if memory permits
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
    logger.info(f"Data loaders ready. Classes: {num_classes}")

    model_architecture_class = config['model'].get('architecture_class', 'SelfSupervisedViTWithATS')
    model = None
    if model_architecture_class == 'SelfSupervisedViTWithATS':
        model = SelfSupervisedViTWithATS(
            model_name=config['model']['name'],
            num_classes=num_classes,
            pretrained=config['model'].get('pretrained_timm', False),
            ats_suppression_ratio=config['model'].get('ats', {}).get('suppression_ratio'),
            ats_locations=config['model'].get('ats', {}).get('locations'),
            global_pool=config['model'].get('global_pool')
        )
    elif model_architecture_class == 'ResNetWithATS':
        model = ResNetWithATS(config=config['model'], num_classes=num_classes)
    else:
        raise ValueError(f"Unknown model class: {model_architecture_class}")
    model = model.to(device)

    pos_weight = None
    if config['finetune']['loss'].get('use_class_balancing', False) and hasattr(train_loader.dataset, 'get_class_weights'):
        pos_weight = train_loader.dataset.get_class_weights().to(device)
        logger.info(f"Using class balancing with positive weights: {pos_weight}")

    label_smoothing = config['finetune'].get('label_smoothing_epsilon', 0.0)
    # If label smoothing > 0, use a custom BCE loss function (soft labels)
    def smooth_bce_loss(inputs, targets, smoothing=0.0):
        with torch.no_grad():
            targets = targets * (1 - smoothing) + 0.5 * smoothing
        return nn.BCEWithLogitsLoss(pos_weight=pos_weight)(inputs, targets)

    criterion = smooth_bce_loss if label_smoothing > 0 else nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = optim.AdamW(model.parameters(), lr=config['finetune']['optimizer']['lr'], weight_decay=config['finetune']['optimizer']['weight_decay'])

    scheduler_type = config['finetune']['scheduler'].get('type', 'CosineAnnealingWarmRestarts')
    if scheduler_type == 'ReduceLROnPlateau':
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode=config['finetune']['scheduler'].get('mode', 'max'),
            factor=config['finetune']['scheduler'].get('factor', 0.1),
            patience=config['finetune']['scheduler']['patience'],
            min_lr=config['finetune']['scheduler'].get('min_lr', 1e-7),
            verbose=config['finetune']['scheduler'].get('verbose', True)
        )
    elif scheduler_type == 'CosineAnnealingWarmRestarts':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer,
            T_0=config['finetune']['scheduler'].get('T_0', 10),
            T_mult=config['finetune']['scheduler'].get('T_mult', 2),
            eta_min=config['finetune']['scheduler'].get('min_lr', 1e-7)
        )
    elif scheduler_type == 'CosineAnnealingLR':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=config['finetune']['epochs'],
            eta_min=config['finetune']['optimizer']['lr'] * 0.01
        )
    else:
        raise ValueError(f"Unsupported scheduler type: {scheduler_type}")

    scaler = GradScaler(enabled=config['finetune']['use_amp'] and device.type == 'cuda')

    start_epoch = 0
    best_val_metric = -float('inf')

    evaluation_threshold_strategy = config.get('model', {}).get('evaluation_threshold', 'optimal_per_class')

    # Load checkpoint logic here (same as original part 1)
    # ...

    early_stopping = None
    if config['finetune']['early_stopping']['patience'] > 0:
        early_stopping = EarlyStopping(
            patience=config['finetune']['early_stopping']['patience'],
            verbose=True,
            delta=config['finetune']['early_stopping']['delta'],
            path=os.path.join(config['results']['checkpoint_dir'], f"{config['experiment_name']}_best_earlystop.pth"),
            trace_func=logger.info,
            drive_backup_dir=config['results'].get('drive_backup_checkpoint_dir')
        )
        early_stopping.best_score = best_val_metric

    # Load existing history if resuming (same as original)

    if torch.cuda.device_count() > 1 and device.type == 'cuda':
        logger.info(f"Using {torch.cuda.device_count()} GPUs with DataParallel.")
        model = torch.nn.DataParallel(model)

    # --- Training loop ---
    logger.info(f"Starting training from epoch {start_epoch + 1} to {config['finetune']['epochs']}")

    for epoch in range(start_epoch, config['finetune']['epochs']):
        model.train()
        total_train_loss = 0
        progress_bar_train = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{config['finetune']['epochs']} [Train]", leave=False)

        for batch_idx, (images, labels) in enumerate(progress_bar_train):
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)

            optimizer.zero_grad()

            # Optional CutMix augmentation
            if config['finetune'].get('use_cutmix', False) and np.random.rand() < config['finetune'].get('cutmix_prob', 0.5):
                images, labels_a, labels_b, lam = cutmix_data(images, labels, alpha=1.0)
                with autocast(enabled=config['finetune']['use_amp'] and device.type == 'cuda'):
                    outputs = model(images)
                    loss = lam * criterion(outputs, labels_a.float()) + (1 - lam) * criterion(outputs, labels_b.float())
            else:
                with autocast(enabled=config['finetune']['use_amp'] and device.type == 'cuda'):
                    outputs = model(images)
                    loss = criterion(outputs, labels.float())

            if isinstance(model, torch.nn.DataParallel):
                loss = loss.mean()

            scaler.scale(loss).backward()
            # Gradient clipping to stabilize training
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            total_train_loss += loss.item()
            progress_bar_train.set_postfix({'loss': loss.item()})

            global_step = epoch * len(train_loader) + batch_idx
            tb_writer.add_scalar('Loss/train_batch', loss.item(), global_step)

        avg_train_loss = total_train_loss / len(train_loader)
        current_lr = optimizer.param_groups[0]['lr']

        logger.info(f"Epoch {epoch + 1} Train Loss: {avg_train_loss:.4f}, LR: {current_lr:.6f}")
        tb_writer.add_scalar('Loss/train_epoch', avg_train_loss, epoch + 1)
        tb_writer.add_scalar('LearningRate/train', current_lr, epoch + 1)

        

        # Validation
        model.eval()
        all_preds = []
        all_targets = []
        total_val_loss = 0
        progress_bar_val = tqdm(val_loader, desc=f"Epoch {epoch + 1}/{config['finetune']['epochs']} [Val]", leave=False)

        with torch.no_grad():
            for images, labels in progress_bar_val:
                images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
                with autocast(enabled=config['finetune']['use_amp'] and device.type == 'cuda'):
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

        logger.info(f"Epoch {epoch + 1} Val Loss: {avg_val_loss:.4f}, Val AUC Macro: {val_auc_macro:.4f}")
        for k, v in val_metrics.items():
            if isinstance(v, float):
                logger.info(f"  {k}: {v:.4f}")
            elif isinstance(v, list) or isinstance(v, np.ndarray):
                logger.info(f"  {k}: {v}")

        tb_writer.add_scalar('Loss/val_epoch', avg_val_loss, epoch + 1)
        tb_writer.add_scalar('Metrics/Val_AUC_Macro', val_auc_macro, epoch + 1)
        for k, v in val_metrics.items():
            if isinstance(v, float):
                tb_writer.add_scalar(f'Metrics/Val_{k}', v, epoch + 1)
            elif isinstance(v, dict):
                for sub_k, sub_v in v.items():
                    if isinstance(sub_v, float):
                        tb_writer.add_scalar(f'Metrics/Val_{k}/{sub_k}', sub_v, epoch + 1)

        # Append to history CSV
        epoch_data = {
            'epoch': epoch + 1,
            'train_loss': avg_train_loss,
            'val_loss': avg_val_loss,
            'val_auc_macro': val_auc_macro,
            'learning_rate': current_lr
        }
        for k, v in val_metrics.items():
            if isinstance(v, float):
                epoch_data[f'val_{k}'] = v
        history.append(epoch_data)
        history_df = pd.DataFrame(history)
        os.makedirs(os.path.dirname(history_filename), exist_ok=True)
        history_df.to_csv(history_filename, index=False)
        logger.info(f"Training history saved to {history_filename}")

        # Scheduler step
        if scheduler_type == 'ReduceLROnPlateau':
            scheduler.step(val_auc_macro)
        else:
            scheduler.step()

        # Save checkpoints (last, epoch, best)
        current_model_module = model.module if isinstance(model, torch.nn.DataParallel) else model

        checkpoint_dir = config['results']['checkpoint_dir']
        os.makedirs(checkpoint_dir, exist_ok=True)

        # Last checkpoint
        last_checkpoint_path = os.path.join(checkpoint_dir, f"{config['experiment_name']}_last.pth")
        save_checkpoint({
            'epoch': epoch + 1,
            'model_state_dict': current_model_module.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'best_val_metric': best_val_metric,
            'disease_labels': disease_labels,
            'config': OmegaConf.to_container(config, resolve=True)
        }, is_best=False, filename=last_checkpoint_path)
        logger.info(f"Last checkpoint saved: {last_checkpoint_path}")

        # Google Drive backup
        drive_backup_dir = config['results'].get('drive_backup_checkpoint_dir')
        if drive_backup_dir:
            try:
                os.makedirs(drive_backup_dir, exist_ok=True)
                shutil.copy(last_checkpoint_path, os.path.join(drive_backup_dir, os.path.basename(last_checkpoint_path)))
                logger.info(f"Backed up last checkpoint to Google Drive: {drive_backup_dir}")
            except Exception as e:
                logger.warning(f"Drive backup failed: {e}")

        # Epoch checkpoints
        save_freq = config['finetune'].get('save_freq', 10)
        if (epoch + 1) % save_freq == 0 or (epoch + 1) == config['finetune']['epochs']:
            epoch_checkpoint_path = os.path.join(checkpoint_dir, f"{config['experiment_name']}_epoch_{epoch+1}.pth")
            save_checkpoint({
                'epoch': epoch + 1,
                'model_state_dict': current_model_module.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_val_metric': best_val_metric,
                'disease_labels': disease_labels,
                'config': OmegaConf.to_container(config, resolve=True)
            }, is_best=False, filename=epoch_checkpoint_path)
            logger.info(f"Epoch checkpoint saved: {epoch_checkpoint_path}")

            if drive_backup_dir:
                try:
                    shutil.copy(epoch_checkpoint_path, os.path.join(drive_backup_dir, os.path.basename(epoch_checkpoint_path)))
                    logger.info(f"Backed up epoch checkpoint to Google Drive: {drive_backup_dir}")
                except Exception as e:
                    logger.warning(f"Drive backup failed: {e}")

        # Best checkpoint
        if val_auc_macro > best_val_metric:
            best_val_metric = val_auc_macro
            best_checkpoint_path = os.path.join(checkpoint_dir, f"{config['experiment_name']}_best.pth")
            save_checkpoint({
                'epoch': epoch + 1,
                'model_state_dict': current_model_module.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_val_metric': best_val_metric,
                'disease_labels': disease_labels,
                'config': OmegaConf.to_container(config, resolve=True)
            }, is_best=True, filename=best_checkpoint_path)
            logger.info(f"New best checkpoint saved with Val AUC Macro: {best_val_metric:.4f}")

            if drive_backup_dir:
                try:
                    shutil.copy(best_checkpoint_path, os.path.join(drive_backup_dir, os.path.basename(best_checkpoint_path)))
                    logger.info(f"Backed up best checkpoint to Google Drive: {drive_backup_dir}")
                except Exception as e:
                    logger.warning(f"Drive backup failed: {e}")

        # Early stopping
        if early_stopping:
            early_stopping(val_auc_macro, current_model_module, epoch)
            if early_stopping.early_stop:
                logger.info("Early stopping triggered.")
                break

    logger.info(f"Training complete. Best Val AUC Macro: {best_val_metric:.4f}")

    tb_writer.close()
    return os.path.join(config['results']['checkpoint_dir'], f"{config['experiment_name']}_best.pth")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description="Fine-tune model after CDSP pretraining")
    parser.add_argument('--config_path', type=str, required=True, help="Config YAML file path")
    parser.add_argument('--resume_from_checkpoint', type=str, default=None, help="Checkpoint path to resume from")
    args = parser.parse_args()

    best_model_path = finetune_main(args.config_path, args.resume_from_checkpoint)

    # Final logging
    try:
        temp_config = OmegaConf.load(args.config_path)
        final_log_dir = os.path.join(temp_config['logging']['log_dir'], temp_config['experiment_name'])
        final_logger = setup_logging(os.path.join(final_log_dir, 'finetune_final.log'))
        final_logger.info("Fine-tuning process finished.")
        final_logger.info(f"Best model saved at: {best_model_path}")
        final_logger.info(f"Run evaluation with: python evaluation/evaluate.py --config_path {args.config_path} --model_checkpoint {best_model_path}")
    except Exception as e:
        print(f"Fine-tuning completed. Error in final logger setup: {e}")
        print(f"Best model at: {best_model_path}")
