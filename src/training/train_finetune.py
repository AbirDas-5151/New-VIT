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
    from src.training.train_utils import save_checkpoint, load_pretrained_weights

import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)


# --- Focal Loss implementation ---
class FocalLoss(nn.Module):
    def __init__(self, alpha=1, gamma=2, reduction='mean', pos_weight=None):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        self.pos_weight = pos_weight

    def forward(self, inputs, targets):
        bce_loss = nn.functional.binary_cross_entropy_with_logits(
            inputs, targets, reduction='none', pos_weight=self.pos_weight)
        pt = torch.exp(-bce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


# --- Freeze/unfreeze backbone helper ---
def set_requires_grad(model, requires_grad):
    for param in model.parameters():
        param.requires_grad = requires_grad


def freeze_backbone(model, backbone_attr='backbone'):
    backbone = getattr(model, backbone_attr, None)
    if backbone:
        set_requires_grad(backbone, False)


def unfreeze_backbone(model, backbone_attr='backbone'):
    backbone = getattr(model, backbone_attr, None)
    if backbone:
        set_requires_grad(backbone, True)


# --- EMA helper class ---
class EMA:
    def __init__(self, model, decay=0.9999):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}

        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                assert name in self.shadow
                new_average = (1.0 - self.decay) * param.data + self.decay * self.shadow[name]
                self.shadow[name] = new_average.clone()

    def apply_shadow(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data.clone()
                param.data = self.shadow[name]

    def restore(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                param.data = self.backup[name]
        self.backup = {}


# --- CutMix and MixUp ---
def cutmix_data(x, y, alpha=1.0):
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

    cx = np.random.randint(W)
    cy = np.random.randint(H)

    bbx1 = np.clip(cx - cut_w // 2, 0, W)
    bby1 = np.clip(cy - cut_h // 2, 0, H)
    bbx2 = np.clip(cx + cut_w // 2, 0, W)
    bby2 = np.clip(cy + cut_h // 2, 0, H)

    return bbx1, bby1, bbx2, bby2


def mixup_data(x, y, alpha=1.0):
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1
    batch_size = x.size()[0]
    index = torch.randperm(batch_size).to(x.device)

    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


# --- Checkpoint loading ---
def load_checkpoint(checkpoint_path, model, optimizer=None, scheduler=None, scaler=None):
    checkpoint = torch.load(checkpoint_path, map_location='cpu',weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    if optimizer and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    if scheduler and 'scheduler_state_dict' in checkpoint:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    if scaler and 'scaler' in checkpoint:
        scaler.load_state_dict(checkpoint['scaler'])
    start_epoch = checkpoint.get('epoch', 0)
    best_val_metric = checkpoint.get('best_val_metric', -float('inf'))
    return start_epoch, best_val_metric


# --- Load pretrained CDSP weights with strict=False and filter projection head ---
def load_cdsp_pretrained_weights(model, pretrained_path, logger):
    if not pretrained_path or not os.path.exists(pretrained_path):
        logger.warning(f"Pretrained CDSP path not found or empty: {pretrained_path}")
        return
    logger.info(f"Loading pretrained CDSP weights from {pretrained_path}")
    checkpoint = torch.load(pretrained_path, map_location='cpu', weights_only=False)
    pretrained_dict = checkpoint.get('model_state_dict', checkpoint)
    model_dict = model.state_dict()

    prefix_to_remove = "backbone."

    # Remove only one 'backbone.' prefix and exclude projection head keys
    stripped_dict = {}
    for k, v in pretrained_dict.items():
        if k.startswith(prefix_to_remove):
            new_key = k[len(prefix_to_remove):]
        else:
            new_key = k
        # Exclude projection head keys (assuming keys like 'head.', 'proj.', or similar)
        if 'head' in new_key or 'proj' in new_key:
            continue
        stripped_dict[new_key] = v

    # Filter keys present in model and with matching shape
    filtered_dict = {k: v for k, v in stripped_dict.items() if k in model_dict and v.size() == model_dict[k].size()}

    if len(filtered_dict) == 0:
        logger.warning("⚠️ No matching keys found after prefix removal and filtering. Double-check your model and checkpoint.")
    else:
        logger.info(f"Loaded {len(filtered_dict)} pretrained weights (excluding projection head).")

    model_dict.update(filtered_dict)
    model.load_state_dict(model_dict)


# --- Main finetuning function ---
def finetune_main(config_path, resume_from_checkpoint=None):
    config = OmegaConf.load(config_path)

    experiment_log_dir = os.path.join(config['logging']['log_dir'], config['experiment_name'])
    os.makedirs(experiment_log_dir, exist_ok=True)

    # Create checkpoint directory if missing
    checkpoint_dir = config['results']['checkpoint_dir']
    os.makedirs(checkpoint_dir, exist_ok=True)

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

    # Load CDSP pretrained weights if not resuming checkpoint
    if not resume_from_checkpoint and config['finetune'].get('pretrained_cdsp_path', None):
        load_cdsp_pretrained_weights(model, config['finetune']['pretrained_cdsp_path'], logger)

    pos_weight = None
    if config['finetune']['loss'].get('use_class_balancing', False) and hasattr(train_loader.dataset, 'get_class_weights'):
        pos_weight = train_loader.dataset.get_class_weights().to(device)
        logger.info(f"Using class balancing with positive weights: {pos_weight}")

    label_smoothing = config['finetune'].get('label_smoothing_epsilon', 0.0)

    # Label smoothing loss wrapper
    def smooth_bce_loss(inputs, targets, smoothing=0.0):
        with torch.no_grad():
            targets = targets * (1 - smoothing) + 0.5 * smoothing
        return nn.BCEWithLogitsLoss(pos_weight=pos_weight)(inputs, targets)

    # --- Freeze backbone if configured ---
    if config['finetune'].get('freeze_backbone', False):
        logger.info("Freezing backbone for initial epochs.")
        freeze_backbone(model, backbone_attr=config['model'].get('backbone_attr', 'backbone'))

    # --- Set up optimizer with discriminative learning rates if specified ---
    if config['finetune'].get('discriminative_lr', False):
        backbone_lr = config['finetune']['optimizer'].get('backbone_lr', config['finetune']['optimizer']['lr'])
        head_lr = config['finetune']['optimizer'].get('head_lr', config['finetune']['optimizer']['lr'])
        backbone_params = []
        head_params = []
        for name, param in model.named_parameters():
            if 'backbone' in name:
                backbone_params.append(param)
            else:
                head_params.append(param)
        optimizer = optim.AdamW([
            {'params': backbone_params, 'lr': backbone_lr},
            {'params': head_params, 'lr': head_lr},
        ], weight_decay=config['finetune']['optimizer']['weight_decay'])
        logger.info(f"Using discriminative learning rates: backbone_lr={backbone_lr}, head_lr={head_lr}")
    else:
        optimizer = optim.AdamW(model.parameters(), lr=config['finetune']['optimizer']['lr'], weight_decay=config['finetune']['optimizer']['weight_decay'])

    # --- Choose loss function ---
    use_focal = config['finetune']['loss'].get('use_focal', False)
    if use_focal:
        criterion = FocalLoss(pos_weight=pos_weight)
        logger.info("Using Focal Loss")
    else:
        if label_smoothing > 0:
            criterion = smooth_bce_loss
        else:
            criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        logger.info("Using BCEWithLogitsLoss")

    # --- Scheduler setup ---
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

    # --- Load checkpoint if resuming ---
    if resume_from_checkpoint:
        logger.info(f"Loading checkpoint from {resume_from_checkpoint}")
        start_epoch, best_val_metric = load_checkpoint(resume_from_checkpoint, model, optimizer, scheduler, scaler)
        logger.info(f"Resumed from epoch {start_epoch} with best_val_metric {best_val_metric:.4f}")

    # --- Early stopping setup ---
    early_stopping = None
    if config['finetune']['early_stopping']['patience'] > 0:
        early_stopping = EarlyStopping(
            patience=config['finetune']['early_stopping']['patience'],
            verbose=True,
            delta=config['finetune']['early_stopping']['delta'],
            path=os.path.join(checkpoint_dir, f"{config['experiment_name']}_best_earlystop.pth"),
            trace_func=logger.info,
            drive_backup_dir=config['results'].get('drive_backup_checkpoint_dir')
        )
        early_stopping.best_score = best_val_metric

    # --- EMA setup ---
    ema = None
    if config['finetune'].get('use_ema', False):
        ema_decay = config['finetune'].get('ema_decay', 0.9999)
        ema = EMA(model, decay=ema_decay)
        logger.info(f"Using EMA with decay {ema_decay}")

    # --- Multi-GPU ---
    if torch.cuda.device_count() > 1:
        logger.info(f"Using {torch.cuda.device_count()} GPUs")
        model = nn.DataParallel(model)

    # --- Training Loop ---
    epochs = config['finetune']['epochs']
    batch_size = config['finetune']['batch_size']

    for epoch in range(start_epoch, epochs):
        model.train()
        if config['finetune'].get('freeze_backbone', False) and epoch == config['finetune'].get('unfreeze_epoch', 5):
            logger.info(f"Unfreezing backbone at epoch {epoch}")
            unfreeze_backbone(model, backbone_attr=config['model'].get('backbone_attr', 'backbone'))

        running_loss = 0.0
        train_steps = 0

        for inputs, labels in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs} - Training"):
            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            # Apply CutMix or MixUp if enabled
            if config['finetune'].get('use_cutmix', False) and np.random.rand() < config['finetune'].get('cutmix_prob', 0.5):
                inputs, targets_a, targets_b, lam = cutmix_data(inputs, labels, alpha=1.0)
                with autocast(enabled=config['finetune']['use_amp'] and device.type == 'cuda'):
                    outputs = model(inputs)
                    loss = lam * criterion(outputs, targets_a) + (1 - lam) * criterion(outputs, targets_b)
            elif config['finetune'].get('use_mixup', False) and np.random.rand() < config['finetune'].get('mixup_prob', 0.5):
                inputs, targets_a, targets_b, lam = mixup_data(inputs, labels, alpha=1.0)
                with autocast(enabled=config['finetune']['use_amp'] and device.type == 'cuda'):
                    outputs = model(inputs)
                    loss = lam * criterion(outputs, targets_a) + (1 - lam) * criterion(outputs, targets_b)
            else:
                with autocast(enabled=config['finetune']['use_amp'] and device.type == 'cuda'):
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            if ema:
                ema.update()

            running_loss += loss.item()
            train_steps += 1

        avg_train_loss = running_loss / train_steps
        logger.info(f"Epoch {epoch + 1} training loss: {avg_train_loss:.4f}")
        tb_writer.add_scalar('Loss/train', avg_train_loss, epoch + 1)

        # Validation
        model.eval()
        if ema:
            ema.apply_shadow()

        val_loss = 0.0
        val_steps = 0
        all_labels = []
        all_preds = []

        with torch.no_grad():
            for inputs, labels in tqdm(val_loader, desc=f"Epoch {epoch + 1}/{epochs} - Validation"):
                inputs = inputs.to(device)
                labels = labels.to(device)

                outputs = model(inputs)
                loss = criterion(outputs, labels)

                val_loss += loss.item()
                val_steps += 1

                preds = torch.sigmoid(outputs)
                all_preds.append(preds.cpu())
                all_labels.append(labels.cpu())

        avg_val_loss = val_loss / val_steps
        all_preds = torch.cat(all_preds).numpy()
        all_labels = torch.cat(all_labels).numpy()

        metrics = calculate_metrics(all_labels, all_preds, disease_labels, threshold=evaluation_threshold_strategy)
        val_metric = metrics.get(config['finetune']['val_metric'], None)
        if val_metric is None:
            logger.warning(f"Validation metric '{config['finetune']['val_metric']}' not found in metrics. Available keys: {metrics.keys()}")

        logger.info(f"Epoch {epoch + 1} validation loss: {avg_val_loss:.4f}, {config['finetune']['val_metric']}: {val_metric:.4f}")
        tb_writer.add_scalar('Loss/val', avg_val_loss, epoch + 1)
        tb_writer.add_scalar(f"Metric/{config['finetune']['val_metric']}", val_metric, epoch + 1)

        # Save history for CSV
        history.append({
            'epoch': epoch + 1,
            'train_loss': avg_train_loss,
            'val_loss': avg_val_loss,
            config['finetune']['val_metric']: val_metric
        })

        # Scheduler step
        if scheduler_type == 'ReduceLROnPlateau':
            scheduler.step(val_metric)
        else:
            scheduler.step()

        # Save checkpoint if best
        if val_metric and val_metric > best_val_metric:
            best_val_metric = val_metric
            save_path = os.path.join(checkpoint_dir, f"{config['experiment_name']}_best.pth")
            logger.info(f"New best model found at epoch {epoch + 1}, saving to {save_path}")
            save_checkpoint(
                state={
                    'epoch': epoch + 1,
                    'model_state_dict': model.state_dict() if not isinstance(model, nn.DataParallel) else model.module.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'scaler': scaler.state_dict(),
                    'best_val_metric': best_val_metric,
                },
                is_best=True,
                filename=save_path
            )
            # Drive backup after save_checkpoint
            if config['results'].get('drive_backup_checkpoint_dir') and os.path.exists(save_path):
                try:
                    drive_backup_dir = config['results']['drive_backup_checkpoint_dir']
                    os.makedirs(drive_backup_dir, exist_ok=True)
                    backup_filename = os.path.basename(save_path)
                    drive_backup_path_full = os.path.join(drive_backup_dir, backup_filename)
                    shutil.copy(save_path, drive_backup_path_full)
                    logger.info(f"Successfully backed up best checkpoint '{backup_filename}' to Google Drive at: {drive_backup_path_full}")
                except Exception as e:
                    logger.warning(f"Could not back up best checkpoint to Google Drive. Error: {e}")

        # Save periodic checkpoint
        if (epoch + 1) % config['finetune']['save_freq'] == 0:
            save_path = os.path.join(checkpoint_dir, f"{config['experiment_name']}_epoch_{epoch+1}.pth")
            logger.info(f"Saving checkpoint at epoch {epoch + 1} to {save_path}")
            save_checkpoint(
                state={
                    'epoch': epoch + 1,
                    'model_state_dict': model.state_dict() if not isinstance(model, nn.DataParallel) else model.module.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'scaler': scaler.state_dict(),
                    'best_val_metric': best_val_metric,
                },
                is_best=False,
                filename=save_path
            )
            if config['results'].get('drive_backup_checkpoint_dir') and os.path.exists(save_path):
                try:
                    drive_backup_dir = config['results']['drive_backup_checkpoint_dir']
                    os.makedirs(drive_backup_dir, exist_ok=True)
                    backup_filename = os.path.basename(save_path)
                    drive_backup_path_full = os.path.join(drive_backup_dir, backup_filename)
                    shutil.copy(save_path, drive_backup_path_full)
                    logger.info(f"Successfully backed up checkpoint '{backup_filename}' to Google Drive at: {drive_backup_path_full}")
                except Exception as e:
                    logger.warning(f"Could not back up checkpoint to Google Drive. Error: {e}")

        if early_stopping:
            early_stopping(val_metric, model)
            if early_stopping.early_stop:
                logger.info(f"Early stopping at epoch {epoch + 1}")
                break

        if ema:
            ema.restore()

    # Save training history CSV
    df_history = pd.DataFrame(history)
    df_history.to_csv(history_filename, index=False)
    logger.info(f"Training history saved to {history_filename}")

    tb_writer.close()
    logger.info("Training finished")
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
