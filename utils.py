# src/utils.py
import logging
import os
import sys
import torch
import numpy as np
import shutil # NEW: Import shutil for file copying


def setup_logging(log_file=None, level=logging.INFO, name='exp_logger'):
    """Set up logging to console and optionally to a file."""
    logger = logging.getLogger(name)

    if logger.hasHandlers():
        return logger  # Avoid duplicate handlers

    logger.setLevel(level)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(level)
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    # Optional file handler
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        fh = logging.FileHandler(log_file)
        fh.setLevel(level)
        fh.setFormatter(formatter)
        logger.addHandler(fh)

    logger.propagate = False
    return logger


class EarlyStopping:
    """
    Early stops the training if validation metric doesn't improve after a given patience.

    Args:
        patience (int): How long to wait after last time validation metric improved.
        verbose (bool): If True, prints messages for each validation metric improvement.
        delta (float): Minimum change in the monitored metric to qualify as an improvement.
        path (str): Path for saving the best model locally.
        trace_func (function): Logging function (e.g., print or logger.info).
        mode (str): 'min' for loss, 'max' for metrics like accuracy or AUC.
        drive_backup_dir (str, optional): Google Drive directory to back up the best checkpoint to.
    """
    def __init__(self, patience=7, verbose=False, delta=0.0, path='checkpoint.pth', trace_func=print, mode='max', drive_backup_dir=None):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.early_stop = False
        self.delta = delta
        self.path = path # Local path for the best model
        self.trace_func = trace_func
        self.mode = mode

        # --- FIX STARTS HERE ---
        # Initialize best_score to a value that ensures the first score is always an improvement
        if self.mode == 'min':
            self.best_score = np.inf # For metrics where lower is better (e.g., loss)
        else: # mode == 'max'
            self.best_score = -np.inf # For metrics where higher is better (e.g., AUC, accuracy)
        # --- FIX ENDS HERE ---

        # NEW: Google Drive backup path
        self.drive_backup_dir = drive_backup_dir
        if self.drive_backup_dir:
            # Ensure the drive backup directory exists
            os.makedirs(self.drive_backup_dir, exist_ok=True)
            self.trace_func(f"EarlyStopping will attempt to backup best models to Google Drive: {self.drive_backup_dir}")


    def __call__(self, val_metric, model, epoch=None):
        score = val_metric

        # Determine if the current score is an improvement based on the mode and delta
        if self.mode == 'max':
            improved = (score > self.best_score + self.delta)
        else: # mode == 'min'
            improved = (score < self.best_score - self.delta)

        if improved:
            # Only update best_score and save checkpoint if there's an actual improvement
            self.best_score = score
            self.save_checkpoint(val_metric, model, epoch)
            self.counter = 0 # Reset counter on improvement
        else:
            self.counter += 1
            # Use self.best_score for logging, not self.val_metric_best which was removed
            self.trace_func(f'EarlyStopping counter: {self.counter} of {self.patience} (Best: {self.best_score:.6f} | Current: {score:.6f})')
            if self.counter >= self.patience:
                self.early_stop = True

    def save_checkpoint(self, val_metric, model, epoch=None):
        """Saves model to local path and attempts to backup to Google Drive."""
        if self.verbose:
            epoch_msg = f" (Epoch {epoch})" if epoch is not None else ""
            # Use self.best_score for logging, which now holds the current best metric
            self.trace_func(f'Validation metric improved ({self.best_score:.6f} --> {val_metric:.6f}){epoch_msg}. Saving model to {self.path}...')


        # Get the actual model state_dict
        current_model_module = model.module if isinstance(model, torch.nn.DataParallel) else model
        torch.save(current_model_module.state_dict(), self.path)
        # self.val_metric_best = val_metric # This line is no longer needed as best_score is updated in __call__

        # --- NEW: AUTOMATIC BACKUP LOGIC for EarlyStopping ---
        if self.drive_backup_dir and os.path.exists(self.path):
            try:
                # Ensure the target directory on Drive exists (redundant, but good practice)
                os.makedirs(self.drive_backup_dir, exist_ok=True)

                # Construct the full path for the backup file on Drive
                backup_filename = os.path.basename(self.path)
                drive_backup_path_full = os.path.join(self.drive_backup_dir, backup_filename)

                shutil.copy(self.path, drive_backup_path_full)
                self.trace_func(f"Successfully backed up '{backup_filename}' to Google Drive.")
            except Exception as e:
                self.trace_func(f"WARNING: Could not back up best model to Drive. Error: {e}")
        # --- END OF NEW AUTOMATIC BACKUP LOGIC ---


# This save_checkpoint function is a general utility, not specific to EarlyStopping's best model.
# Its purpose is just to save, not to handle automatic Drive backups.
# Backup logic for other checkpoints (like last.pth) is handled directly in main training scripts.
def save_checkpoint(state: dict, filename: str):
    """
    Save the training checkpoint to the given filename.

    Args:
        state (dict): State dictionary containing model, optimizer, scheduler, etc.
        filename (str): File path to save the checkpoint.
    """
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    torch.save(state, filename)
    print(f"Checkpoint saved to {filename}")