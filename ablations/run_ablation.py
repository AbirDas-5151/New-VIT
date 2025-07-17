#Run Ablation Studies Script

import torch
import torch.nn as nn
import os
import yaml
import pandas as pd
import numpy as np
import shutil # NEW: Import shutil for file copying
from omegaconf import OmegaConf # For robust config merging

from src.training.cdsp_pretrain import cdsp_pretrain_main
from src.training.train_finetune import finetune_main
from src.utils import setup_logging
from src.evaluation.evaluate_model import evaluate_model_on_test_set

import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)

def run_ablation_study(ablation_config_path, main_config_path):
    # Use OmegaConf for loading configs
    ablation_cfg = OmegaConf.load(ablation_config_path)
    main_cfg = OmegaConf.load(main_config_path)

    logger = setup_logging(os.path.join(main_cfg.logging.log_dir, 'run_ablation.log'))
    #logger.info(f"Starting Ablation Studies with config: {OmegaConf.to_yaml(ablation_cfg)}")

    ablation_results = []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Common settings from main_cfg that might be needed
    dataset_name = main_cfg.data.dataset_name
    data_paths = main_cfg.data.paths
    num_workers = main_cfg.data.num_workers
    chexpert_uncertainty_mode = main_cfg.data.get('chexpert_uncertainty_mode', 'ignore')

    # Base test_loader_config, image_size and test_list_csv will be updated per study
    test_loader_config = {
        'dataset_name': dataset_name,
        'data_config': data_paths.copy(),
        'batch_size': ablation_cfg.get('evaluation_batch_size', 32),
        'image_size': None,
        'num_workers': num_workers,
        'for_self_supervision': False,
        'label_smoothing_epsilon': 0.0,
        'chexpert_uncertainty_mode': chexpert_uncertainty_mode
    }

    for study_name, study_params in ablation_cfg['studies'].items():
        logger.info(f"\n--- Running Ablation Study: {study_name} ---")

        experiment_name_prefix = f"Ablation_{study_name}_{dataset_name}"

        # --- Construct Pretrain Config ---
        # Initialize pretrain_config with a deep copy of main_cfg structure,
        # then overlay with pretrain_config_base and study-specific overrides.
        # This ensures all top-level sections exist.
        pretrain_config = OmegaConf.create(main_cfg.copy()) # Start with entire main_cfg

        # Now, explicitly apply the 'pretrain_config_base' and 'model' defaults from main_cfg,
        # then the study-specific overrides. This order is crucial.
        pretrain_config.pretrain = OmegaConf.create(main_cfg.get('pretrain_config_base', {}).copy()).pretrain # Ensure 'pretrain' section is properly initialized
        # We need to explicitly merge the 'pretrain' sub-section, as main_cfg.copy() will bring top-level only.
        # If pretrain_config_base doesn't have a 'pretrain' key at its top level, this will still work.

        # Apply study-specific overrides
        pretrain_config.merge_with(study_params.get('pretrain_overrides', {}))
        pretrain_config.model.merge_with(study_params.get('model_params', {})) # Model_params should override current model config

        # Set study-specific paths *after* merging base results config
        pretrain_config.results.checkpoint_dir = os.path.join(main_cfg.results.checkpoint_dir, f"{experiment_name_prefix}_ssl_checkpoints")
        # Ensure pretrain_config also gets the drive backup dir, this is crucial
        if 'drive_backup_checkpoint_dir' in main_cfg.results:
            pretrain_config.results.drive_backup_checkpoint_dir = os.path.join(main_cfg.results.drive_backup_checkpoint_dir, f"{experiment_name_prefix}_ssl_checkpoints")
            os.makedirs(pretrain_config.results.drive_backup_checkpoint_dir, exist_ok=True) # Ensure Drive path exists
        else:
            pretrain_config.results.drive_backup_checkpoint_dir = None # Explicitly set to None if not in main_cfg

        pretrain_config.experiment_name = experiment_name_prefix # Add experiment name for pretrain if needed

        # --- Construct Finetune Config ---
        finetune_config = OmegaConf.create(main_cfg.copy()) # Start with entire main_cfg

        finetune_config.finetune = OmegaConf.create(main_cfg.get('finetune_config_base', {}).copy()).finetune # Ensure 'finetune' section is properly initialized

        # Apply study-specific overrides
        finetune_config.merge_with(study_params.get('finetune_overrides', {}))
        finetune_config.model.merge_with(study_params.get('model_params', {})) # Model_params should override current model config

        # Set study-specific paths and name
        finetune_config.experiment_name = experiment_name_prefix
        finetune_config.results.checkpoint_dir = os.path.join(main_cfg.results.checkpoint_dir, f"{experiment_name_prefix}_finetune_checkpoints")
        # Ensure finetune_config also gets the drive backup dir, this is crucial
        if 'drive_backup_checkpoint_dir' in main_cfg.results:
            finetune_config.results.drive_backup_checkpoint_dir = os.path.join(main_cfg.results.drive_backup_checkpoint_dir, f"{experiment_name_prefix}_finetune_checkpoints")
            os.makedirs(finetune_config.results.drive_backup_checkpoint_dir, exist_ok=True) # Ensure Drive path exists
        else:
            finetune_config.results.drive_backup_checkpoint_dir = None # Explicitly set to None if not in main_cfg


        # Ensure image_size is correctly propagated for the test loader
        test_loader_config['image_size'] = finetune_config.model.image_size # Access directly from OmegaConf

        # --- Run Pretraining (if applicable for the ablation) ---
        pretrained_checkpoint_path = None
        if study_params.get('do_pretrain', False):
            logger.info(f"[{study_name}] Starting SSL pretraining...")

            # Convert pretrain_config (OmegaConf object) to dict for yaml dump
            temp_pretrain_config_path = f"./temp_pretrain_config_{study_name}.yaml"
            with open(temp_pretrain_config_path, 'w') as f_temp:
                yaml.dump(OmegaConf.to_container(pretrain_config, resolve=True), f_temp)

            cdsp_pretrain_main(temp_pretrain_config_path)

            _ssl_chkpt_dir = pretrain_config.results.checkpoint_dir # Access directly from OmegaConf
            num_pretrain_epochs = pretrain_config.pretrain.epochs # Get epochs from the pretrain section
            expected_ssl_checkpoint = os.path.join(_ssl_chkpt_dir, f"cdsp_pretrained_epoch_{num_pretrain_epochs}.pth")
            best_earlystop_checkpoint = os.path.join(_ssl_chkpt_dir, f"{pretrain_config.experiment_name}_best_earlystop.pth")

            if os.path.exists(best_earlystop_checkpoint):
                pretrained_checkpoint_path = best_earlystop_checkpoint
                logger.info(f"[{study_name}] SSL Pretraining finished. Using best early-stop checkpoint: {pretrained_checkpoint_path}")
            elif os.path.exists(expected_ssl_checkpoint):
                pretrained_checkpoint_path = expected_ssl_checkpoint
                logger.info(f"[{study_name}] SSL Pretraining finished. Using final epoch checkpoint: {pretrained_checkpoint_path}")
            else:
                logger.warning(f"[{study_name}] SSL Pretrained checkpoint not found at expected paths. Finetuning will be from scratch or Timm.")

            os.remove(temp_pretrain_config_path)

        # Pass the obtained pretrained checkpoint path to the finetuning config
        finetune_config.finetune.pretrained_cdsp_path = pretrained_checkpoint_path # Access directly from OmegaConf

        # --- Run Fine-tuning ---
        logger.info(f"[{study_name}] Starting supervised fine-tuning...")
        temp_finetune_config_path = f"./temp_finetune_config_{study_name}.yaml"
        with open(temp_finetune_config_path, 'w') as f_temp:
            yaml.dump(OmegaConf.to_container(finetune_config, resolve=True), f_temp)

        best_finetuned_model_path = finetune_main(temp_finetune_config_path)
        os.remove(temp_finetune_config_path)

        # --- Evaluate on Test Set ---
        if best_finetuned_model_path and os.path.exists(best_finetuned_model_path):
            logger.info(f"[{study_name}] Evaluating best model on test set: {best_finetuned_model_path}")

            model_class_str = finetune_config.model.get('architecture_class', 'SelfSupervisedViTWithATS')
            model_to_eval_params = OmegaConf.to_container(finetune_config.model, resolve=True) # Pass as dict

            # Ensure the test_loader_config points to the correct test data
            if 'official_test_list_csv' in main_cfg.data.paths and main_cfg.data.paths.official_test_list_csv:
                 test_loader_config['data_config']['test_list_csv'] = main_cfg.data.paths.official_test_list_csv
                 test_loader_config['data_config']['test_image_dir'] = main_cfg.data.paths.get('official_test_image_dir', main_cfg.data.paths.train_image_dir)
            elif 'test_list_csv' in main_cfg.data.paths and main_cfg.data.paths.test_list_csv:
                 test_loader_config['data_config']['test_list_csv'] = main_cfg.data.paths.test_list_csv
                 test_loader_config['data_config']['test_image_dir'] = main_cfg.data.paths.get('test_image_dir', main_cfg.data.paths.train_image_dir)
            else:
                 test_loader_config['data_config']['test_list_csv'] = main_cfg.data.paths.val_list_csv
                 test_loader_config['data_config']['test_image_dir'] = main_cfg.data.paths.val_image_dir

            study_finetune_checkpoint_dir = finetune_config.results.checkpoint_dir # Access directly from OmegaConf
            test_results_output_dir = os.path.join(study_finetune_checkpoint_dir, "test_evaluation_results")
            os.makedirs(test_results_output_dir, exist_ok=True)

            test_results = evaluate_model_on_test_set(
                model_config=model_to_eval_params,
                model_class_identifier=model_class_str,
                checkpoint_path=best_finetuned_model_path,
                test_loader_config=test_loader_config,
                device=device,
                output_dir=test_results_output_dir
            )

            if test_results:
                logger.info(f"[{study_name}] Test Results: AUC Macro = {test_results.get('auc_macro', 'N/A'):.4f}")
                result_entry = {'study_name': study_name}
                result_entry.update({k: v for k,v in test_results.items() if isinstance(v, (float, np.floating))})

                if 'auc_per_class' in test_results and test_results.get('disease_labels'):
                    for i, label in enumerate(test_results['disease_labels']):
                        if isinstance(test_results['auc_per_class'][i], (float, np.floating)):
                            result_entry[f'auc_{label}'] = test_results['auc_per_class'][i]
                        else:
                            try:
                                result_entry[f'auc_{label}'] = float(test_results['auc_per_class'][i])
                            except (ValueError, TypeError):
                                logger.warning(f"Could not convert auc_per_class[{i}] ({test_results['auc_per_class'][i]}) for label {label} to float.")
                                result_entry[f'auc_{label}'] = np.nan

                ablation_results.append(result_entry)
            else:
                logger.error(f"[{study_name}] Evaluation failed or returned no results.")
        else:
            logger.error(f"[{study_name}] No best finetuned model checkpoint found at {best_finetuned_model_path}. Skipping evaluation.")

    # Save ablation results to CSV
    if ablation_results:
        results_df = pd.DataFrame(ablation_results)

        ablation_tables_dir = main_cfg.results.get('ablation_tables_dir', os.path.join(main_cfg.results.checkpoint_dir, "ablation_tables"))
        os.makedirs(ablation_tables_dir, exist_ok=True)

        csv_path = os.path.join(ablation_tables_dir, f"{dataset_name}_ablation_summary.csv")
        results_df.to_csv(csv_path, index=False)
        logger.info(f"Ablation study results saved locally to {csv_path}")

        # --- START OF NEW AUTOMATIC BACKUP CODE for final ablation CSV results ---
        drive_backup_ablation_dir = main_cfg.results.get('drive_backup_ablation_tables_dir', None) # Look for a dedicated ablation backup dir
        if not drive_backup_ablation_dir: # If not specified, use a subfolder in the main checkpoint backup dir
            if 'drive_backup_checkpoint_dir' in main_cfg.results:
                drive_backup_ablation_dir = os.path.join(main_cfg.results.drive_backup_checkpoint_dir, "ablation_tables")
            else:
                drive_backup_ablation_dir = None # No drive backup possible

        if drive_backup_ablation_dir and os.path.exists(csv_path):
            try:
                os.makedirs(drive_backup_ablation_dir, exist_ok=True)
                backup_filename = os.path.basename(csv_path)
                drive_backup_path_full = os.path.join(drive_backup_ablation_dir, backup_filename)
                shutil.copy(csv_path, drive_backup_path_full)
                logger.info(f"Successfully backed up ablation summary '{backup_filename}' to Google Drive: {drive_backup_path_full}")
            except Exception as e:
                logger.warning(f"Could not back up final ablation results CSV to Google Drive. Error: {e}")
        # --- END OF NEW AUTOMATIC BACKUP CODE ---
    else:
        logger.info("No ablation results were generated.")

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description="Run Ablation Studies")
    parser.add_argument('--main_config', type=str, required=True, help="Path to the main project config YAML file (for paths, data).")
    parser.add_argument('--ablation_config', type=str, required=True, help="Path to the ablation studies definition YAML file.")
    args = parser.parse_args()
    run_ablation_study(args.ablation_config, args.main_config)