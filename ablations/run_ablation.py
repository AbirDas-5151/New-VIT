#Run Ablation Studies Script

import torch
import torch.nn as nn
import os
import yaml
import pandas as pd
import numpy as np
import shutil
from omegaconf import OmegaConf

from src.training.cdsp_pretrain import cdsp_pretrain_main
from src.training.train_finetune import finetune_main
from src.utils import setup_logging
from src.evaluation.evaluate_model import evaluate_model_on_test_set

import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)

def run_ablation_study(ablation_config_path, main_config_path):
    ablation_cfg = OmegaConf.load(ablation_config_path)
    main_cfg = OmegaConf.load(main_config_path)

    logger = setup_logging(os.path.join(main_cfg.logging.log_dir, 'run_ablation.log'))
    ablation_results = []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset_name = main_cfg.data.dataset_name
    data_paths = main_cfg.data.paths
    num_workers = main_cfg.data.num_workers
    chexpert_uncertainty_mode = main_cfg.data.get('chexpert_uncertainty_mode', 'ignore')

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
    
    # FINAL FIX: Dynamically create corrected paths based on the CSV's purpose
    def create_corrected_csv(original_csv_path, temp_csv_name):
        try:
            df = pd.read_csv(original_csv_path)
            
            # Get the path prefix based on the CSV name
            if 'combined_pretrain' in os.path.basename(original_csv_path):
                # The combined pretrain CSV contains 'train/' paths, so we only need to add 'images/'
                df['Image Index'] = df['Image Index'].apply(lambda x: os.path.join('images', x))
            elif 'valid' in os.path.basename(original_csv_path):
                # The valid CSV has raw filenames, so we need to add 'images/val/'
                df['Image Index'] = df['Image Index'].apply(lambda x: os.path.join('images', 'val', x))
            elif 'test' in os.path.basename(original_csv_path):
                # The test CSV has raw filenames, so we need to add 'images/test/'
                df['Image Index'] = df['Image Index'].apply(lambda x: os.path.join('images', 'test', x))
            else:
                # Fallback behavior
                df['Image Index'] = df['Image Index'].apply(lambda x: os.path.join('images', x))
            
            temp_csv = f"./{temp_csv_name}"
            df.to_csv(temp_csv, index=False)
            logger.info(f"Created temporary corrected CSV at {temp_csv} from {original_csv_path}")
            return temp_csv
        except Exception as e:
            logger.error(f"Failed to create corrected CSV for {original_csv_path}. Error: {e}")
            return None

    temp_pretrain_csv = create_corrected_csv(data_paths.train_val_list_csv, "temp_combined_pretrain.csv")
    temp_val_csv = create_corrected_csv(data_paths.val_list_csv, "temp_valid.csv")
    temp_test_csv = create_corrected_csv(data_paths.official_test_list_csv, "temp_test.csv")

    if not all([temp_pretrain_csv, temp_val_csv, temp_test_csv]):
        logger.error("Failed to create all necessary temporary CSVs. Exiting ablation study.")
        return

    try:
        for study_name, study_params in ablation_cfg['studies'].items():
            logger.info(f"\n--- Running Ablation Study: {study_name} ---")

            experiment_name_prefix = f"Ablation_{study_name}_{dataset_name}"

            # --- Construct Pretrain Config ---
            pretrain_config = OmegaConf.create(main_cfg.copy())
            pretrain_config.pretrain = OmegaConf.create(main_cfg.get('pretrain_config_base', {}).copy()).pretrain
            pretrain_config.merge_with(study_params.get('pretrain_overrides', {}))
            pretrain_config.model.merge_with(study_params.get('model_params', {}))
            
            pretrain_config.data.paths.train_list_csv = temp_pretrain_csv
            pretrain_config.data.paths.train_val_list_csv = temp_pretrain_csv
            pretrain_config.data.paths.train_image_dir = "/content/dataset/data/NIH/"
            pretrain_config.data.paths.val_list_csv = temp_val_csv
            pretrain_config.data.paths.val_image_dir = "/content/dataset/data/NIH/"

            pretrain_config.results.checkpoint_dir = os.path.join(main_cfg.results.checkpoint_dir, f"{experiment_name_prefix}_ssl_checkpoints")
            if 'drive_backup_checkpoint_dir' in main_cfg.results:
                pretrain_config.results.drive_backup_checkpoint_dir = os.path.join(main_cfg.results.drive_backup_checkpoint_dir, f"{experiment_name_prefix}_ssl_checkpoints")
                os.makedirs(pretrain_config.results.drive_backup_checkpoint_dir, exist_ok=True)
            else:
                pretrain_config.results.drive_backup_checkpoint_dir = None
            pretrain_config.experiment_name = experiment_name_prefix

            # --- Construct Finetune Config ---
            finetune_config = OmegaConf.create(main_cfg.copy())
            finetune_config.finetune = OmegaConf.create(main_cfg.get('finetune_config_base', {}).copy()).finetune
            finetune_config.merge_with(study_params.get('finetune_overrides', {}))
            finetune_config.model.merge_with(study_params.get('model_params', {}))
            
            finetune_config.data.paths.train_list_csv = temp_pretrain_csv
            finetune_config.data.paths.val_list_csv = temp_val_csv
            finetune_config.data.paths.train_image_dir = "/content/dataset/data/NIH/"
            finetune_config.data.paths.val_image_dir = "/content/dataset/data/NIH/"

            finetune_config.experiment_name = experiment_name_prefix
            finetune_config.results.checkpoint_dir = os.path.join(main_cfg.results.checkpoint_dir, f"{experiment_name_prefix}_finetune_checkpoints")
            if 'drive_backup_checkpoint_dir' in main_cfg.results:
                finetune_config.results.drive_backup_checkpoint_dir = os.path.join(main_cfg.results.drive_backup_checkpoint_dir, f"{experiment_name_prefix}_finetune_checkpoints")
                os.makedirs(finetune_config.results.drive_backup_checkpoint_dir, exist_ok=True)
            else:
                finetune_config.results.drive_backup_checkpoint_dir = None

            test_loader_config['image_size'] = finetune_config.model.image_size

            # --- Run Pretraining (if applicable for the ablation) ---
            pretrained_checkpoint_path = None
            if study_params.get('do_pretrain', False):
                logger.info(f"[{study_name}] Starting SSL pretraining...")
                
                temp_pretrain_config_path = f"./temp_pretrain_config_{study_name}.yaml"
                with open(temp_pretrain_config_path, 'w') as f_temp:
                    yaml.dump(OmegaConf.to_container(pretrain_config, resolve=True), f_temp)

                cdsp_pretrain_main(temp_pretrain_config_path)

                _ssl_chkpt_dir = pretrain_config.results.checkpoint_dir
                num_pretrain_epochs = pretrain_config.pretrain.epochs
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

            finetune_config.finetune.pretrained_cdsp_path = pretrained_checkpoint_path

            # --- Run Fine-tuning ---
            logger.info(f"[{study_name}] Starting supervised fine-tuning...")

            finetune_val_df_check = pd.read_csv(finetune_config.data.paths.val_list_csv)
            if not finetune_val_df_check.empty:
                first_val_filename_check = finetune_val_df_check.iloc[0]['Image Index']
                test_val_path_check = os.path.join(finetune_config.data.paths.val_image_dir, first_val_filename_check)
                logger.info(f"[{study_name}] FINAL DEBUG CHECK (Val): Constructed path: '{test_val_path_check}'")
                if os.path.exists(test_val_path_check):
                    logger.info(f"[{study_name}] FINAL DEBUG CHECK (Val): Path EXISTS. Finetuning should proceed correctly.")
                else:
                    logger.error(f"[{study_name}] FINAL DEBUG CHECK (Val): Path DOES NOT EXIST. This suggests an issue with 'valid.csv' or the validation images.")
            
            temp_finetune_config_path = f"./temp_finetune_config_{study_name}.yaml"
            with open(temp_finetune_config_path, 'w') as f_temp:
                yaml.dump(OmegaConf.to_container(finetune_config, resolve=True), f_temp)

            best_finetuned_model_path = finetune_main(temp_finetune_config_path)
            os.remove(temp_finetune_config_path)

            # --- Evaluate on Test Set ---
            if best_finetuned_model_path and os.path.exists(best_finetuned_model_path):
                logger.info(f"[{study_name}] Evaluating best model on test set: {best_finetuned_model_path}")

                model_class_str = finetune_config.model.get('architecture_class', 'SelfSupervisedViTWithATS')
                model_to_eval_params = OmegaConf.to_container(finetune_config.model, resolve=True)

                test_loader_config['data_config']['test_image_dir'] = "/content/dataset/data/NIH/"
                test_loader_config['data_config']['test_list_csv'] = temp_test_csv
                
                study_finetune_checkpoint_dir = finetune_config.results.checkpoint_dir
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

    finally:
        # --- FINAL CLEANUP: Remove all temporary CSVs ---
        os.remove(temp_pretrain_csv)
        os.remove(temp_val_csv)
        os.remove(temp_test_csv)
        logger.info("Removed all temporary corrected CSV files.")

    if ablation_results:
        results_df = pd.DataFrame(ablation_results)

        ablation_tables_dir = main_cfg.results.get('ablation_tables_dir', os.path.join(main_cfg.results.checkpoint_dir, "ablation_tables"))
        os.makedirs(ablation_tables_dir, exist_ok=True)

        csv_path = os.path.join(ablation_tables_dir, f"{dataset_name}_ablation_summary.csv")
        results_df.to_csv(csv_path, index=False)
        logger.info(f"Ablation study results saved locally to {csv_path}")

        drive_backup_ablation_dir = main_cfg.results.get('drive_backup_ablation_tables_dir', None)
        if not drive_backup_ablation_dir:
            if 'drive_backup_checkpoint_dir' in main_cfg.results:
                drive_backup_ablation_dir = os.path.join(main_cfg.results.drive_backup_checkpoint_dir, "ablation_tables")
            else:
                drive_backup_ablation_dir = None

        if drive_backup_ablation_dir and os.path.exists(csv_path):
            try:
                os.makedirs(drive_backup_ablation_dir, exist_ok=True)
                backup_filename = os.path.basename(csv_path)
                drive_backup_path_full = os.path.join(drive_backup_ablation_dir, backup_filename)
                shutil.copy(csv_path, drive_backup_path_full)
                logger.info(f"Successfully backed up ablation summary '{backup_filename}' to Google Drive: {drive_backup_path_full}")
            except Exception as e:
                logger.warning(f"Could not back up final ablation results CSV to Google Drive. Error: {e}")
    else:
        logger.info("No ablation results were generated.")

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description="Run Ablation Studies")
    parser.add_argument('--main_config', type=str, required=True, help="Path to the main project config YAML file (for paths, data).")
    parser.add_argument('--ablation_config', type=str, required=True, help="Path to the ablation studies definition YAML file.")
    args = parser.parse_args()
    run_ablation_study(args.ablation_config, args.main_config)