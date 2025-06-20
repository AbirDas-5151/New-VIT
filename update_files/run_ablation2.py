import torch
import torch.nn as nn
import os
import yaml
import pandas as pd
import numpy as np # Add numpy import for np.float_

from src.models.custom_vit_ats import SelfSupervisedViTWithATS
from src.models.ats_module import AdaptiveTokenSuppression # For ATS on ResNet (conceptual)
from src.baselines.baseline_models import BaselineResNet # For ATS on ResNet
from src.self_supervision.cdsp_module import CDSPModule # For reference
# from src.self_supervision.simclr_module import SimCLRModule # Assuming you create this
from src.training.cdsp_pretrain import cdsp_pretrain_main # Re-use for pretraining variants
from src.training.train_finetune import finetune_main # Re-use for fine-tuning variants
from src.utils import setup_logging
from src.evaluation.evaluate_model import evaluate_model_on_test_set # For final eval

import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)
import timm # Added for ResNetWithATS placeholder


# Placeholder for SimCLR Module
class SimCLRModule(nn.Module):
    def __init__(self, backbone_model, feature_dim, projection_hidden_dim=2048, projection_out_dim=128, temperature=0.5):
        super().__init__()
        self.backbone = backbone_model
        self.projection_head = nn.Sequential(
            nn.Linear(feature_dim, projection_hidden_dim),
            nn.ReLU(), # SimCLR often has no BN in projector
            nn.Linear(projection_hidden_dim, projection_out_dim)
        )
        self.temperature = temperature
        # Uses nt_xent_loss, can be imported from src.self_supervision.losses

    def forward(self, x1, x2):
        from src.self_supervision.losses import nt_xent_loss # Local import
        f1 = self.backbone(x1, return_features=True, return_projection=False)
        f2 = self.backbone(x2, return_features=True, return_projection=False)
        z1 = self.projection_head(f1)
        z2 = self.projection_head(f2)
        loss = nt_xent_loss(z1, z2, temperature=self.temperature)
        return loss, z1, z2


class ResNetWithATS(BaselineResNet): # Example conceptual integration
    def __init__(self, model_name='resnet50', num_classes=14, pretrained=True,
                 ats_suppression_ratio=0.5, ats_target_layer_name='layer4'):
        super().__init__(model_name=model_name, num_classes=num_classes, pretrained=pretrained)
        
        # Determine feature dimension before global pooling from the target layer
        # This is highly dependent on ResNet structure and where ATS is applied.
        # For simplicity, let's assume ATS is applied to the output of a specific layer's blocks
        # before it's pooled. This is non-trivial.
        # A simpler ATS for CNN might operate on channels or spatial locations after a block.
        
        # Let's find the output dim of the target layer.
        # This needs to be determined for other models/layers
        if model_name == 'resnet50' and ats_target_layer_name == 'layer4':
            ats_input_dim = 2048 
        else:
            ats_input_dim = 512 # Placeholder, MUST BE SET CORRECTLY
            logger = setup_logging() # Get a logger instance
            logger.warning(f"ATS input dim for ResNetWithATS is a placeholder: {ats_input_dim}. Set it correctly.")

        self.ats_module = AdaptiveTokenSuppression(dim=ats_input_dim, suppression_ratio=ats_suppression_ratio)
        self.ats_target_layer_name = ats_target_layer_name # e.g., 'layer4'
        
        # We'll keep the original head, but the input to global_pool will change.
        # Remove original FC and global_pool if they exist in the timm backbone
        if hasattr(self.backbone, 'fc'):
            del self.backbone.fc
        if hasattr(self.backbone, 'global_pool'):
            del self.backbone.global_pool
        
        # Reconstruct how features are processed AFTER ATS
        self.global_pool = nn.AdaptiveAvgPool2d((1,1)) # Standard global pooling


    def forward(self, x):
        logger = setup_logging() # Get a logger instance
        logger.warning("ATS on ResNet is conceptually shown but not functionally implemented in this placeholder forward pass.")
        
        # Pass through backbone feature extractor
        temp_features = self.backbone.forward_features(x) # (B, C, H, W) from ResNet feature extractor part
        
        # Conceptual: Apply ATS here. This would involve tokenization and re-aggregation.
        # For a truly functional implementation, you'd integrate ATS by modifying the
        # ResNet architecture (e.g., in a sequential way after a block or using hooks).
        # This placeholder passes through the original features.

        pooled_features = self.global_pool(temp_features).flatten(1) # (B,C)
        
        logits = self.head(pooled_features)
        return logits


def run_ablation_study(ablation_config_path, main_config_path):
    with open(ablation_config_path, 'r') as f:
        ablation_cfg = yaml.safe_load(f)
    with open(main_config_path, 'r') as f: # Main config for dataset paths, logging etc.
        main_cfg = yaml.safe_load(f)

    logger = setup_logging(os.path.join(main_cfg['logging']['log_dir'], 'run_ablation.log'))
    logger.info(f"Starting Ablation Studies with config: {ablation_cfg}")
    
    ablation_results = []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Common settings from main_cfg that might be needed
    dataset_name = main_cfg['data']['dataset_name']
    data_paths = main_cfg['data']['paths']
    num_workers = main_cfg['data']['num_workers']
    chexpert_uncertainty_mode = main_cfg['data'].get('chexpert_uncertainty_mode', 'ignore')
    
    # Base test_loader_config, image_size and test_list_csv will be updated per study
    test_loader_config = { 
        'dataset_name': dataset_name,
        'data_config': data_paths.copy(), # Use a copy to avoid modifying original main_cfg data_paths
        'batch_size': ablation_cfg.get('evaluation_batch_size', 32),
        'image_size': None, 
        'num_workers': num_workers,
        'for_self_supervision': False,
        'label_smoothing_epsilon': 0.0,
        'chexpert_uncertainty_mode': chexpert_uncertainty_mode
    }

    for study_name, study_params in ablation_cfg['studies'].items():
        logger.info(f"\n--- Running Ablation Study: {study_name} ---")
        
        # Create a unique experiment name for this ablation study for checkpoints
        experiment_name_prefix = f"Ablation_{study_name}_{dataset_name}"
        
        # --- Construct Configs for this Ablation ---
        # Pretrain config (if SSL is involved)
        pretrain_config_dict = main_cfg.get('pretrain_config_base', {}).copy() # Load a base pretrain config
        pretrain_config_dict.update(study_params.get('pretrain_overrides', {}))
        pretrain_config_dict.setdefault('results', {})['checkpoint_dir'] = os.path.join(main_cfg['results']['checkpoint_dir'], f"{experiment_name_prefix}_ssl_checkpoints")
        pretrain_config_dict.setdefault('logging', {})['log_dir'] = main_cfg['logging']['log_dir']
        pretrain_config_dict.setdefault('data', {}).update(main_cfg['data']) # Ensure data paths are there
        pretrain_config_dict.setdefault('model', {}).update(main_cfg.get('model', {})) # Base model params
        pretrain_config_dict['model'].update(study_params.get('model_params', {})) # Ablation model params


        # Finetune config
        finetune_config_dict = main_cfg.get('finetune_config_base', {}).copy() # Load a base finetune config
        finetune_config_dict.update(study_params.get('finetune_overrides', {}))
        finetune_config_dict['experiment_name'] = experiment_name_prefix
        finetune_config_dict.setdefault('results', {})['checkpoint_dir'] = os.path.join(main_cfg['results']['checkpoint_dir'], f"{experiment_name_prefix}_finetune_checkpoints")
        finetune_config_dict.setdefault('logging', {})['log_dir'] = main_cfg['logging']['log_dir']
        finetune_config_dict.setdefault('data', {}).update(main_cfg['data'])
        finetune_config_dict.setdefault('model', {}).update(main_cfg.get('model', {}))
        finetune_config_dict['model'].update(study_params.get('model_params', {}))
        
        test_loader_config['image_size'] = finetune_config_dict['model']['image_size']

        # --- Run Pretraining (if applicable for the ablation) ---
        pretrained_checkpoint_path = None
        if study_params.get('do_pretrain', False):
            logger.info(f"[{study_name}] Starting SSL pretraining...")

            # Save temporary config file for cdsp_pretrain_main
            temp_pretrain_config_path = f"./temp_pretrain_config_{study_name}.yaml"
            with open(temp_pretrain_config_path, 'w') as f_temp:
                yaml.dump(pretrain_config_dict, f_temp)
            
            if pretrain_config_dict.get('pretrain',{}).get('cdsp',{}).get('module_type','cdsp') == 'cdsp':
                 cdsp_pretrain_main(temp_pretrain_config_path) 
            else:
                logger.warning(f"SSL Pretraining for {study_name} with module type "
                               f"{pretrain_config_dict.get('pretrain',{}).get('cdsp',{}).get('module_type','cdsp')} not fully implemented here. "
                               "Modify pretrain script.")

            num_pretrain_epochs = pretrain_config_dict.get('pretrain', {}).get('epochs', 100)
            _ssl_chkpt_dir = pretrain_config_dict['results']['checkpoint_dir']
            expected_ssl_checkpoint = os.path.join(_ssl_chkpt_dir, f"cdsp_pretrained_epoch_{num_pretrain_epochs}.pth") 
            if os.path.exists(expected_ssl_checkpoint):
                pretrained_checkpoint_path = expected_ssl_checkpoint
                logger.info(f"[{study_name}] SSL Pretraining finished. Using checkpoint: {pretrained_checkpoint_path}")
            else:
                logger.warning(f"[{study_name}] SSL Pretrained checkpoint not found at {expected_ssl_checkpoint}. Finetuning will be from scratch or Timm.")
            os.remove(temp_pretrain_config_path) 
        
        finetune_config_dict['finetune']['pretrained_cdsp_path'] = pretrained_checkpoint_path

        # --- Run Fine-tuning ---
        logger.info(f"[{study_name}] Starting supervised fine-tuning...")
        temp_finetune_config_path = f"./temp_finetune_config_{study_name}.yaml"
        with open(temp_finetune_config_path, 'w') as f_temp:
            yaml.dump(finetune_config_dict, f_temp)
        
        if study_name == "ATS_on_ResNet":
            logger.warning("ATS_on_ResNet training requires a specialized training script or a highly generic one. "
                           "The current finetune_main might not work directly without adaptation for ResNetWithATS.")

        best_finetuned_model_path = finetune_main(temp_finetune_config_path) 
        os.remove(temp_finetune_config_path)

        # --- Evaluate on Test Set ---
        if best_finetuned_model_path and os.path.exists(best_finetuned_model_path):
            logger.info(f"[{study_name}] Evaluating best model on test set: {best_finetuned_model_path}")
            
            model_class_str = finetune_config_dict['model'].get('architecture_class', 'SelfSupervisedViTWithATS')
            model_to_eval_params = finetune_config_dict['model']

            # Ensure the test_loader_config points to the correct test data
            if 'official_test_list_csv' in main_cfg['data']['paths'] and main_cfg['data']['paths']['official_test_list_csv']:
                 test_loader_config['data_config']['test_list_csv'] = main_cfg['data']['paths']['official_test_list_csv']
                 test_loader_config['data_config']['test_image_dir'] = main_cfg['data']['paths'].get('official_test_image_dir', main_cfg['data']['paths']['train_image_dir']) # Assuming same image dir if not specified
            elif 'test_list_csv' in main_cfg['data']['paths'] and main_cfg['data']['paths']['test_list_csv']:
                 test_loader_config['data_config']['test_list_csv'] = main_cfg['data']['paths']['test_list_csv']
                 test_loader_config['data_config']['test_image_dir'] = main_cfg['data']['paths'].get('test_image_dir', main_cfg['data']['paths']['train_image_dir'])
            else: # Fallback to the val split used during training if no separate official test set
                 test_loader_config['data_config']['test_list_csv'] = main_cfg['data']['paths']['val_list_csv']
                 test_loader_config['data_config']['test_image_dir'] = main_cfg['data']['paths']['val_image_dir']


            # Determine the output directory for test results for this specific study
            # Use the checkpoint directory from the current finetune run
            study_finetune_checkpoint_dir = finetune_config_dict['results']['checkpoint_dir']
            test_results_output_dir = os.path.join(study_finetune_checkpoint_dir, "test_evaluation_results")
            os.makedirs(test_results_output_dir, exist_ok=True) # Ensure the directory exists

            test_results = evaluate_model_on_test_set(
                model_config=model_to_eval_params,
                model_class_identifier=model_class_str,
                checkpoint_path=best_finetuned_model_path,
                test_loader_config=test_loader_config,
                device=device,
                output_dir=test_results_output_dir # <--- ADDED REQUIRED ARGUMENT
            )

            if test_results:
                logger.info(f"[{study_name}] Test Results: AUC Macro = {test_results.get('auc_macro', 'N/A'):.4f}")
                result_entry = {'study_name': study_name}
                result_entry.update({k: v for k,v in test_results.items() if isinstance(v, (float, np.floating))}) 
                
                if 'auc_per_class' in test_results and test_results.get('disease_labels'):
                    for i, label in enumerate(test_results['disease_labels']):
                        result_entry[f'auc_{label}'] = test_results['auc_per_class'][i]
                ablation_results.append(result_entry)
            else:
                logger.error(f"[{study_name}] Evaluation failed or returned no results.")
        else:
            logger.error(f"[{study_name}] No best finetuned model checkpoint found at {best_finetuned_model_path}. Skipping evaluation.")

    # Save ablation results to CSV
    if ablation_results:
        results_df = pd.DataFrame(ablation_results)
        
        # Ensure the ablation_tables_dir exists in main_cfg's results
        ablation_tables_dir = main_cfg['results'].get('ablation_tables_dir', os.path.join(main_cfg['results']['checkpoint_dir'], "ablation_tables"))
        os.makedirs(ablation_tables_dir, exist_ok=True)
        
        csv_path = os.path.join(ablation_tables_dir, f"{dataset_name}_ablation_summary.csv")
        results_df.to_csv(csv_path, index=False)
        logger.info(f"Ablation study results saved to {csv_path}")

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description="Run Ablation Studies")
    # Main config for paths, dataset, etc.
    parser.add_argument('--main_config', type=str, required=True, help="Path to the main project config YAML file (for paths, data).")
    # Ablation specific config defining studies
    parser.add_argument('--ablation_config', type=str, required=True, help="Path to the ablation studies definition YAML file.")
    args = parser.parse_args()
    run_ablation_study(args.ablation_config, args.main_config)