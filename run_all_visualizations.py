# /content/run_all_visualizations.py

import subprocess
import os
import logging
import yaml # Used for loading config files if needed, but primarily data comes from models_to_visualize dict

# Setup basic logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def run_visualization_script(script_relative_path, args_dict, model_name, sub_dir_name):
    """
    Runs a Python visualization script in a subprocess with given arguments.
    """
    # Construct the base command: python -m <module_name>
    # Convert 'src/visualizations/script.py' to 'src.visualizations.script'
    module_name = script_relative_path.replace('/', '.').replace('.py', '')
    command = ["python", "-m", module_name]

    # Add arguments from the dictionary
    for arg_name, arg_value in args_dict.items():
        # Handle boolean flags (if any are expected as just `--flag` without value)
        if isinstance(arg_value, bool):
            if arg_value:
                command.append(f"--{arg_name}")
        else:
            command.append(f"--{arg_name}")
            command.append(str(arg_value))

    # Set PYTHONPATH for the subprocess
    env = os.environ.copy()
    env['PYTHONPATH'] = '/content' # Ensure /content is on the path for src module resolution

    # Create model-specific output directory for visualization results
    full_output_dir = os.path.join("/content/results/all_model_visualizations", model_name, sub_dir_name)
    os.makedirs(full_output_dir, exist_ok=True)
    command.append(f"--output_dir={full_output_dir}") # Append output_dir argument

    logger.info(f"Running command for {model_name} / {sub_dir_name}:\n{' '.join(command)}")

    try:
        result = subprocess.run(command, capture_output=True, text=True, check=False, env=env)
        if result.returncode != 0:
            logger.error(f"Error running {script_relative_path} for {model_name} / {sub_dir_name}.")
            logger.error(f"Stderr:\n{result.stderr}")
            logger.error(f"Stdout:\n{result.stdout}")
        else:
            logger.info(f"Successfully ran {script_relative_path} for {model_name} / {sub_dir_name}.")
            # logger.info(f"Stdout:\n{result.stdout}") # Uncomment if you want to see successful stdout
    except FileNotFoundError:
        logger.error(f"Python interpreter or script not found. Command: {' '.join(command)}")
    except Exception as e:
        logger.error(f"An unexpected error occurred: {e}")

if __name__ == "__main__":
    logger.info("Starting batch visualization for multiple models and images.")

    # --- Your complete Configuration for models ---
    models_to_visualize = [
        # --- 1. Main Proposed Model ---
        {
            "name": "ViT_ATS_CDSP_Main",
            "category": "main",
            "model_type": "vit",
            "model_class_identifier": "SelfSupervisedViTWithATS",
            "checkpoint": "/content/results/checkpoints/finetuned/NIH_ViT_ATS_CDSP_Finetune_best_earlystop.pth",
            "config": "/content/src/config/finetune_config.yaml",
            "config_key_in_yaml": "model", # Key to look up in finetune_config.yaml
            "grad_cam_target_layer": 'backbone.norm'
        },

        # --- 2. Baseline Models ---
        {
            "name": "ResNet50_Baseline",
            "category": "baseline",
            "model_type": "cnn",
            "model_class_identifier": "BaselineResNet",
            "checkpoint": "/content/results/checkpoints/baselines/NIH_ResNet50_Baseline_best.pth",
            "config": "/content/src/config/baselines_config.yaml",
            "config_key_in_yaml": "ResNet50", # <--- CRITICAL CHANGE: Matches key in baselines_config.yaml
            "grad_cam_target_layer": "backbone.layer4"
        },
        {
            "name": "DenseNet121_Baseline",
            "category": "baseline",
            "model_type": "cnn",
            "model_class_identifier": "BaselineDenseNet",
            "checkpoint": "/content/results/checkpoints/baselines/NIH_DenseNet121_Baseline_best.pth",
            "config": "/content/src/config/baselines_config.yaml",
            "config_key_in_yaml": "DenseNet121", # <--- CRITICAL CHANGE: Matches key in baselines_config.yaml
            "grad_cam_target_layer": "backbone.features.denseblock4"
        },
        {
            "name": "ViT_Baseline",
            "category": "baseline",
            "model_type": "vit",
            "model_class_identifier": "BaselineViT",
            "checkpoint": "/content/results/checkpoints/baselines/NIH_ViT-B_Baseline_best.pth",
            "config": "/content/src/config/baselines_config.yaml",
            "config_key_in_yaml": "ViT-B", # <--- CRITICAL CHANGE: Matches key in baselines_config.yaml
            "grad_cam_target_layer": 'backbone.norm'
        },

        # --- 3. Ablation Study Models ---
        {
            "name": "ViT_CDSP_No_ATS",
            "category": "ablation",
            "model_type": "vit",
            "model_class_identifier": "SelfSupervisedViTWithATS", # Assuming same class for ablations
            "checkpoint": "/content/results/checkpoints/NIH_ViT_ATS_CDSP/Ablation_ViT_CDSP_No_ATS_NIH_finetune_checkpoints/Ablation_ViT_CDSP_No_ATS_NIH_best.pth",
            "config": "/content/src/config/ablation_config.yaml",
            "config_key_in_yaml": "ViT_CDSP_No_ATS", # Assuming this is the key in ablation_config.yaml
            "grad_cam_target_layer": 'backbone.norm'
        },
        {
            "name": "ViT_ATS_SimCLR",
            "category": "ablation",
            "model_type": "vit",
            "model_class_identifier": "SelfSupervisedViTWithATS",
            "checkpoint": "/content/results/checkpoints/NIH_ViT_ATS_CDSP/Ablation_ViT_ATS_SimCLR_NIH_finetune_checkpoints/Ablation_ViT_ATS_SimCLR_NIH_best.pth",
            "config": "/content/src/config/ablation_config.yaml",
            "config_key_in_yaml": "ViT_ATS_SimCLR", # Assuming this is the key in ablation_config.yaml
            "grad_cam_target_layer": 'backbone.norm'
        },
        {
            "name": "ViT_No_ATS_No_CDSP", # Your "Pure Baseline ViT"
            "category": "ablation",
            "model_type": "vit",
            "model_class_identifier": "BaselineViT", # Use BaselineViT for this pure baseline
            "checkpoint": "/content/results/checkpoints/NIH_ViT_ATS_CDSP/Ablation_ViT_No_ATS_No_CDSP_NIH_finetune_checkpoints/Ablation_ViT_No_ATS_No_CDSP_NIH_best.pth",
            "config": "/content/src/config/ablation_config.yaml",
            "config_key_in_yaml": "ViT_No_ATS_No_CDSP", # Assuming this is the key in ablation_config.yaml
            "grad_cam_target_layer": 'backbone.norm'
        },
        {
            "name": "ResNet50_ATS", # Your "ATS on CNN" ablation
            "category": "ablation",
            "model_type": "cnn",
            "model_class_identifier": "ResNetWithATS",
            "checkpoint": "/content/results/checkpoints/NIH_ViT_ATS_CDSP/Ablation_ATS_on_ResNet50_NIH_finetune_checkpoints/Ablation_ATS_on_ResNet50_NIH_best.pth",
            "config": "/content/src/config/ablation_config.yaml",
            "config_key_in_yaml": "ResNet50_ATS", # Assuming this is the key in ablation_config.yaml
            "grad_cam_target_layer": "backbone.layer4"
        }
    ]

    # Define images (using absolute paths or paths relative to /content)
    # Ensure these image paths exist
    images_to_visualize = [
    "/content/data/NIH_Sample_Stratified/NIH_Sample_Stratified/images_valid/00000001_000.png",
    #"/content/data/NIH_Sample_Stratified/NIH_Sample_Stratified/images_valid/00000001_001.png",
    #"/content/data/NIH_Sample_Stratified/NIH_Sample_Stratified/images_valid/00000003_000.png",
    #"/content/data/NIH_Sample_Stratified/NIH_Sample_Stratified/images_valid/00000003_003.png",
    #"/content/data/NIH_Sample_Stratified/NIH_Sample_Stratified/images_valid/00000005_006.png",
    #"/content/data/NIH_Sample_Stratified/NIH_Sample_Stratified/images_valid/00000008_002.png",
]

    # Define which visualizations to run for each model/image combination
    # Options: "tsne_plots", "attention_maps", "grad_cam"
    visualizations_to_run = ["tsne_plots", "attention_maps", "grad_cam"] # Keep desired visualizations

    # --- Main Visualization Loop ---
    for model_info in models_to_visualize:
        model_name = model_info["name"]
        model_type = model_info["model_type"]
        model_config_path = model_info["config"] # This is the specific config for the model (finetune, baseline, ablation)
        checkpoint_path = model_info["checkpoint"]
        model_class_identifier = model_info["model_class_identifier"]
        
        # --- CRITICAL CHANGE: Use the specific config_key_in_yaml ---
        config_yaml_key = model_info["config_key_in_yaml"]

        # All models use the same base data config for NIH data properties (image size, num_classes etc.)
        data_config_path = "/content/src/config/nih_vit_base_config.yaml"

        logger.info(f"\n--- Processing Model: {model_name} ({model_type}) ---")
        logger.info(f"  Model Config: {model_config_path}")
        logger.info(f"  Data Config: {data_config_path}")
        logger.info(f"  Checkpoint: {checkpoint_path}")
        logger.info(f"  Config YAML Key: {config_yaml_key}") # This should now match YAML exactly

        # --- 1. t-SNE Plots ---
        if "tsne_plots" in visualizations_to_run:
            logger.info(f"Running t-SNE for {model_name}")
            run_visualization_script(
                script_relative_path="src/visualizations/representation_viz.py",
                args_dict={
                    "checkpoint_path": checkpoint_path,
                    "model_config_path": model_config_path,
                    "config_yaml_key": config_yaml_key,
                    "model_class_identifier": model_class_identifier,
                    "data_config_path": data_config_path,
                    "data_subset_type": "val", # For t-SNE, usually validate data
                    "num_samples": 1000,
                    "output_prefix": f"{model_name}_Val_TSNE",
                },
                model_name=model_name,
                sub_dir_name="tsne_plots"
            )

        # --- 2. Image-specific Visualizations (Attention Maps, Grad-CAM) ---
        for image_prefix, image_path in images_to_visualize.items():
            # Only run attention maps for ViT-like models
            if "attention_maps" in visualizations_to_run and model_type == "vit":
                logger.info(f"Running Attention Maps for {model_name} on {image_prefix}")
                run_visualization_script(
                    script_relative_path="src/visualizations/attention_maps.py",
                    args_dict={
                        "checkpoint_path": checkpoint_path,
                        "model_config_path": model_config_path,
                        "data_config_path": data_config_path,
                        "config_yaml_key": config_yaml_key,
                        "model_class_identifier": model_class_identifier,
                        "image_path": image_path,
                        "layer_to_viz": 11, # Example: last block for ViT (index for 12-block model)
                        "heads_to_viz": "all",
                        "output_prefix": f"{image_prefix}_attention_map",
                    },
                    model_name=model_name,
                    sub_dir_name=os.path.join(image_prefix, "attention_maps") # Organize per image in subfolder
                )

            # Run Grad-CAM for both ViT and CNN models
            if "grad_cam" in visualizations_to_run:
                logger.info(f"Running Grad-CAM for {model_name} on {image_prefix}")

                # Use the grad_cam_target_layer defined in your model_info, fallback if None
                actual_grad_cam_target_layer = model_info.get("grad_cam_target_layer")
                if not actual_grad_cam_target_layer:
                    if model_type == "vit":
                        actual_grad_cam_target_layer = 'backbone.norm'
                    elif model_type == "cnn":
                        actual_grad_cam_target_layer = 'backbone.layer4'
                    else:
                        logger.warning(f"No specific grad_cam_target_layer defined for {model_name} and no default for {model_type}. Grad-CAM might fail.")
                        continue

                run_visualization_script(
                    script_relative_path="src/visualizations/grad_cam.py",
                    args_dict={
                        "checkpoint_path": checkpoint_path,
                        "model_config_path": model_config_path,
                        "data_config_path": data_config_path,
                        "config_yaml_key": config_yaml_key,
                        "model_class_identifier": model_class_identifier,
                        "image_path": image_path,
                        "target_class_idx": 0, # Assuming target class 0 for NIH (adjust as needed)
                        "target_layer": actual_grad_cam_target_layer,
                        "cam_method": "GradCAM",
                        "output_prefix": f"{image_prefix}_grad_cam",
                    },
                    model_name=model_name,
                    sub_dir_name=os.path.join(image_prefix, "grad_cam")
                )

    logger.info("Batch visualization complete.")