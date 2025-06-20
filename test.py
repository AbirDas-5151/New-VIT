import os
import subprocess
import logging
import yaml # Import yaml to potentially read model_class_identifier from config if needed

# Setup basic logging for this wrapper script
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# --- Configuration for your Models ---
# This list now includes all 8 confirmed model configurations.
# Ensure checkpoints and config paths are accurate for your setup.
# IMPORTANT: I've added 'model_class_identifier' for each model.
# YOU MUST VERIFY THESE IDENTIFIERS match the class names in your
# src/evaluation/evaluate_model.py's load_model_for_evaluation function.
models_to_visualize = [
    # --- 1. Main Proposed Model ---
    {
        "name": "ViT_ATS_CDSP_Main",
        "category": "main",
        "model_type": "vit",
        # This MUST be the actual Python class name as expected by evaluate_model.py's MODEL_MODULE_MAP
        "model_class_identifier": "SelfSupervisedViTWithATS",
        "checkpoint": "/content/results/checkpoints/finetuned/NIH_ViT_ATS_CDSP_Finetune_best_earlystop.pth", # Adjust as needed
        "config": "/content/src/config/finetune_config.yaml", # Adjust as needed
        "grad_cam_target_layer": None
    },

    # --- 2. Baseline Models ---
    {
        "name": "ResNet50_Baseline",
        "category": "baseline",
        "model_type": "cnn",
        # This MUST be "BaselineResNet" to match MODEL_MODULE_MAP in evaluate_model.py
        "model_class_identifier": "BaselineResNet", # <--- RE-CHANGE MADE HERE!
        "checkpoint": "/content/results/checkpoints/baselines/NIH_ResNet50_Baseline_best.pth",
        "config": "/content/src/config/baselines_config.yaml",
        "grad_cam_target_layer": "backbone.layer4" # Assumes this is the correct layer for Grad-CAM
    },
    {
        "name": "DenseNet121_Baseline",
        "category": "baseline",
        "model_type": "cnn",
        # This MUST be "BaselineDenseNet" to match MODEL_MODULE_MAP in evaluate_model.py
        "model_class_identifier": "BaselineDenseNet", # <--- RE-CHANGE MADE HERE!
        "checkpoint": "/content/results/checkpoints/baselines/NIH_DenseNet121_Baseline_best.pth",
        "config": "/content/src/config/baselines_config.yaml",
        "grad_cam_target_layer": "backbone.features.denseblock4" # Assumes this is the correct layer for Grad-CAM
    },
    {
        "name": "ViT_Baseline",
        "category": "baseline",
        "model_type": "vit",
        # This MUST be "BaselineViT" to match MODEL_MODULE_MAP in evaluate_model.py
        "model_class_identifier": "BaselineViT", # <--- RE-CHANGE MADE HERE!
        "checkpoint": "/content/results/checkpoints/baselines/NIH_ViT-B_Baseline_best.pth",
        "config": "/content/src/config/baselines_config.yaml",
        "grad_cam_target_layer": None # Assuming ViT Grad-CAM is handled differently or not needed
    },

    # --- 3. Ablation Study Models ---
    {
        "name": "ViT_CDSP_No_ATS",
        "category": "ablation",
        "model_type": "vit",
        # This MUST be "SelfSupervisedViTWithATS" to match MODEL_MODULE_MAP
        # (assuming this ablation uses that specific class, which is common for your custom ViTs)
        "model_class_identifier": "SelfSupervisedViTWithATS", # <--- RE-CHANGE MADE HERE!
        "checkpoint": "/content/results/checkpoints/NIH_ViT_ATS_CDSP/Ablation_ViT_CDSP_No_ATS_NIH_finetune_checkpoints/Ablation_ViT_CDSP_No_ATS_NIH_best.pth",
        "config": "/content/src/config/ablation_config.yaml",
        "grad_cam_target_layer": None
    },
    {
        "name": "ViT_ATS_SimCLR",
        "category": "ablation",
        "model_type": "vit",
        # This MUST be "SelfSupervisedViTWithATS" to match MODEL_MODULE_MAP
        "model_class_identifier": "SelfSupervisedViTWithATS", # <--- RE-CHANGE MADE HERE!
        "checkpoint": "/content/results/checkpoints/NIH_ViT_ATS_CDSP/Ablation_ViT_ATS_SimCLR_NIH_finetune_checkpoints/Ablation_ViT_ATS_SimCLR_NIH_best.pth",
        "config": "/content/src/config/ablation_config.yaml",
        "grad_cam_target_layer": None
    },
    {
        "name": "ViT_No_ATS_No_CDSP", # Your "Pure Baseline ViT"
        "category": "ablation",
        "model_type": "vit",
        # This MUST be "BaselineViT" to match MODEL_MODULE_MAP (as it's a standard ViT)
        "model_class_identifier": "BaselineViT", # <--- RE-CHANGE MADE HERE!
        "checkpoint": "/content/results/checkpoints/NIH_ViT_ATS_CDSP/Ablation_ViT_No_ATS_No_CDSP_NIH_finetune_checkpoints/Ablation_ViT_No_ATS_No_CDSP_NIH_best.pth",
        "config": "/content/src/config/ablation_config.yaml",
        "grad_cam_target_layer": None
    },
    {
        "name": "ResNet50_ATS", # Your "ATS on CNN" ablation
        "category": "ablation",
        "model_type": "cnn",
        # This MUST be "ResNetWithATS" to match MODEL_MODULE_MAP
        "model_class_identifier": "ResNetWithATS", # <--- RE-CHANGE MADE HERE!
        "checkpoint": "/content/results/checkpoints/NIH_ViT_ATS_CDSP/Ablation_ATS_on_ResNet50_NIH_finetune_checkpoints/Ablation_ATS_on_ResNet50_NIH_best.pth",
        "config": "/content/src/config/ablation_config.yaml",
        "grad_cam_target_layer": "backbone.layer4" # Assumes this is the correct layer for Grad-CAM
    },
]

# --- Configuration for your Images ---
# IMPORTANT: Replace with YOUR actual image paths
images_to_visualize = [
    "/content/data/NIH_Sample_Stratified/NIH_Sample_Stratified/images_valid/00000001_000.png",
    #"/content/data/NIH_Sample_Stratified/NIH_Sample_Stratified/images_valid/00000001_001.png",
    #"/content/data/NIH_Sample_Stratified/NIH_Sample_Stratified/images_valid/00000003_000.png",
    #"/content/data/NIH_Sample_Stratified/NIH_Sample_Stratified/images_valid/00000003_003.png",
    #"/content/data/NIH_Sample_Stratified/NIH_Sample_Stratified/images_valid/00000005_006.png",
    #"/content/data/NIH_Sample_Stratified/NIH_Sample_Stratified/images_valid/00000008_002.png",
]

# --- Common Visualization Settings ---
BASE_OUTPUT_DIR = "/content/results/all_model_visualizations/"
TARGET_CLASS_IDX = 0 # Example: index for 'Atelectasis'. Adjust as needed.
VIT_BLOCK_INDEX = -1 # Usually the last block for Grad-CAM in ViTs
PYTHON_PATH = "/content" # Your project root for PYTHONPATH


# --- Function to run a visualization script ---
def run_visualization_script(script_path, args_dict, model_name, sub_dir_name):
    output_subdir = os.path.join(BASE_OUTPUT_DIR, model_name, sub_dir_name)
    os.makedirs(output_subdir, exist_ok=True)

    cmd = [
        "python",
        script_path,
    ]
    for arg_name, arg_value in args_dict.items():
        if isinstance(arg_value, list): # For nargs='+' arguments
            cmd.append(f"--{arg_name}")
            cmd.extend([str(x) for x in arg_value])
        elif arg_value is not None:
            cmd.append(f"--{arg_name}")
            cmd.append(str(arg_value))

    # Override output_dir for specific script run
    cmd.extend(["--output_dir", output_subdir])

    logger.info(f"Running command for {model_name} / {sub_dir_name}:\n{' '.join(cmd)}")

    try:
        process = subprocess.run(cmd, check=True, cwd=PYTHON_PATH, capture_output=True, text=True)
        logger.info(f"Successfully completed: {script_path.split('/')[-1]} for {model_name} / {sub_dir_name}")
        # logger.debug(f"Stdout:\n{process.stdout}") # Uncomment for verbose output
    except subprocess.CalledProcessError as e:
        logger.error(f"Error running {script_path.split('/')[-1]} for {model_name} / {sub_dir_name}.")
        logger.error(f"Stderr:\n{e.stderr}")
        logger.error(f"Stdout:\n{e.stdout}")
    except FileNotFoundError:
        logger.error(f"Python or script not found. Check path: {script_path}")


# --- Main execution loop ---
if __name__ == "__main__":
    logger.info("Starting batch visualization for multiple models and images.")

    for model_info in models_to_visualize:
        model_name = model_info["name"]
        model_type = model_info["model_type"]
        model_class_identifier = model_info["model_class_identifier"] # New: Get the identifier
        model_checkpoint = model_info["checkpoint"]
        model_config = model_info["config"]
        grad_cam_target_layer = model_info["grad_cam_target_layer"]

        logger.info(f"\n--- Processing Model: {model_name} ({model_type}) ---")

        # --- Run t-SNE (usually once per model, not per image) ---
        tsne_args = {
            "model_checkpoint_path": model_checkpoint,
            "model_config_path": model_config,
            "model_class_identifier": model_class_identifier, # <--- Pass the new argument
            "data_config_path": "/content/src/config/nih_vit_base_config.yaml", # Use a base data config that points to your actual data for t-SNE
            "data_subset_type": "val", # Or "train", "test"
            "num_samples": 1000, # Can be adjusted
            "eval_run_name": f"{model_name}_Val_TSNE",
            "target_labels_for_coloring": [TARGET_CLASS_IDX] # Example: color by specific disease
        }
        run_visualization_script(os.path.join(PYTHON_PATH, "src/visualizations/representation_viz.py"),
                                 tsne_args, model_name, "tsne_plots")

        for image_path in images_to_visualize:
            image_filename = os.path.basename(image_path).split('.')[0]

            # --- Run Attention Maps (Only for ViT-based models) ---
            if model_type == "vit":
                logger.info(f"Running Attention Maps for {model_name} on {image_filename}")
                attention_map_args = {
                    "model_checkpoint_path": model_checkpoint,
                    "model_config_path": model_config,
                    "model_class_identifier": model_class_identifier, # <--- Pass the new argument
                    "image_path": image_path,
                    "layer_to_viz": 11, # Specific ViT layer, adjust if needed (e.g., last block)
                    "heads_to_viz": "all",
                }
                run_visualization_script(os.path.join(PYTHON_PATH, "src/visualizations/attention_maps.py"),
                                         attention_map_args, model_name, image_filename)
            else:
                logger.info(f"Skipping Attention Maps for {model_name} (not a ViT model).")

            # --- Run Grad-CAM ---
            logger.info(f"Running Grad-CAM for {model_name} on {image_filename}")
            grad_cam_args = {
                "model_checkpoint_path": model_checkpoint,
                "model_config_path": model_config,
                "model_class_identifier": model_class_identifier, # <--- Pass the new argument
                "image_path": image_path,
                "target_class_idx": TARGET_CLASS_IDX,
                "model_type": model_type, # Pass the detected model type
                "vit_block_index": VIT_BLOCK_INDEX if model_type == "vit" else None, # Only for ViT
                "target_cnn_layer_name": grad_cam_target_layer if model_type == "cnn" else None, # Only for CNN
            }
            run_visualization_script(os.path.join(PYTHON_PATH, "src/visualizations/grad_cam.py"),
                                     grad_cam_args, model_name, image_filename)

    logger.info("All batch visualizations completed.")