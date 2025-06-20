import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Define the paths to your result files (assuming they are now correct)
FILE_PATHS = {
    "Our Model (ViT+ATS+CDSP) JSON": "./results/evaluation_jsons/test/NIH_ViT_ATS_CDSP_Final_Evaluation.json",
    "Baselines Summary CSV": "./results/csv_reports/NIH_baselines_summary.csv",
    "Ablation Summary CSV": "./results/ablation_tables/NIH_ablation_summary.csv",
}

# Define the 5 key metrics to plot
METRICS_TO_PLOT = [
    "auc_macro",
    "mAP",
    "f1_macro",
    "precision_macro",
    "recall_macro",
]

all_models_data = {}

# --- 1. Process "Our Model" JSON file ---
our_model_path = FILE_PATHS["Our Model (ViT+ATS+CDSP) JSON"]
try:
    with open(our_model_path, 'r') as f:
        our_model_results = json.load(f)
    
    our_model_metrics = {}
    for metric in METRICS_TO_PLOT:
        if metric in our_model_results:
            our_model_metrics[metric] = our_model_results[metric]
        else:
            print(f"Warning: Metric '{metric}' not found in Our Model JSON for 'Our Model (ViT+ATS+CDSP)'.")
    all_models_data["Our Model (ViT+ATS+CDSP)"] = our_model_metrics
    print(f"Loaded data for 'Our Model (ViT+ATS+CDSP)' from: {our_model_path}")
except FileNotFoundError:
    print(f"Error: Our Model JSON file not found at '{our_model_path}'. Please check the path.")
except json.JSONDecodeError:
    print(f"Error: Could not decode JSON from '{our_model_path}'. File might be corrupted or empty.")
except Exception as e:
    print(f"An unexpected error occurred while processing Our Model JSON: {e}")


# --- 2. Process Baselines Summary CSV ---
baselines_csv_path = FILE_PATHS["Baselines Summary CSV"]
try:
    baselines_df = pd.read_csv(baselines_csv_path)
    
    # Map baseline model names for clearer labels in the chart
    baseline_model_map = {
        'ResNet50': 'Baseline ResNet50',
        'DenseNet121': 'Baseline DenseNet121',
        'ViT-B': 'Baseline ViT-B',
    }
    
    for index, row in baselines_df.iterrows():
        model_name_key = row['model'] # Assuming 'model' column holds the key like 'ResNet50'
        display_name = baseline_model_map.get(model_name_key, model_name_key) # Use mapped name if available
        
        baseline_metrics = {}
        for metric in METRICS_TO_PLOT:
            if metric in row:
                baseline_metrics[metric] = row[metric]
            else:
                print(f"Warning: Metric '{metric}' not found for '{display_name}' in Baselines CSV.")
        all_models_data[display_name] = baseline_metrics
    print(f"Loaded data for Baselines from: {baselines_csv_path}")

except FileNotFoundError:
    print(f"Error: Baselines Summary CSV file not found at '{baselines_csv_path}'. Please check the path.")
except (pd.errors.EmptyDataError, pd.errors.ParserError) as e:
    print(f"Error processing Baselines CSV ({baselines_csv_path}): {e}")
except Exception as e:
    print(f"An unexpected error occurred while processing Baselines CSV: {e}")


# --- 3. Process Ablation Summary CSV ---
ablation_csv_path = FILE_PATHS["Ablation Summary CSV"]
try:
    ablation_df = pd.read_csv(ablation_csv_path)
    
    # Map study_name to more readable names for the chart
    ablation_study_map = {
        'ViT_CDSP_No_ATS': 'Ablation: ViT+CDSP (No ATS)',
        'ViT_ATS_SimCLR': 'Ablation: ViT+ATS (SimCLR)',
        'ViT_No_ATS_No_CDSP': 'Ablation: ViT (No ATS, No CDSP, Timm Pretrained)',
        'ATS_on_ResNet50': 'Ablation: ATS on ResNet50 (Timm Pretrained)',
    }

    for index, row in ablation_df.iterrows():
        study_name_key = row['study_name'] # Assuming 'study_name' column holds the key
        display_name = ablation_study_map.get(study_name_key, f"Ablation: {study_name_key}")
        
        ablation_metrics = {}
        for metric in METRICS_TO_PLOT:
            if metric in row:
                ablation_metrics[metric] = row[metric]
            else:
                print(f"Warning: Metric '{metric}' not found for '{display_name}' in Ablation CSV.")
        all_models_data[display_name] = ablation_metrics
    print(f"Loaded data for Ablation Studies from: {ablation_csv_path}")

except FileNotFoundError:
    print(f"Error: Ablation Summary CSV file not found at '{ablation_csv_path}'. Please check the path.")
except (pd.errors.EmptyDataError, pd.errors.ParserError) as e:
    print(f"Error processing Ablation CSV ({ablation_csv_path}): {e}")
except Exception as e:
    print(f"An unexpected error occurred while processing Ablation CSV: {e}")


# --- Consolidate data into a DataFrame and Generate Bar Charts ---
if not all_models_data:
    print("\nNo model data was loaded. Cannot generate charts. Please ensure your file paths are correct and files exist.")
else:
    # Convert the dictionary of metrics to a Pandas DataFrame
    # Transpose so models are rows and metrics are columns
    metrics_df = pd.DataFrame.from_dict(all_models_data, orient='index')
    metrics_df.index.name = 'Model'
    
    print("\n--- Consolidated Metrics Data ---")
    print(metrics_df)

    # Prepare output directory for plots
    output_plot_dir = "./results/plots/"
    os.makedirs(output_plot_dir, exist_ok=True)

    # Generate a separate bar chart for each metric
    for metric in METRICS_TO_PLOT:
        if metric not in metrics_df.columns:
            print(f"Skipping plot for '{metric}' as it's not available in the consolidated data.")
            continue

        plt.figure(figsize=(12, 7)) # Adjust figure size as needed
        
        # Sort models by the current metric's value for better visualization
        plot_data = metrics_df[[metric]].sort_values(by=metric, ascending=False)
        
        sns.barplot(x=plot_data.index, y=metric, data=plot_data, palette="viridis")
        
        plt.title(f'Comparison of {metric.replace("_", " ").title()} Across Models', fontsize=16)
        plt.xlabel('Model', fontsize=12)
        plt.ylabel(metric.replace("_", " ").title(), fontsize=12)
        plt.xticks(rotation=45, ha='right', fontsize=10) # Rotate and align labels
        plt.yticks(fontsize=10)
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        plt.tight_layout()

        # Add value labels on top of bars
        for container in plt.gca().containers: # Get current axes and its bar containers
            plt.bar_label(container, fmt='%.4f', label_type='edge', padding=3, fontsize=9)

        plot_filename = os.path.join(output_plot_dir, f"model_comparison_{metric}.png")
        plt.savefig(plot_filename, bbox_inches='tight', dpi=300)
        print(f"Bar chart for '{metric}' saved to: {plot_filename}")
        plt.show()

    print("\nAll requested bar charts have been generated and saved!")