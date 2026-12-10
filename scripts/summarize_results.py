import json
import pandas as pd
import os

import argparse

parser = argparse.ArgumentParser(description="Inspect the final evaluation, baseline and ablation result files.")
parser.add_argument("--results_dir", default="results", help="Folder that holds the three result files")
args = parser.parse_args()

FILE_PATHS = {
    "Our Model (ViT+ATS+CDSP) JSON": os.path.join(args.results_dir, "NIH_ViT_ATS_CDSP_Final_Evaluationtest.json"),
    "Baselines Summary CSV": os.path.join(args.results_dir, "NIH_baselines_summary.csv"),
    "Ablation Summary CSV": os.path.join(args.results_dir, "NIH_ablation_summary.csv"),
}

print("--- Inspecting Result Files for Available Metrics ---")
print("-" * 50)

for model_group_name, file_path in FILE_PATHS.items():
    print(f"\nChecking: {model_group_name} ({file_path})")
    if not os.path.exists(file_path):
        print(f"  ERROR: File not found at '{file_path}'. Please ensure the path is correct and the script generating it has been run.")
        print("-" * 50)
        continue

    if file_path.endswith('.json'):
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)
            print("  Top-level keys (potential metrics):")
            for key in data.keys():
                # For per-class metrics, you might see a general key like 'auc_per_class'
                # For detailed inspection, you'd need to look at content, but this gives overview.
                print(f"    - {key}")
            # Optional: print a snippet of actual values for a few keys
            # print("\n  Example values for a few top-level keys:")
            # for i, (key, value) in enumerate(data.items()):
            #     if i >= 3: break # Limit to first 3 examples
            #     print(f"    {key}: {str(value)[:100]}...") # Print up to 100 chars
            
        except json.JSONDecodeError:
            print(f"  ERROR: Could not decode JSON from '{file_path}'. File might be corrupted or empty.")
        except Exception as e:
            print(f"  An unexpected error occurred while reading JSON: {e}")

    elif file_path.endswith('.csv'):
        try:
            df = pd.read_csv(file_path)
            print("  Available columns (potential metrics):")
            for col in df.columns:
                print(f"    - {col}")
            # Optional: print first few rows to see data types and content
            # print("\n  First 3 rows of data:")
            # print(df.head(3).to_string())
            
        except pd.errors.EmptyDataError:
            print(f"  ERROR: CSV file '{file_path}' is empty.")
        except pd.errors.ParserError:
            print(f"  ERROR: Could not parse CSV from '{file_path}'. File might be malformed.")
        except Exception as e:
            print(f"  An unexpected error occurred while reading CSV: {e}")
    else:
        print(f"  Unsupported file type: {file_path}")
    print("-" * 50)

print("\nOnce you've identified the common or desired metric names, please let me know!")
print("For example, 'auc_macro', 'accuracy_macro', 'f1_macro', etc.")