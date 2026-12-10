import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
import pandas as pd
import os
import numpy as np
import ast # Import for literal_eval

# Placeholder for RandAugment (REMOVE THIS IF YOU ARE IMPORTING IT FROM augmentations.py)
# If get_data_loaders directly uses this class, you MUST ensure it's removed or correctly integrated.
# Based on the structure, get_data_loaders will import from augmentations.py, so this
# placeholder should ideally be removed from datasets.py to avoid confusion.
# For now, I'm keeping it as a comment to highlight it should be handled based on import logic.
# class RandAugment:
#     def __init__(self, n, m):
#         self.n = n
#         self.m = m
#     def __call__(self, img):
#         return img

class NIHChestXrayDataset(Dataset):
    def __init__(self, csv_file, img_dir, image_size=(224, 224), transform=None, label_smoothing_epsilon=0.1, pseudo_labeling_threshold=None, disease_labels=None, num_classes=14):
        self.img_dir = img_dir
        self.df = pd.read_csv(csv_file)
        self.transform = transform

        # Ensure image_size is a tuple (width, height)
        if isinstance(image_size, int):
            self.image_size = (image_size, image_size)
        else:
            self.image_size = image_size

        self.label_smoothing_epsilon = label_smoothing_epsilon
        self.pseudo_labeling_threshold = pseudo_labeling_threshold # For uncertain (-1) labels if applicable

        if disease_labels is None:
            self.disease_labels = [
                'Atelectasis', 'Cardiomegaly', 'Effusion', 'Infiltration', 'Mass', 'Nodule',
                'Pneumonia', 'Pneumothorax', 'Consolidation', 'Edema', 'Emphysema',
                'Fibrosis', 'Pleural_Thickening', 'Hernia'
            ]
        else:
            self.disease_labels = disease_labels

        self.num_classes = len(self.disease_labels)

        # Filter for images existing in the directory
        # This is CRUCIAL for robustness and prevents FileNotFoundError during __getitem__
        initial_len = len(self.df)
        self.df['Image Index'] = self.df['Image Index'].str.strip()
        self.df['full_img_path'] = self.df['Image Index'].apply(lambda x: os.path.join(self.img_dir, x))
        self.df = self.df[self.df['full_img_path'].apply(os.path.exists)].reset_index(drop=True)

        if len(self.df) < initial_len:
            print(f"Warning: Filtered {initial_len - len(self.df)} non-existent images from {csv_file}. New dataset size: {len(self.df)}")
        else:
            print(f"Initialized dataset from {csv_file}. All {len(self.df)} images found in {self.img_dir}")

        # Pre-process all labels once during initialization for efficiency
        self.processed_labels = self._process_labels()


    def __len__(self):
        return len(self.df)

    def _process_labels(self):
        """Processes raw string labels into smoothed one-hot encoded tensors."""
        all_labels_tensors = []
        for _, row in self.df.iterrows():
            # Parse the string representation of a list into an actual list
            try:
                # Use ast.literal_eval to safely parse the string as a Python literal
                current_finding_labels = ast.literal_eval(row['Finding Labels'])
            except (ValueError, SyntaxError):
                # Handle cases where parsing fails, e.g., malformed string
                current_finding_labels = [] # Treat as no findings or log an error

            # --- FIX FOR PROBLEM 3: Correct multi-label smoothing for '0's ---
            # Each '0' label should be smoothed to 'epsilon', and '1' labels to '1 - epsilon'.
            label_vector = torch.full((self.num_classes,),
                                      self.label_smoothing_epsilon, # Correct: Initialize 0s to epsilon
                                      dtype=torch.float32)

            for i, disease in enumerate(self.disease_labels):
                if disease in current_finding_labels:
                    label_vector[i] = 1.0 - self.label_smoothing_epsilon
                # Non-present diseases now correctly remain at self.label_smoothing_epsilon
            # --- END FIX FOR PROBLEM 3 ---

            all_labels_tensors.append(label_vector)

        return torch.stack(all_labels_tensors)


    def __getitem__(self, idx):
        # Image path is now guaranteed to exist due to filtering in __init__
        img_path = self.df.iloc[idx]['full_img_path']

        # Retrieve pre-processed labels directly
        labels_tensor = self.processed_labels[idx]

        try:
            pil_image = Image.open(img_path).convert('RGB')

            if self.transform:
                image_tensor = self.transform(pil_image)
            else:
                # Fallback if no transform is provided, convert PIL Image to a tensor manually
                image_tensor = transforms.ToTensor()(pil_image)

        except Exception as e: # Catch any remaining image loading errors (e.g., corrupted corrupted file)
            print(f"Error loading image {img_path}: {e}. Returning dummy data.")
            # Return a dummy black image tensor if loading fails
            image_tensor = torch.zeros(3, self.image_size[0], self.image_size[1], dtype=torch.float32)

        return image_tensor, labels_tensor


class CheXpertDataset(Dataset):
    def __init__(self, csv_file, img_dir, image_size=(224, 224), transform=None, uncertainty_mode='ignore', label_smoothing_epsilon=0.01, disease_labels_subset=None, num_classes=14):
        self.img_dir = img_dir # Root directory of CheXpert, e.g., CheXpert-v1.0/
        self.df = pd.read_csv(csv_file)
        self.transform = transform

        # Ensure image_size is a tuple (width, height)
        if isinstance(image_size, int):
            self.image_size = (image_size, image_size)
        else:
            self.image_size = image_size

        self.uncertainty_mode = uncertainty_mode # 'ignore', 'to_positive', 'to_negative', 'smooth'
        self.label_smoothing_epsilon = label_smoothing_epsilon

        # Standard CheXpert competition 5 labels or a subset
        self.all_disease_labels = ['No Finding', 'Enlarged Cardiomediastinum', 'Cardiomegaly',
                                   'Lung Opacity', 'Lung Lesion', 'Edema', 'Consolidation',
                                   'Pneumonia', 'Atelectasis', 'Pneumothorax', 'Pleural Effusion',
                                   'Pleural Other', 'Fracture', 'Support Devices']

        if disease_labels_subset:
            self.disease_labels = disease_labels_subset
        else: # Use the 5 competition tasks by default if not specified
            self.disease_labels = ['Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema', 'Pleural Effusion']

        self.num_classes = len(self.disease_labels)

        # Filter out 'No Finding' if it's not explicitly in the target disease_labels
        if 'No Finding' not in self.disease_labels and 'No Finding' in self.df.columns:
            self.df = self.df[self.df['No Finding'] != 1.0]

        # Fill NaNs with 0 (negative) before processing uncertains
        self.df[self.disease_labels] = self.df[self.disease_labels].fillna(0)

        # Filter for images existing in the directory
        initial_len = len(self.df)
        self.df['full_img_path'] = self.df['Path'].apply(lambda x: os.path.join(self.img_dir, x))
        self.df = self.df[self.df['full_img_path'].apply(os.path.exists)].reset_index(drop=True)

        if len(self.df) < initial_len:
            print(f"Warning: Filtered {initial_len - len(self.df)} non-existent images from {csv_file}. New dataset size: {len(self.df)}")
        else:
            print(f"Initialized dataset from {csv_file}. All {len(self.df)} images found in {self.img_dir}")

        # Pre-process all labels once during initialization for efficiency
        self.processed_labels = self._process_labels()


    def __len__(self):
        return len(self.df)

    def _process_labels(self):
        """Processes raw CheXpert labels based on uncertainty_mode and applies smoothing."""
        all_labels_tensors = []
        for _, row in self.df.iterrows():
            processed_labels_list = []
            for disease in self.disease_labels:
                label_val = row[disease]
                final_label = 0.0 # Default

                if label_val == -1.0: # Uncertain
                    if self.uncertainty_mode == 'to_positive':
                        final_label = 1.0
                    elif self.uncertainty_mode == 'to_negative':
                        final_label = 0.0
                    elif self.uncertainty_mode == 'smooth':
                        final_label = 0.5 # A mid-value for uncertainty
                    else: # 'ignore' or default
                        final_label = 0.0
                elif label_val == 1.0: # Positive
                    final_label = 1.0
                else: # Negative (0.0)
                    final_label = 0.0

                # Apply label smoothing for definite positives/negatives if enabled
                if self.label_smoothing_epsilon > 0 and label_val != -1.0: # Don't smooth already handled uncertains this way
                    if final_label == 1.0:
                        final_label = 1.0 - self.label_smoothing_epsilon
                    else: # final_label == 0.0
                        # --- FIX FOR PROBLEM 3: Correct multi-label smoothing for '0's ---
                        final_label = self.label_smoothing_epsilon # Correct: For 0s, smooth to epsilon
                        # --- END FIX FOR PROBLEM 3 ---

                processed_labels_list.append(final_label)

            all_labels_tensors.append(torch.tensor(processed_labels_list, dtype=torch.float32))

        return torch.stack(all_labels_tensors)


    def __getitem__(self, idx):
        # Image path is now guaranteed to exist due to filtering in __init__
        img_path = self.df.iloc[idx]['full_img_path']

        # Retrieve pre-processed labels directly
        labels_tensor = self.processed_labels[idx]

        try:
            pil_image = Image.open(img_path).convert('RGB')

            if self.transform:
                image_tensor = self.transform(pil_image)
            else:
                # Fallback if no transform is provided, convert PIL Image to a tensor manually
                image_tensor = transforms.ToTensor()(pil_image)

        except Exception as e: # Catch any remaining image loading errors (e.g., corrupted file)
            print(f"Error loading image {img_path}: {e}. Returning dummy data.")
            # Return a dummy black image tensor if loading fails
            image_tensor = torch.zeros(3, self.image_size[0], self.image_size[1], dtype=torch.float32)

        return image_tensor, labels_tensor

# --- FIX FOR PROBLEM 5: Add get_class_weights function ---
def get_class_weights(csv_file, disease_labels_list, dataset_type='nih'):
    """
    Calculates class weights for multi-label classification based on inverse frequency.
    Weights are calculated for the positive class of each disease.
    Args:
        csv_file (str): Path to the training CSV file.
        disease_labels_list (list): List of disease names.
        dataset_type (str): 'nih' or 'chexpert' to determine CSV parsing logic.
    Returns:
        torch.Tensor: A tensor of class weights.
    """
    df = pd.read_csv(csv_file)
    num_classes = len(disease_labels_list)

    positive_counts = np.zeros(num_classes)
    total_samples = len(df)

    if dataset_type == 'nih':
        if 'Finding Labels' in df.columns:
            for _, row in df.iterrows():
                try:
                    current_finding_labels = ast.literal_eval(row['Finding Labels'])
                except (ValueError, SyntaxError):
                    current_finding_labels = []

                for i, disease in enumerate(disease_labels_list):
                    if disease in current_finding_labels:
                        positive_counts[i] += 1
        else:
            print("Warning: 'Finding Labels' column not found for NIH dataset_type. Cannot calculate weights.")
            return torch.ones(num_classes, dtype=torch.float32) # Return unweighted if column missing
    elif dataset_type == 'chexpert':
        for i, disease in enumerate(disease_labels_list):
            if disease in df.columns:
                # For CheXpert, count 1.0 (positive) as positive samples for weighting
                positive_counts[i] = df[disease][df[disease] == 1.0].count()
            else:
                print(f"Warning: Disease label '{disease}' not found as a column in CheXpert CSV. Skipping for weights.")
    else:
        print(f"Warning: Unknown dataset_type '{dataset_type}'. Cannot calculate specific weights. Returning unweighted.")
        return torch.ones(num_classes, dtype=torch.float32)


    # Calculate inverse frequency weights
    # A common formula: N_total / (2 * N_k_positive)
    weights = torch.ones(num_classes, dtype=torch.float32)
    for i in range(num_classes):
        if positive_counts[i] > 0:
            weights[i] = total_samples / (2.0 * positive_counts[i])
        else:
            # If a class has no positive samples, assign a default weight (e.g., 1.0)
            # This means it won't contribute to loss scaling if never present.
            weights[i] = 1.0

    # print(f"Calculated class weights: {weights.tolist()}") # Debug print, convert to list for cleaner output
    return weights
# --- END FIX FOR PROBLEM 5 ---