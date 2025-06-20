import random
from torchvision import transforms
from PIL import Image, ImageOps, ImageFilter
import numpy as np

# Helper function to map magnitude 'm' (0-10 or 0-30) to actual operation parameters
def _get_magnitude_param(magnitude, param_range, max_magnitude=10.0):
    """Maps a magnitude (0 to max_magnitude) to a value within a specified parameter range."""
    min_param, max_param = param_range
    # Linearly interpolate between min_param and max_param based on magnitude
    scaled_magnitude = magnitude / max_magnitude
    return min_param + scaled_magnitude * (max_param - min_param)

# --- FIX FOR PROBLEM 4: Fully implement RandAugment ---
class RandAugment:
    def __init__(self, n, m, max_magnitude_val=10.0):
        self.n = n  # Number of augmentations to apply
        self.m = m  # Magnitude of augmentations (0 to max_magnitude_val, typically 9 or 10)
        self.max_magnitude_val = max_magnitude_val # Max value for 'm' to scale parameters

        # List of augmentation functions. Each function takes 'img' and 'magnitude_val'.
        # The 'magnitude_val' is used to determine the strength of the transform.
        self.augment_ops = [
            # Geometric / Affine
            (lambda img, mag_val: transforms.RandomAffine(
                degrees=_get_magnitude_param(mag_val, (0, 30), self.max_magnitude_val),
                translate=(_get_magnitude_param(mag_val, (0.0, 0.1), self.max_magnitude_val),
                           _get_magnitude_param(mag_val, (0.0, 0.1), self.max_magnitude_val)),
                scale=(1 - _get_magnitude_param(mag_val, (0.0, 0.2), self.max_magnitude_val),
                       1 + _get_magnitude_param(mag_val, (0.0, 0.2), self.max_magnitude_val)),
                shear=_get_magnitude_param(mag_val, (0, 10), self.max_magnitude_val)
            )(img)),
            (lambda img, mag_val: transforms.RandomRotation(
                _get_magnitude_param(mag_val, (0, 30), self.max_magnitude_val)
            )(img)),
            (lambda img, mag_val: transforms.RandomPerspective(
                distortion_scale=_get_magnitude_param(mag_val, (0.1, 0.5), self.max_magnitude_val),
                p=1.0 # Applied if this op is chosen
            )(img)),

            # Color Augmentations
            (lambda img, mag_val: transforms.ColorJitter(
                brightness=_get_magnitude_param(mag_val, (0.6, 1.4), self.max_magnitude_val),
                contrast=_get_magnitude_param(mag_val, (0.6, 1.4), self.max_magnitude_val),
                saturation=_get_magnitude_param(mag_val, (0.6, 1.4), self.max_magnitude_val),
                hue=_get_magnitude_param(mag_val, (-0.05, 0.05), self.max_magnitude_val)
            )(img)),
            (lambda img, mag_val: ImageOps.autocontrast(img)), # No magnitude
            (lambda img, mag_val: ImageOps.equalize(img)),     # No magnitude

            # PIL ImageOps that map to magnitude (threshold from 0-256 for images)
            # Solarize: threshold is inverted, lower mag means higher threshold (less effect)
            (lambda img, mag_val: ImageOps.solarize(img, threshold=_get_magnitude_param(mag_val, (256, 0), self.max_magnitude_val))),
            # Posterize: bits 8 (no change) down to 1 (max posterize)
            (lambda img, mag_val: ImageOps.posterize(img, bits=int(_get_magnitude_param(mag_val, (8, 4), self.max_magnitude_val)))),
            # Grayscale (no magnitude)
            (lambda img, mag_val: transforms.Grayscale(num_output_channels=3)(img)),

            # GaussianBlur: kernel_size must be odd, sigma is the strength
            (lambda img, mag_val: transforms.GaussianBlur(
                kernel_size=int(_get_magnitude_param(mag_val, (3, 7), self.max_magnitude_val) // 2 * 2 + 1),
                sigma=_get_magnitude_param(mag_val, (0.1, 2.0), self.max_magnitude_val)
            )(img) if hasattr(transforms, 'GaussianBlur') else img),

            # Simple Flips (no magnitude, apply if chosen)
            (lambda img, mag_val: transforms.RandomHorizontalFlip(p=1.0)(img)),
            (lambda img, mag_val: transforms.RandomVerticalFlip(p=1.0)(img)),
        ]

        if not self.augment_ops:
            print("Warning: RandAugment augment_ops is empty. It will act as identity.")

    def __call__(self, img):
        # Select n unique operations if n < len(augment_ops), otherwise allow duplicates
        ops_to_apply = random.sample(self.augment_ops, min(self.n, len(self.augment_ops))) \
                       if self.n <= len(self.augment_ops) else random.choices(self.augment_ops, k=self.n)

        for op_func in ops_to_apply:
            # Pass the PIL Image and the magnitude to the chosen operation function
            img = op_func(img, self.m)
        return img
# --- END FIX FOR PROBLEM 4 ---

def get_transforms(image_size=224, is_train=True, use_rand_augment=False, rand_augment_n=2, rand_augment_m=9):
    mean = [0.485, 0.456, 0.406]  # ImageNet mean
    std = [0.229, 0.224, 0.225]   # ImageNet std

    if isinstance(image_size, int):
        image_size = (image_size, image_size)

    if is_train:
        transform_list = [
            transforms.RandomResizedCrop(image_size, scale=(0.2, 1.0)), # Common for SSL or general train
            transforms.RandomHorizontalFlip(),
        ]
        if use_rand_augment:
            # Instantiate RandAugment with parameters from config
            transform_list.append(RandAugment(rand_augment_n, rand_augment_m))
        
        transform_list.extend([
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ])
        return transforms.Compose(transform_list)
    else: # Validation/Test
        return transforms.Compose([
            transforms.Resize(image_size), # Ensures image is at least size for CenterCrop
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ])

class TwoViewsTransform:
    """Applies two different augmentation pipelines to the same image."""
    def __init__(self, transform1, transform2=None):
        self.transform1 = transform1
        self.transform2 = transform2 if transform2 else transform1 # If transform2 is None, use transform1 for both

    def __call__(self, img):
        # Apply transform1 to get the first view, transform2 to get the second view
        return self.transform1(img), self.transform2(img)