import random
from torchvision import transforms

class RandAugment:
    def __init__(self, n, m):
        self.n = n  # Number of augmentations to apply
        self.m = m  # Magnitude of augmentations (not used here directly)
        # A basic list of augmentations; you can expand this
        self.augment_list = [
            transforms.ColorJitter(0.4, 0.4, 0.4, 0.1),
            transforms.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            transforms.RandomPerspective(distortion_scale=0.5, p=0.5),
            transforms.RandomRotation(15),
            transforms.RandomVerticalFlip(),
            transforms.RandomHorizontalFlip(),
        ]
        if not self.augment_list:
            print("Warning: RandAugment augment_list is empty. It will act as identity.")

    def __call__(self, img):
        ops = random.choices(self.augment_list, k=self.n)
        for op in ops:
            img = op(img)
        return img

def get_transforms(image_size=224, is_train=True, use_rand_augment=False, rand_augment_n=2, rand_augment_m=9):
    mean = [0.485, 0.456, 0.406]  # ImageNet mean
    std = [0.229, 0.224, 0.225]   # ImageNet std

    if isinstance(image_size, int):
        image_size = (image_size, image_size)

    if is_train:
        transform_list = [
            transforms.RandomResizedCrop(image_size, scale=(0.2, 1.0)), # Common for SSL
            transforms.RandomHorizontalFlip(),
        ]
        if use_rand_augment:
            transform_list.append(RandAugment(rand_augment_n, rand_augment_m))
        
        transform_list.extend([
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ])
        return transforms.Compose(transform_list)
    else: # Validation/Test
        return transforms.Compose([
            transforms.Resize(image_size), # Or Resize then CenterCrop
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ])

class TwoViewsTransform:
    """Applies two different augmentation pipelines to the same image."""
    def __init__(self, transform1, transform2=None):
        self.transform1 = transform1
        self.transform2 = transform2 if transform2 else transform1

    def __call__(self, img):
        return self.transform1(img), self.transform2(img)