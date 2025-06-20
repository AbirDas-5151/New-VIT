#data_processing/data_loader.py

from torch.utils.data import DataLoader
from .datasets import NIHChestXrayDataset, CheXpertDataset
from .augmentations import get_transforms, TwoViewsTransform

def get_data_loaders(
    dataset_name,
    train_csv,
    val_csv,
    train_image_dir, # This will be the specific training image directory
    val_image_dir,   # This will be the specific validation image directory
    batch_size=32,
    num_workers=4,
    image_size=224,
    use_rand_augment=False,
    rand_augment_n=2,
    rand_augment_m=9,
    label_smoothing_epsilon=0.0,
    chexpert_uncertainty_mode='ignore',
    self_supervised=False,
    nih_disease_labels=None,
    chexpert_disease_labels_subset=None,
    num_classes=14 # Added num_classes to pass to dataset constructor
):
    # Ensure image_size is a tuple for consistency with dataset constructors
    if isinstance(image_size, int):
        image_size_tuple = (image_size, image_size)
    else:
        image_size_tuple = image_size

    train_transform_strong = get_transforms(image_size=image_size_tuple, is_train=True,
                                            use_rand_augment=use_rand_augment,
                                            rand_augment_n=rand_augment_n,
                                            rand_augment_m=rand_augment_m)
    train_transform_weak = get_transforms(image_size=image_size_tuple, is_train=True, use_rand_augment=False)
    val_test_transform = get_transforms(image_size=image_size_tuple, is_train=False)

    if self_supervised:
        train_transform = TwoViewsTransform(train_transform_strong, train_transform_strong)
    else:
        train_transform = train_transform_strong

    if dataset_name.lower() == 'nih':
        train_dataset = NIHChestXrayDataset(
            csv_file=train_csv,
            img_dir=train_image_dir, # Explicitly pass the training image directory
            image_size=image_size_tuple,
            transform=train_transform,
            label_smoothing_epsilon=0.0 if self_supervised else label_smoothing_epsilon,
            disease_labels=nih_disease_labels,
            num_classes=num_classes # Pass num_classes
        )
        
        val_dataset = None
        if not self_supervised and val_csv is not None and val_image_dir is not None:
            val_dataset = NIHChestXrayDataset(
                csv_file=val_csv,
                img_dir=val_image_dir, # Explicitly pass the validation image directory
                image_size=image_size_tuple,
                transform=val_test_transform,
                label_smoothing_epsilon=0.0, # No smoothing for validation
                disease_labels=nih_disease_labels,
                num_classes=num_classes # Pass num_classes
            )
        test_dataset = val_dataset if val_dataset is not None else train_dataset

    elif dataset_name.lower() == 'chexpert':
        train_dataset = CheXpertDataset(
            csv_file=train_csv,
            img_dir=train_image_dir, # Explicitly pass the training image directory
            image_size=image_size_tuple,
            transform=train_transform,
            uncertainty_mode=chexpert_uncertainty_mode,
            label_smoothing_epsilon=0.0 if self_supervised else label_smoothing_epsilon,
            disease_labels_subset=chexpert_disease_labels_subset,
            num_classes=num_classes # Pass num_classes
        )
        
        val_dataset = None
        if not self_supervised and val_csv is not None and val_image_dir is not None:
            val_dataset = CheXpertDataset(
                csv_file=val_csv,
                img_dir=val_image_dir, # Explicitly pass the validation image directory
                image_size=image_size_tuple,
                transform=val_test_transform,
                uncertainty_mode='to_negative', # Assuming 'to_negative' for CheXpert validation/test
                label_smoothing_epsilon=0.0, # No smoothing for validation
                disease_labels_subset=chexpert_disease_labels_subset,
                num_classes=num_classes # Pass num_classes
            )
        test_dataset = val_dataset if val_dataset is not None else train_dataset

    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True,
                              drop_last=self_supervised)

    val_loader = None if val_dataset is None else DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    test_loader = None if test_dataset is None else DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )

    return train_loader, val_loader, test_loader, train_dataset.disease_labels