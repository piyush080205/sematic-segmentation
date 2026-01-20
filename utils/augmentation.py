"""
Data augmentation utilities for semantic segmentation
"""

import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np


def get_train_transforms(config):
    """
    Get training data augmentation pipeline
    """
    transforms = [
        A.Resize(
            height=config['dataset']['image_size'][0],
            width=config['dataset']['image_size'][1]
        ),
    ]

    # Add augmentations based on config
    aug_config = config.get('augmentation', {})

    if aug_config.get('horizontal_flip', 0) > 0:
        transforms.append(A.HorizontalFlip(p=aug_config['horizontal_flip']))

    if aug_config.get('vertical_flip', 0) > 0:
        transforms.append(A.VerticalFlip(p=aug_config['vertical_flip']))

    if aug_config.get('rotation', 0) > 0:
        transforms.append(A.Rotate(limit=aug_config['rotation'], p=0.5))

    if aug_config.get('brightness', 0) > 0 or aug_config.get('contrast', 0) > 0:
        transforms.append(
            A.RandomBrightnessContrast(
                brightness_limit=aug_config.get('brightness', 0.2),
                contrast_limit=aug_config.get('contrast', 0.2),
                p=0.5
            )
        )

    # Additional useful augmentations
    transforms.extend([
        A.GaussianBlur(blur_limit=3, p=0.2),
        A.GaussNoise(var_limit=(10.0, 50.0), p=0.2),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])

    transforms.append(ToTensorV2())

    return A.Compose(transforms)


def get_val_transforms(config):
    """
    Get validation/test data augmentation pipeline
    """
    transforms = [
        A.Resize(
            height=config['dataset']['image_size'][0],
            width=config['dataset']['image_size'][1]
        ),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
        ToTensorV2()
    ]

    return A.Compose(transforms)


def get_strong_augmentations(config):
    """
    Get strong augmentation pipeline for challenging datasets
    """
    transforms = [
        A.Resize(
            height=config['dataset']['image_size'][0],
            width=config['dataset']['image_size'][1]
        ),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.2),
        A.Rotate(limit=30, p=0.5),
        A.RandomBrightnessContrast(
            brightness_limit=0.3,
            contrast_limit=0.3,
            p=0.5
        ),
        A.HueSaturationValue(
            hue_shift_limit=20,
            sat_shift_limit=30,
            val_shift_limit=20,
            p=0.3
        ),
        A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
        A.GaussianBlur(blur_limit=3, p=0.2),
        A.ElasticTransform(
            alpha=1,
            sigma=50,
            alpha_affine=50,
            p=0.2
        ),
        A.GridDistortion(p=0.2),
        A.OpticalDistortion(distort_limit=0.1, shift_limit=0.1, p=0.2),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
        ToTensorV2()
    ]

    return A.Compose(transforms)


def get_test_time_augmentation(config):
    """
    Get test-time augmentation pipeline
    """
    test_transforms = get_val_transforms(config)

    # Create multiple augmented versions
    tta_transforms = [
        A.Compose([
            A.Resize(
                height=config['dataset']['image_size'][0],
                width=config['dataset']['image_size'][1]
            ),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
            ToTensorV2()
        ]),
        A.Compose([
            A.Resize(
                height=config['dataset']['image_size'][0],
                width=config['dataset']['image_size'][1]
            ),
            A.HorizontalFlip(p=1.0),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
            ToTensorV2()
        ]),
        A.Compose([
            A.Resize(
                height=config['dataset']['image_size'][0],
                width=config['dataset']['image_size'][1]
            ),
            A.VerticalFlip(p=1.0),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
            ToTensorV2()
        ]),
    ]

    return tta_transforms
