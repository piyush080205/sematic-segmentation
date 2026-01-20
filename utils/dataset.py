"""
Dataset class for semantic segmentation
"""

import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np
import cv2
from sklearn.model_selection import train_test_split


class SegmentationDataset(Dataset):
    """
    Custom dataset for semantic segmentation
    """

    def __init__(self, data_dir, split='train', transform=None):
        self.data_dir = data_dir
        self.split = split
        self.transform = transform

        # Get image and mask paths
        self.image_dir = os.path.join(data_dir, 'processed', 'images')
        self.mask_dir = os.path.join(data_dir, 'processed', 'masks')

        # Get all image files
        self.image_files = [f for f in os.listdir(self.image_dir)
                            if f.endswith(('.jpg', '.jpeg', '.png', '.bmp'))]

        # Split data
        train_files, temp_files = train_test_split(
            self.image_files, test_size=0.2, random_state=42
        )
        val_files, test_files = train_test_split(
            temp_files, test_size=0.5, random_state=42
        )

        if split == 'train':
            self.image_files = train_files
        elif split == 'val':
            self.image_files = val_files
        elif split == 'test':
            self.image_files = test_files

        print(f"Loaded {len(self.image_files)} images for {split} split")

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        # Load image
        image_path = os.path.join(self.image_dir, self.image_files[idx])
        image = Image.open(image_path).convert('RGB')

        # Load corresponding mask
        mask_name = self.image_files[idx].replace('.jpg', '_mask.png').replace(
            '.jpeg', '_mask.png').replace('.png', '_mask.png')
        mask_path = os.path.join(self.mask_dir, mask_name)

        if os.path.exists(mask_path):
            mask = Image.open(mask_path).convert('L')
        else:
            # Create dummy mask if mask doesn't exist
            mask = Image.new('L', image.size, 0)

        # Convert to numpy arrays
        image = np.array(image)
        mask = np.array(mask)

        # Apply transforms
        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']

        # Convert to tensors
        image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        mask = torch.from_numpy(mask).long()

        return image, mask


def create_dummy_dataset(data_dir, num_samples=100, image_size=(512, 512), num_classes=10):
    """
    Create a dummy dataset for testing purposes
    """
    os.makedirs(os.path.join(data_dir, 'processed', 'images'), exist_ok=True)
    os.makedirs(os.path.join(data_dir, 'processed', 'masks'), exist_ok=True)

    print(f"Creating {num_samples} dummy samples...")

    for i in range(num_samples):
        # Create random image
        image = np.random.randint(0, 256, (*image_size, 3), dtype=np.uint8)

        # Create random mask
        mask = np.random.randint(0, num_classes, image_size, dtype=np.uint8)

        # Save image and mask
        Image.fromarray(image).save(
            os.path.join(data_dir, 'processed', 'images', f'image_{i:04d}.png')
        )
        Image.fromarray(mask).save(
            os.path.join(data_dir, 'processed', 'masks',
                         f'image_{i:04d}_mask.png')
        )

    print(f"Dummy dataset created in {data_dir}")


def get_dataset_info(data_dir):
    """
    Get dataset information
    """
    image_dir = os.path.join(data_dir, 'processed', 'images')
    mask_dir = os.path.join(data_dir, 'processed', 'masks')

    if not os.path.exists(image_dir) or not os.path.exists(mask_dir):
        return None

    image_files = [f for f in os.listdir(image_dir)
                   if f.endswith(('.jpg', '.jpeg', '.png', '.bmp'))]

    if not image_files:
        return None

    # Get image size
    sample_image = Image.open(os.path.join(image_dir, image_files[0]))
    image_size = sample_image.size

    # Get number of classes from masks
    mask_files = [f for f in os.listdir(mask_dir)
                  if f.endswith('_mask.png')]

    if mask_files:
        sample_mask = Image.open(os.path.join(mask_dir, mask_files[0]))
        mask_array = np.array(sample_mask)
        num_classes = len(np.unique(mask_array))
    else:
        num_classes = 0

    info = {
        'num_samples': len(image_files),
        'image_size': image_size,
        'num_classes': num_classes,
        'has_masks': len(mask_files) > 0
    }

    return info
