import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
import random
import math
import numpy as np


class BalancedSegmentationDataset(Dataset):
    def __init__(self, num_samples=1000, image_size=(256, 256), num_classes=5,
                 augment=False, seed=None):
        self.num_samples = num_samples
        self.image_size = image_size
        self.num_classes = num_classes
        self.augment = augment

        if seed is not None:
            random.seed(seed)
            torch.manual_seed(seed)
            np.random.seed(seed)

    def _generate_circular_region(self, mask, class_id, min_radius=None, max_radius=None):
        H, W = self.image_size
        if min_radius is None:
            min_radius = max(H, W) // (self.num_classes * 3)
        if max_radius is None:
            max_radius = max(H, W) // (self.num_classes * 2)

        center_x = random.randint(max_radius, W - max_radius)
        center_y = random.randint(max_radius, H - max_radius)
        radius = random.randint(min_radius, max_radius)

        y_coords, x_coords = torch.meshgrid(
            torch.arange(H, dtype=torch.float32),
            torch.arange(W, dtype=torch.float32),
            indexing='ij'
        )

        distance = torch.sqrt((x_coords - center_x) **
                              2 + (y_coords - center_y)**2)
        circle_mask = distance <= radius

        # Add noisy boundary
        if random.random() < 0.3:
            noise = torch.randn_like(distance) * 2
            noisy_distance = distance + noise
            circle_mask = noisy_distance <= radius

        mask[circle_mask] = class_id
        return mask

    def _generate_rectangular_region(self, mask, class_id):
        H, W = self.image_size
        min_size = max(H, W) // (self.num_classes * 4)
        max_size = max(H, W) // (self.num_classes * 2)

        width = random.randint(min_size, max_size)
        height = random.randint(min_size, max_size)

        x_start = random.randint(0, max(0, W - width))
        y_start = random.randint(0, max(0, H - height))

        mask[y_start:y_start+height, x_start:x_start+width] = class_id
        return mask

    def _add_irregular_boundaries(self, mask, class_id):
        H, W = self.image_size
        class_mask = (mask == class_id)

        if not class_mask.any():
            return mask

        # Apply morphological operations for irregular boundaries
        kernel_size = 3
        kernel = torch.ones(kernel_size, kernel_size)

        # Erosion and dilation for boundary variation
        if random.random() < 0.5:
            eroded = F.conv2d(class_mask.float().unsqueeze(0).unsqueeze(0),
                              kernel.unsqueeze(0).unsqueeze(0), padding=1)
            eroded = (eroded > 0).squeeze()
            mask[eroded] = class_id

        if random.random() < 0.5:
            dilated = F.conv2d(class_mask.float().unsqueeze(0).unsqueeze(0),
                               kernel.unsqueeze(0).unsqueeze(0), padding=1)
            dilated = (dilated > kernel_size*kernel_size//2).squeeze()
            mask[dilated] = class_id

        return mask

    def _generate_balanced_mask(self):
        H, W = self.image_size
        mask = torch.zeros(H, W, dtype=torch.long)

        # Generate regions for each class
        for class_id in range(self.num_classes):
            # Always generate one large circular region per class
            mask = self._generate_circular_region(mask, class_id)

            # Optional additional regions
            if random.random() < 0.6:
                mask = self._generate_rectangular_region(mask, class_id)

            if random.random() < 0.4:
                mask = self._add_irregular_boundaries(mask, class_id)

        # Ensure balance by redistributing pixels if needed
        class_counts = torch.bincount(
            mask.flatten(), minlength=self.num_classes)
        target_pixels = (H * W) // self.num_classes

        for class_id in range(self.num_classes):
            current_count = class_counts[class_id]
            if current_count < target_pixels // 2:
                # Add more pixels to underrepresented classes
                attempts = 0
                while class_counts[class_id] < target_pixels and attempts < 10:
                    if random.random() < 0.7:
                        mask = self._generate_circular_region(mask, class_id,
                                                              min_radius=5, max_radius=15)
                    else:
                        mask = self._generate_rectangular_region(
                            mask, class_id)
                    class_counts = torch.bincount(
                        mask.flatten(), minlength=self.num_classes)
                    attempts += 1

        return mask

    def _apply_augmentations(self, image, mask):
        if self.augment:
            # Horizontal flip
            if random.random() < 0.5:
                image = torch.flip(image, dims=[2])
                mask = torch.flip(mask, dims=[1])

            # Brightness jitter
            if random.random() < 0.5:
                brightness_factor = random.uniform(0.8, 1.2)
                image = (image * brightness_factor).clamp(0.0, 1.0)

            # Random noise
            if random.random() < 0.3:
                noise = torch.randn_like(image) * 0.02
                image = (image + noise).clamp(0.0, 1.0)

        return image, mask

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # Generate synthetic RGB image
        image = torch.rand(3, *self.image_size, dtype=torch.float32)

        # Generate balanced segmentation mask
        mask = self._generate_balanced_mask()

        # Apply augmentations if enabled
        image, mask = self._apply_augmentations(image, mask)

        return image, mask
