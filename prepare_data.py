#!/usr/bin/env python3
"""
Data preparation script for semantic segmentation
"""

from utils.dataset import create_dummy_dataset, get_dataset_info
import os
import sys
sys.path.append('.')


def main():
    """Prepare dummy dataset for testing"""
    data_dir = "data"

    print("Preparing dataset...")

    # Create dummy dataset
    create_dummy_dataset(data_dir, num_samples=50,
                         image_size=(256, 256), num_classes=5)

    # Get dataset info
    info = get_dataset_info(data_dir)
    if info:
        print(f"Dataset created successfully:")
        print(f"- Samples: {info['num_samples']}")
        print(f"- Image size: {info['image_size']}")
        print(f"- Classes: {info['num_classes']}")
    else:
        print("Failed to create dataset")
        return False

    return True


if __name__ == "__main__":
    success = main()
    if success:
        print("Data preparation completed!")
    else:
        print("Data preparation failed!")
