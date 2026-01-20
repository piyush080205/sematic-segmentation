"""
Visualization utilities for semantic segmentation
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import torch
import cv2
import os
from sklearn.metrics import confusion_matrix
import json


def plot_training_history(history, save_dir):
    """
    Plot training history (loss and IoU curves)
    """
    os.makedirs(save_dir, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # Loss curves
    axes[0, 0].plot(history['train_loss'], label='Train Loss', color='blue')
    axes[0, 0].plot(history['val_loss'], label='Validation Loss', color='red')
    axes[0, 0].set_title('Training and Validation Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)

    # IoU curves
    axes[0, 1].plot(history['train_iou'], label='Train IoU', color='blue')
    axes[0, 1].plot(history['val_iou'], label='Validation IoU', color='red')
    axes[0, 1].set_title('Training and Validation IoU')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('IoU')
    axes[0, 1].legend()
    axes[0, 1].grid(True)

    # Combined plot
    axes[1, 0].plot(history['train_loss'], label='Train Loss',
                    color='blue', alpha=0.7)
    axes[1, 0].plot(history['val_loss'], label='Val Loss',
                    color='red', alpha=0.7)
    axes[1, 0].set_title('Loss Progression')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Loss')
    axes[1, 0].legend()
    axes[1, 0].grid(True)

    # Learning rate (if available)
    if 'lr' in history:
        axes[1, 1].plot(history['lr'], label='Learning Rate', color='green')
        axes[1, 1].set_title('Learning Rate Schedule')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Learning Rate')
        axes[1, 1].legend()
        axes[1, 1].grid(True)
    else:
        axes[1, 1].axis('off')

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'training_history.png'),
                dpi=300, bbox_inches='tight')
    plt.close()


def visualize_predictions(images, targets, predictions, save_dir, filename_prefix="predictions", num_samples=None):
    """
    Visualize model predictions alongside ground truth
    """
    os.makedirs(save_dir, exist_ok=True)

    if num_samples is None:
        num_samples = len(images)
    else:
        num_samples = min(num_samples, len(images))

    # Denormalize images
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    fig, axes = plt.subplots(num_samples, 3, figsize=(15, 5 * num_samples))

    if num_samples == 1:
        axes = axes.reshape(1, -1)

    for i in range(num_samples):
        # Denormalize image
        img = images[i].transpose(1, 2, 0)
        img = img * std + mean
        img = np.clip(img, 0, 1)

        # Display original image
        axes[i, 0].imshow(img)
        axes[i, 0].set_title(f'Original Image {i+1}')
        axes[i, 0].axis('off')

        # Display ground truth
        axes[i, 1].imshow(targets[i], cmap='tab20')
        axes[i, 1].set_title(f'Ground Truth {i+1}')
        axes[i, 1].axis('off')

        # Display prediction
        axes[i, 2].imshow(predictions[i], cmap='tab20')
        axes[i, 2].set_title(f'Prediction {i+1}')
        axes[i, 2].axis('off')

    plt.tight_layout()
    plt.savefig(os.path.join(
        save_dir, f'{filename_prefix}.png'), dpi=300, bbox_inches='tight')
    plt.close()


def plot_confusion_matrix(predictions, targets, num_classes, save_dir):
    """
    Plot confusion matrix
    """
    os.makedirs(save_dir, exist_ok=True)

    # Flatten arrays
    pred_flat = np.array(predictions).flatten()
    target_flat = np.array(targets).flatten()

    # Calculate confusion matrix
    cm = confusion_matrix(target_flat, pred_flat, labels=range(num_classes))

    # Normalize confusion matrix
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    # Raw counts
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0])
    axes[0].set_title('Confusion Matrix (Raw Counts)')
    axes[0].set_xlabel('Predicted')
    axes[0].set_ylabel('Actual')

    # Normalized
    sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues', ax=axes[1])
    axes[1].set_title('Confusion Matrix (Normalized)')
    axes[1].set_xlabel('Predicted')
    axes[1].set_ylabel('Actual')

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'confusion_matrix.png'),
                dpi=300, bbox_inches='tight')
    plt.close()


def plot_class_distribution(targets, num_classes, save_dir):
    """
    Plot class distribution
    """
    os.makedirs(save_dir, exist_ok=True)

    # Count pixels per class
    class_counts = []
    for i in range(num_classes):
        count = np.sum(np.array(targets) == i)
        class_counts.append(count)

    # Plot
    plt.figure(figsize=(10, 6))
    bars = plt.bar(range(num_classes), class_counts)
    plt.title('Class Distribution (Pixel Count)')
    plt.xlabel('Class')
    plt.ylabel('Number of Pixels')
    plt.xticks(range(num_classes))

    # Add value labels on bars
    for bar, count in zip(bars, class_counts):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(class_counts)*0.01,
                 f'{count:,}', ha='center', va='bottom')

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'class_distribution.png'),
                dpi=300, bbox_inches='tight')
    plt.close()


def create_results_report(metrics, config, save_dir):
    """
    Create a comprehensive results report
    """
    os.makedirs(save_dir, exist_ok=True)

    # Create report content
    report = []
    report.append("# Semantic Segmentation Hackathon Results Report")
    report.append("=" * 50)
    report.append("")

    # Configuration summary
    report.append("## Configuration")
    report.append(f"- Model Architecture: {config['model']['architecture']}")
    report.append(f"- Encoder: {config['model']['encoder']}")
    report.append(f"- Number of Classes: {config['dataset']['num_classes']}")
    report.append(f"- Image Size: {config['dataset']['image_size']}")
    report.append(f"- Batch Size: {config['training']['batch_size']}")
    report.append(f"- Learning Rate: {config['training']['learning_rate']}")
    report.append(f"- Epochs: {config['training']['epochs']}")
    report.append("")

    # Results
    report.append("## Performance Metrics")
    report.append(f"- Mean IoU: {metrics['mean_iou']:.4f}")
    report.append(f"- Mean Dice Coefficient: {metrics['mean_dice']:.4f}")
    report.append(
        f"- Mean Pixel Accuracy: {metrics['mean_pixel_accuracy']:.4f}")
    report.append(f"- Failure Rate: {metrics['failure_rate']*100:.2f}%")
    report.append(f"- Total Test Samples: {metrics['total_samples']}")
    report.append("")

    # Per-class IoU
    report.append("## Per-Class IoU")
    for i, iou in enumerate(metrics['per_class_iou']):
        report.append(f"- Class {i}: {iou:.4f}")
    report.append("")

    # Save report
    with open(os.path.join(save_dir, 'results_report.md'), 'w') as f:
        f.write('\n'.join(report))

    # Save metrics as JSON
    with open(os.path.join(save_dir, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)


def overlay_segmentation(image, mask, alpha=0.5):
    """
    Overlay segmentation mask on original image
    """
    # Create colored mask
    colored_mask = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)

    # Define colors for different classes
    colors = [
        [255, 0, 0],    # Red
        [0, 255, 0],    # Green
        [0, 0, 255],    # Blue
        [255, 255, 0],  # Yellow
        [255, 0, 255],  # Magenta
        [0, 255, 255],  # Cyan
        [128, 0, 128],  # Purple
        [255, 165, 0],  # Orange
        [0, 128, 128],  # Teal
        [128, 128, 0],  # Olive
    ]

    for class_id in np.unique(mask):
        if class_id < len(colors):
            colored_mask[mask == class_id] = colors[class_id]

    # Overlay mask on image
    overlay = cv2.addWeighted(image, 1-alpha, colored_mask, alpha, 0)

    return overlay
