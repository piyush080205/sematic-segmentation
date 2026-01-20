"""
Evaluation metrics for semantic segmentation
"""

import torch
import torch.nn as nn
import numpy as np


class IoU(nn.Module):
    """
    Intersection over Union (IoU) metric
    """

    def __init__(self, num_classes, eps=1e-7):
        super(IoU, self).__init__()
        self.num_classes = num_classes
        self.eps = eps

    def forward(self, predictions, targets):
        # Handle different prediction formats
        if predictions.shape[1] > 1:  # Multi-class
            predictions = torch.argmax(predictions, dim=1).float()
        else:  # Binary
            predictions = (predictions > 0.5).float().squeeze()

        # Ensure targets are in the right format
        if targets.dim() > 1 and targets.shape[1] == 1:
            targets = targets.squeeze()

        iou_scores = []

        for class_id in range(self.num_classes):
            pred_class = (predictions == class_id)
            target_class = (targets == class_id)

            intersection = (pred_class & target_class).sum().float()
            union = (pred_class | target_class).sum().float()

            iou = (intersection + self.eps) / (union + self.eps)
            iou_scores.append(iou)

        return torch.mean(torch.stack(iou_scores))


class DiceCoefficient(nn.Module):
    """
    Dice Coefficient metric
    """

    def __init__(self, num_classes, eps=1e-7):
        super(DiceCoefficient, self).__init__()
        self.num_classes = num_classes
        self.eps = eps

    def forward(self, predictions, targets):
        # Handle different prediction formats
        if predictions.shape[1] > 1:  # Multi-class
            predictions = torch.argmax(predictions, dim=1).float()
        else:  # Binary
            predictions = (predictions > 0.5).float().squeeze()

        # Ensure targets are in the right format
        if targets.dim() > 1 and targets.shape[1] == 1:
            targets = targets.squeeze()

        dice_scores = []

        for class_id in range(self.num_classes):
            pred_class = (predictions == class_id)
            target_class = (targets == class_id)

            intersection = (pred_class & target_class).sum().float()
            total = pred_class.sum().float() + target_class.sum().float()

            dice = (2 * intersection + self.eps) / (total + self.eps)
            dice_scores.append(dice)

        return torch.mean(torch.stack(dice_scores))


class PixelAccuracy(nn.Module):
    """
    Pixel Accuracy metric
    """

    def __init__(self):
        super(PixelAccuracy, self).__init__()

    def forward(self, predictions, targets):
        # Handle different prediction formats
        if predictions.shape[1] > 1:  # Multi-class
            predictions = torch.argmax(predictions, dim=1)
        else:  # Binary
            predictions = (predictions > 0.5).float().squeeze()

        # Ensure targets are in the right format
        if targets.dim() > 1 and targets.shape[1] == 1:
            targets = targets.squeeze()

        correct = (predictions == targets).sum().float()
        total = targets.numel()

        return correct / total


class DiceLoss(nn.Module):
    """
    Dice Loss for semantic segmentation
    """

    def __init__(self, num_classes, eps=1e-7):
        super(DiceLoss, self).__init__()
        self.num_classes = num_classes
        self.eps = eps

    def forward(self, predictions, targets):
        # Handle different target formats
        if targets.dim() == 3:  # (H, W) format
            targets = targets.unsqueeze(1)  # Add channel dimension

        # One-hot encode targets for multi-class
        if self.num_classes > 1:
            targets_one_hot = torch.zeros_like(predictions)
            for class_id in range(self.num_classes):
                targets_one_hot[:, class_id] = (
                    targets[:, 0] == class_id).float()
            targets = targets_one_hot

        # Apply softmax for multi-class, sigmoid for binary
        if self.num_classes > 1:
            predictions = torch.softmax(predictions, dim=1)
        else:
            predictions = torch.sigmoid(predictions)

        # Calculate Dice loss
        intersection = (predictions * targets).sum(dim=(2, 3))
        total = predictions.sum(dim=(2, 3)) + targets.sum(dim=(2, 3))

        dice = (2 * intersection + self.eps) / (total + self.eps)
        dice_loss = 1 - dice.mean()

        return dice_loss


class CombinedLoss(nn.Module):
    """
    Combined Dice and Cross-Entropy Loss
    """

    def __init__(self, num_classes, dice_weight=0.5, ce_weight=0.5):
        super(CombinedLoss, self).__init__()
        self.dice_loss = DiceLoss(num_classes)
        self.ce_loss = nn.CrossEntropyLoss()
        self.dice_weight = dice_weight
        self.ce_weight = ce_weight

    def forward(self, predictions, targets):
        # Handle target format for CrossEntropyLoss
        if targets.dim() == 4 and targets.shape[1] == 1:
            targets_ce = targets.squeeze(1).long()
        else:
            targets_ce = targets.long()

        dice = self.dice_loss(predictions, targets)
        ce = self.ce_loss(predictions, targets_ce)

        return self.dice_weight * dice + self.ce_weight * ce
