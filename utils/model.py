"""
Model definitions and utilities for semantic segmentation
"""

import torch
import torch.nn as nn
import segmentation_models_pytorch as smp


def get_model(config):
    """
    Initialize model based on configuration

    Args:
        config (dict): Configuration dictionary

    Returns:
        torch.nn.Module: Initialized model
    """
    architecture = config['model']['architecture']
    encoder = config['model']['encoder']
    num_classes = config['dataset']['num_classes']
    pretrained = config['model']['pretrained']
    activation = config['model']['activation']

    if architecture == 'unet':
        model = smp.Unet(
            encoder_name=encoder,
            encoder_weights='imagenet' if pretrained else None,
            in_channels=3,
            classes=num_classes,
            activation=activation
        )
    elif architecture == 'deeplabv3':
        model = smp.DeepLabV3(
            encoder_name=encoder,
            encoder_weights='imagenet' if pretrained else None,
            in_channels=3,
            classes=num_classes,
            activation=activation
        )
    elif architecture == 'fpn':
        model = smp.FPN(
            encoder_name=encoder,
            encoder_weights='imagenet' if pretrained else None,
            in_channels=3,
            classes=num_classes,
            activation=activation
        )
    elif architecture == 'pspnet':
        model = smp.PSPNet(
            encoder_name=encoder,
            encoder_weights='imagenet' if pretrained else None,
            in_channels=3,
            classes=num_classes,
            activation=activation
        )
    else:
        raise ValueError(f"Unsupported architecture: {architecture}")

    return model


def count_parameters(model):
    """Count model parameters"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_model_info(model):
    """Get model information"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel()
                           for p in model.parameters() if p.requires_grad)

    info = {
        'total_parameters': total_params,
        'trainable_parameters': trainable_params,
        'non_trainable_parameters': total_params - trainable_params
    }

    return info
