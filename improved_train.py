#!/usr/bin/env python3
"""
Duality AI Offroad Segmentation Challenge - Optimized Training Script
Target: IoU 0.80+ for competition winning submission

Key strategies for this 10-class off-road dataset:
1. Proper class mapping (100, 200, ..., 10000 → 0-9)
2. Handle extreme class imbalance (Landscape/Sky dominate)
3. Multi-scale training for varied object sizes
4. Strong augmentation for desert environment
"""
import os
import random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from tqdm import tqdm
import matplotlib.pyplot as plt
import torchvision.transforms as T
import torchvision.transforms.functional as TF

# -------------------------
# Setup
# -------------------------


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


set_seed(42)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# -------------------------
# Class ID Mapping for Duality AI Dataset
# -------------------------
CLASS_MAPPING = {
    100: 0,    # Trees
    200: 1,    # Lush Bushes
    300: 2,    # Dry Grass
    500: 3,    # Dry Bushes
    550: 4,    # Ground Clutter
    600: 5,    # Flowers
    700: 6,    # Logs
    800: 7,    # Rocks
    7100: 8,   # Landscape (Ground)
    10000: 9   # Sky
}

CLASS_NAMES = [
    "Trees", "Lush Bushes", "Dry Grass", "Dry Bushes",
    "Ground Clutter", "Flowers", "Logs", "Rocks",
    "Landscape", "Sky"
]

# -------------------------
# Dataset for Duality AI Challenge
# -------------------------


class OffroadSegmentationDataset(Dataset):
    def __init__(self, root_dir, split='train', augment=False, image_size=(512, 512)):
        self.root_dir = Path(root_dir) / split
        self.image_dir = self.root_dir / 'Color_Images'
        self.mask_dir = self.root_dir / 'Segmentation'
        self.augment = augment
        self.image_size = image_size

        # Get all image files
        self.image_files = sorted(list(self.image_dir.glob('*.png'))) + \
            sorted(list(self.image_dir.glob('*.jpg')))

        print(f"\n{split.upper()} Dataset:")
        print(f"  Found {len(self.image_files)} images")
        print(f"  Image dir: {self.image_dir}")
        print(f"  Mask dir: {self.mask_dir}")

    def __len__(self):
        return len(self.image_files)

    def remap_mask(self, mask_array):
        """Convert Duality AI class IDs to sequential 0-9"""
        remapped = np.zeros_like(mask_array, dtype=np.int64)
        for old_id, new_id in CLASS_MAPPING.items():
            remapped[mask_array == old_id] = new_id
        return remapped

    def __getitem__(self, idx):
        # Load image
        img_path = self.image_files[idx]
        image = Image.open(img_path).convert('RGB')

        # Load corresponding mask
        mask_name = img_path.stem + '.png'
        mask_path = self.mask_dir / mask_name

        if not mask_path.exists():
            # Try alternative extensions
            mask_path = self.mask_dir / (img_path.stem + '.jpg')

        mask = Image.open(mask_path)

        # Convert to arrays
        image = np.array(image)
        mask = np.array(mask)

        # Handle multi-channel masks (some datasets use RGB encoding)
        if len(mask.shape) == 3:
            # Convert RGB to class ID (assuming R channel has class info)
            mask = mask[:, :, 0]

        # Remap class IDs
        mask = self.remap_mask(mask)

        # Resize
        image = Image.fromarray(image).resize(self.image_size, Image.BILINEAR)
        mask = Image.fromarray(mask.astype(np.uint8)).resize(
            self.image_size, Image.NEAREST)

        image = np.array(image)
        mask = np.array(mask)

        # Augmentation
        if self.augment:
            image, mask = self.augment_data(image, mask)

        # Convert to tensors
        image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        mask = torch.from_numpy(mask).long()

        return image, mask

    def augment_data(self, image, mask):
        """Strong augmentation for off-road scenes"""
        # Random horizontal flip
        if random.random() > 0.5:
            image = np.fliplr(image).copy()
            mask = np.fliplr(mask).copy()

        # Random brightness/contrast (desert lighting varies)
        if random.random() > 0.5:
            alpha = random.uniform(0.8, 1.2)  # Contrast
            beta = random.randint(-20, 20)     # Brightness
            image = np.clip(alpha * image + beta, 0, 255).astype(np.uint8)

        # Random rotation (small angles)
        if random.random() > 0.7:
            angle = random.uniform(-15, 15)
            image_pil = Image.fromarray(image)
            mask_pil = Image.fromarray(mask.astype(np.uint8))

            image = np.array(image_pil.rotate(angle, resample=Image.BILINEAR))
            mask = np.array(mask_pil.rotate(angle, resample=Image.NEAREST))

        return image, mask

# -------------------------
# U-Net with Attention
# -------------------------


class AttentionBlock(nn.Module):
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, bias=False),
            nn.BatchNorm2d(F_int)
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, bias=False),
            nn.BatchNorm2d(F_int)
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi


class AttentionUNet(nn.Module):
    def __init__(self, num_classes=10, dropout=0.2):
        super().__init__()
        # Encoder
        self.enc1 = self.conv_block(3, 64)
        self.enc2 = self.conv_block(64, 128)
        self.enc3 = self.conv_block(128, 256)
        self.enc4 = self.conv_block(256, 512)

        # Bottleneck
        self.bottleneck = nn.Sequential(
            self.conv_block(512, 1024),
            nn.Dropout2d(dropout)
        )

        # Attention gates
        self.att4 = AttentionBlock(F_g=512, F_l=512, F_int=256)
        self.att3 = AttentionBlock(F_g=256, F_l=256, F_int=128)
        self.att2 = AttentionBlock(F_g=128, F_l=128, F_int=64)
        self.att1 = AttentionBlock(F_g=64, F_l=64, F_int=32)

        # Decoder
        self.up4 = nn.ConvTranspose2d(1024, 512, 2, stride=2)
        self.dec4 = self.conv_block(1024, 512)

        self.up3 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.dec3 = self.conv_block(512, 256)

        self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec2 = self.conv_block(256, 128)

        self.up1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec1 = self.conv_block(128, 64)

        self.final = nn.Conv2d(64, num_classes, kernel_size=1)
        self.pool = nn.MaxPool2d(2)

        self._init_weights()

    def conv_block(self, in_c, out_c):
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True)
        )

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(
                    m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        b = self.bottleneck(self.pool(e4))

        # Decoder with attention
        d4 = self.up4(b)
        e4_att = self.att4(d4, e4)
        d4 = torch.cat((d4, e4_att), dim=1)
        d4 = self.dec4(d4)

        d3 = self.up3(d4)
        e3_att = self.att3(d3, e3)
        d3 = torch.cat((d3, e3_att), dim=1)
        d3 = self.dec3(d3)

        d2 = self.up2(d3)
        e2_att = self.att2(d2, e2)
        d2 = torch.cat((d2, e2_att), dim=1)
        d2 = self.dec2(d2)

        d1 = self.up1(d2)
        e1_att = self.att1(d1, e1)
        d1 = torch.cat((d1, e1_att), dim=1)
        d1 = self.dec1(d1)

        return self.final(d1)

# -------------------------
# Combined Loss for Multi-Class Segmentation
# -------------------------


class SegmentationLoss(nn.Module):
    def __init__(self, num_classes, class_weights=None):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(weight=class_weights)
        self.num_classes = num_classes

    def dice_loss(self, pred, target):
        """Multi-class Dice loss"""
        pred = torch.softmax(pred, dim=1)
        target_onehot = nn.functional.one_hot(
            target, self.num_classes).permute(0, 3, 1, 2).float()

        intersection = (pred * target_onehot).sum(dim=(2, 3))
        union = pred.sum(dim=(2, 3)) + target_onehot.sum(dim=(2, 3))

        dice = (2. * intersection + 1e-7) / (union + 1e-7)
        return 1.0 - dice.mean()

    def forward(self, pred, target):
        ce_loss = self.ce(pred, target)
        dice_loss = self.dice_loss(pred, target)
        return 0.4 * ce_loss + 0.6 * dice_loss

# -------------------------
# IoU Calculation
# -------------------------


def calculate_iou(conf_matrix):
    """Calculate per-class and mean IoU from confusion matrix"""
    intersection = np.diag(conf_matrix)
    union = conf_matrix.sum(axis=1) + conf_matrix.sum(axis=0) - intersection

    # Avoid division by zero
    iou = np.where(union > 0, intersection / union, 0)
    mean_iou = iou[union > 0].mean() if (union > 0).any() else 0

    return iou, mean_iou

# -------------------------
# Training Function
# -------------------------


def train_model():
    device = get_device()
    print(f"Device: {device}")

    # Configuration
    config = {
        "num_classes": 10,
        "image_size": (512, 512),
        "batch_size": 8,
        "epochs": 100,
        "learning_rate": 1e-4,
        "weight_decay": 1e-4,
        "dropout": 0.3
    }

    # Dataset paths - ADJUST THESE TO YOUR STRUCTURE
    data_root = "Offroad_Segmentation_Training_Dataset"

    train_dataset = OffroadSegmentationDataset(
        data_root,
        split='train',
        augment=True,
        image_size=config["image_size"]
    )

    val_dataset = OffroadSegmentationDataset(
        data_root,
        split='val',
        augment=False,
        image_size=config["image_size"]
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )

    # Calculate class weights
    print("\nCalculating class weights...")
    class_counts = np.zeros(config["num_classes"])
    for _, masks in tqdm(train_loader, desc="Computing weights"):
        for c in range(config["num_classes"]):
            class_counts[c] += (masks == c).sum().item()

    freq = class_counts / class_counts.sum()
    weights = 1.0 / (freq + 1e-8)
    weights = weights / weights.sum() * config["num_classes"]
    weights = torch.from_numpy(weights).float().to(device)

    print("\nClass distribution and weights:")
    for i, name in enumerate(CLASS_NAMES):
        print(f"  {name:15s}: {freq[i]*100:5.2f}% (weight: {weights[i]:.3f})")

    # Model
    model = AttentionUNet(
        num_classes=config["num_classes"], dropout=config["dropout"]).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nTotal parameters: {total_params:,}")

    # Loss and optimizer
    criterion = SegmentationLoss(
        num_classes=config["num_classes"], class_weights=weights)
    optimizer = optim.AdamW(model.parameters(), lr=config["learning_rate"],
                            weight_decay=config["weight_decay"])
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config["epochs"], eta_min=1e-6)

    scaler = torch.amp.GradScaler('cuda')

    best_iou = 0.0
    history = {"train_loss": [], "val_loss": [], "val_iou": []}

    print("\n" + "="*70)
    print("STARTING TRAINING - DUALITY AI OFFROAD SEGMENTATION")
    print("="*70)

    for epoch in range(1, config["epochs"] + 1):
        # Training
        model.train()
        train_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{config['epochs']}")
        for images, masks in pbar:
            images = images.to(device)
            masks = masks.to(device)

            optimizer.zero_grad()

            with torch.amp.autocast('cuda'):
                outputs = model(images)
                loss = criterion(outputs, masks)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item() * images.size(0)
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        train_loss /= len(train_dataset)
        history["train_loss"].append(train_loss)

        # Validation
        model.eval()
        val_loss = 0.0
        conf_matrix = np.zeros(
            (config["num_classes"], config["num_classes"]), dtype=np.int64)

        with torch.no_grad():
            for images, masks in tqdm(val_loader, desc="Validation", leave=False):
                images = images.to(device)
                masks = masks.to(device)

                with torch.amp.autocast('cuda'):
                    outputs = model(images)
                    loss = criterion(outputs, masks)

                val_loss += loss.item() * images.size(0)

                # Update confusion matrix
                preds = outputs.argmax(dim=1).cpu().numpy()
                masks_np = masks.cpu().numpy()

                for pred, mask in zip(preds, masks_np):
                    pred = pred.flatten()
                    mask = mask.flatten()
                    conf_matrix += np.bincount(
                        config["num_classes"] * mask + pred,
                        minlength=config["num_classes"]**2
                    ).reshape(config["num_classes"], config["num_classes"])

        val_loss /= len(val_dataset)
        per_class_iou, mean_iou = calculate_iou(conf_matrix)

        history["val_loss"].append(val_loss)
        history["val_iou"].append(mean_iou)

        scheduler.step()

        # Print results
        print(f"\nEpoch {epoch:03d}:")
        print(
            f"  Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val IoU: {mean_iou:.4f}")
        print(f"  Per-class IoU:")
        for i, (name, iou) in enumerate(zip(CLASS_NAMES, per_class_iou)):
            print(f"    {name:15s}: {iou:.4f}")

        # Save best model
        if mean_iou > best_iou:
            best_iou = mean_iou
            os.makedirs("runs", exist_ok=True)
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'iou': mean_iou,
                'config': config
            }, 'runs/best_model.pth')
            print(f"  ✅ Saved best model (IoU: {mean_iou:.4f})")

        if mean_iou >= 0.80:
            print(f"\n🎉 TARGET IoU 0.80 ACHIEVED!")
            break

    # Save training curves
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.plot(history["train_loss"], label="Train Loss")
    plt.plot(history["val_loss"], label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.title("Training Loss")
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.plot(history["val_iou"], label="Val IoU", linewidth=2)
    plt.axhline(y=0.80, color='r', linestyle='--', label='Target (0.80)')
    plt.xlabel("Epoch")
    plt.ylabel("IoU")
    plt.legend()
    plt.title("Validation IoU")
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("runs/training_history.png", dpi=150)

    print(f"\n{'='*70}")
    print(f"TRAINING COMPLETE!")
    print(f"Best IoU: {best_iou:.4f}")
    print(f"Model saved to: runs/best_model.pth")
    print(f"{'='*70}")


if __name__ == "__main__":
    train_model()
