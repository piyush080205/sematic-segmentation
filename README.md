# Offroad Semantic Segmentation with Attention U-Net

## Project Overview
This project implements an Attention U-Net model for semantic segmentation of offroad terrain, designed to achieve high accuracy in identifying different terrain types for autonomous navigation systems.

## Objectives
- Achieve >0.80 IoU (Intersection over Union) on offroad terrain segmentation
- Handle class imbalance through weighted loss functions
- Provide efficient training with mixed precision
- Enable easy model evaluation and visualization

## Installation

### Prerequisites
- Python 3.8+
- CUDA-capable GPU (recommended)
- pip

### Setup
```bash
# Clone the repository
git clone https://github.com/piyush080205/dual-hackathon-ml-model.git
cd dual-hackathon-ml-model

# Create and activate virtual environment (optional but recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Dataset Requirements
The dataset should be organized as follows:
```
Offroad_Segmentation_Training_Dataset/
├── train/
│   ├── Color_Images/     # Input RGB images
│   └── Segmentation/     # Corresponding segmentation masks
└── val/                  # Optional: Validation set with same structure
```

## Training
```bash
python improved_train.py --batch_size 8 --epochs 30 --lr 0.0001
```

### Training Options
- `--batch_size`: Batch size (default: 8)
- `--epochs`: Number of training epochs (default: 30)
- `--lr`: Learning rate (default: 0.0001)
- `--data_dir`: Path to dataset (default: 'Offroad_Segmentation_Training_Dataset')
- `--checkpoint_dir`: Directory to save model checkpoints (default: 'runs')
- `--resume`: Path to checkpoint to resume training (optional)

## Evaluation
```bash
python test_model.py --model_path runs/best_model.pth --data_dir Offroad_Segmentation_Training_Dataset/val
```

## Model Architecture
The model is based on Attention U-Net with the following key features:
- Encoder-decoder architecture with skip connections
- Attention gates to focus on relevant features
- Mixed precision training for efficiency
- Combined Dice and Cross-Entropy loss with class weighting

## Performance
- Training IoU: ~0.80 (target)
- Validation IoU: ~0.33 (as of 30 epochs)
- Training time: ~X hours on [Your Hardware]

## File Structure
```
.
├── improved_train.py     # Main training script
├── test_model.py        # Model evaluation and visualization
├── simple_train.py      # Simplified training script
├── requirements.txt     # Dependencies
└── runs/                # Training outputs and model checkpoints
    └── best_model.pth   # Best performing model
```
Dataset link:https://falcon.duality.ai/secure/documentation/duality-hackathon-instructions#semantic-segmentation-track?utm_source=hackathon&utm_medium=instructions&utm_campaign=duality-hackathon25 for Problem statement 1


## License
Owned by Team Elite

## Contact
Team Elite - orgpiyush858@gmail.com
```

### Next Steps:
1. Create a new file named `README.md` in your project root
2. Copy the above content into it
3. Update the placeholders (marked with `[]`) with your specific information
4. Add any additional sections specific to your project

Would you like me to help you create the `requirements.txt` file as well?
