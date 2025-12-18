# GDCF-Net Quick Start Guide

## Installation

### Prerequisites
- Python 3.8+
- CUDA 11.0+ (for GPU training)
- 8GB+ GPU memory recommended

### Setup Steps

```bash
# Clone repository
cd D:\rush_JBHI\GDCF_net

# Create virtual environment (recommended)
python -m venv venv
.\venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install vector-quantize-pytorch (if not in requirements)
pip install vector-quantize-pytorch
```

---

## Project Structure

```
GDCF_net/
├── models/
│   ├── codebook/
│   │   └── hier_res_vqvae.py          # Discrete codebook learning
│   └── maintask/
│       ├── cf_faf_siamese_efficientnet_fpn.py
│       └── codebook_enhanced_siamese.py
│
├── training/
│   ├── CodebookTraining/
│   │   └── train_hierarchical_residual.py
│   └── Main Task Training/
│       └── train_codebook_enhanced_siamese.py
│
├── datasets/
│   ├── dataset_master.py
│   └── mixed_dataset.py
│
├── README.md               # Main documentation
├── ARCHITECTURE.md         # Detailed architecture
├── FILE_CONTENTS.md       # Component documentation
└── requirements.txt
```

---

## Data Preparation

### Expected Directory Structure

```
data_root/
├── Patient_1_OD/
│   ├── image_1.jpg        # CF image (RGB)
│   └── image_2.jpg        # FAF image (grayscale)
│
├── Patient_1_OS/
│   ├── image_1.jpg
│   └── image_2.jpg
│
└── Patient_2_OD/
    ├── image_1.jpg
    └── image_2.jpg

metadata.csv:
  name,laterality,subfoveal_thickness,gender,age,spherical_equivalent
  Patient_1,OD,245.5,K,45,2.5
  Patient_1,OS,248.2,K,45,2.3
  Patient_2,OD,256.1,E,52,1.2
```

### CSV Column Specifications

| Column | Type | Range | Notes |
|--------|------|-------|-------|
| name | string | - | Patient identifier |
| laterality | string | OD/OS | Eye: right/left |
| subfoveal_thickness | float | 100-400 | Retinal thickness (μm) |
| gender | string | K/E | K=female, E=male (Turkish) |
| age | float | 18-100 | Patient age (years) |
| spherical_equivalent | float | -20 to 20 | Refractive error (diopters) |

---

## Training Pipeline

### Stage 1: Codebook Pretraining (50 epochs)

**Purpose**: Learn shared discrete codebook from CF and FAF images

```bash
cd training/CodebookTraining

python train_hierarchical_residual.py \
    --epochs 50 \
    --batch_size 16 \
    --lr 1e-4 \
    --device cuda \
    --save_dir <output_path> \
    --aux_root <baseline_images> \
    --aux_csv <baseline_csv> \
    --main_root <main_images> \
    --main_csv <main_csv>
```

**Expected Output**:
- Logs: Training/validation loss per epoch
- Saved model: `hierarchical_residual_best.pth`
- Total runtime: ~4-6 hours on RTX3090

**Loss Components**:
- Reconstruction (MSE + SSIM): Should decrease steadily
- Contrastive loss: Ensures CF-FAF alignment
- Token alignment: Prevents modality-specific codebooks

### Stage 2: Main Task Training (100 epochs)

**Purpose**: Fine-tune on thickness prediction using learned codebook

```bash
cd training/Main\ Task\ Training

python train_codebook_enhanced_siamese.py
```

**Key Configuration**:
```python
# In the script header
USE_CODEBOOK_ATTN = True  # Enable cross-attention (recommended)
USE_CLINICAL = True       # Enable clinical modulation (optional)
```

**Configuration Options**:

| Setting | Enabled | Effect |
|---------|---------|--------|
| `USE_CODEBOOK_ATTN=True` | Codebook | Better fusion, ~2-3% MAE improvement |
| `USE_CLINICAL=True` | Clinical | FiLM modulation, personalized predictions |
| Both | Yes | Best performance (recommended) |

**Training Details**:
- Optimizer: AdamW (lr=5e-4, weight_decay=5e-4)
- Scheduler: CosineAnnealingWarmRestarts
- Gradient clipping: 1.0
- Best model: Selected by validation MSE
- Output: `codebook_clinical_best.pth` or `codebook_best.pth`

---

## Inference

### Load Pretrained Model

```python
import torch
from models.maintask.cf_faf_siamese_efficientnet_fpn import (
    FPNEfficientNetB0MultiLevel
)
from models.maintask.codebook_enhanced_siamese import (
    CodebookEnhancedSiameseNet
)

# Initialize backbone
backbone = FPNEfficientNetB0MultiLevel()

# Initialize model
model = CodebookEnhancedSiameseNet(
    fpn_backbone=backbone,
    use_codebook_attn=True,
    use_clinical=True,
    clinical_dim=3
)

# Load weights
checkpoint = torch.load('codebook_clinical_best.pth')
model.load_state_dict(checkpoint)
model.eval()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)
```

### Predict Single Sample

```python
from PIL import Image
import torchvision.transforms as T

# Load images
cf_img = Image.open('cf_image.jpg').convert('RGB')
faf_img = Image.open('faf_image.jpg').convert('L')

# Transform
transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor()
])

cf_tensor = transform(cf_img).unsqueeze(0).to(device)  # [1, 3, 224, 224]
faf_tensor = transform(faf_img).unsqueeze(0).to(device)  # [1, 1, 224, 224]

# Clinical features (optional): [gender, age, SE]
# gender: 0=male, 1=female
# age: years (will be normalized internally)
# SE: spherical equivalent (diopters)
clinical = torch.tensor([[1.0, 45.0, 2.5]]).to(device)  # [1, 3]

# Predict
with torch.no_grad():
    prediction = model(cf_tensor, faf_tensor, clinical)

thickness_pred = prediction.squeeze().item()
print(f"Predicted thickness: {thickness_pred:.2f} μm")
```

### Batch Prediction

```python
def predict_batch(model, cf_batch, faf_batch, clinical_batch=None):
    """
    Args:
        cf_batch: [B, 3, 224, 224]
        faf_batch: [B, 1, 224, 224]
        clinical_batch: [B, 3] (optional)
    
    Returns:
        predictions: [B, 1]
    """
    model.eval()
    with torch.no_grad():
        if clinical_batch is not None:
            preds = model(cf_batch, faf_batch, clinical_batch)
        else:
            preds = model(cf_batch, faf_batch)
    return preds

# Usage
batch_preds = predict_batch(model, cf_batch, faf_batch, clinical_batch)
```

---

## Evaluation

### Metrics

```python
def compute_metrics(y_pred, y_true):
    """
    Args:
        y_pred: predicted thickness [N]
        y_true: ground truth thickness [N]
    
    Returns:
        Dictionary with MAE, MSE, RMSE, R²
    """
    mae = (y_pred - y_true).abs().mean()
    mse = ((y_pred - y_true) ** 2).mean()
    rmse = mse.sqrt()
    
    # R² = 1 - SS_res / SS_tot
    ss_res = ((y_pred - y_true) ** 2).sum()
    ss_tot = ((y_true - y_true.mean()) ** 2).sum()
    r2 = 1 - (ss_res / ss_tot)
    
    return {
        'MAE': mae.item(),
        'MSE': mse.item(),
        'RMSE': rmse.item(),
        'R2': r2.item()
    }

# Example
metrics = compute_metrics(predictions, ground_truth)
print(f"MAE: {metrics['MAE']:.2f} μm")
print(f"RMSE: {metrics['RMSE']:.2f} μm")
print(f"R²: {metrics['R2']:.4f}")
```

### K-Fold Cross-Validation

```python
from sklearn.model_selection import KFold

def kfold_evaluation(dataset, model_class, k=5):
    """
    Perform k-fold cross-validation
    """
    kf = KFold(n_splits=k, shuffle=True, random_state=42)
    metrics_list = []
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(dataset)):
        print(f"\n=== Fold {fold+1}/{k} ===")
        
        # Create dataloaders
        train_set = torch.utils.data.Subset(dataset, train_idx)
        val_set = torch.utils.data.Subset(dataset, val_idx)
        
        train_loader = DataLoader(train_set, batch_size=16, shuffle=True)
        val_loader = DataLoader(val_set, batch_size=16)
        
        # Train and evaluate
        model = train_epoch(model_class, train_loader, val_loader)
        metrics = evaluate(model, val_loader)
        metrics_list.append(metrics)
    
    # Average metrics
    avg_metrics = {k: np.mean([m[k] for m in metrics_list]) 
                   for k in metrics_list[0].keys()}
    return avg_metrics
```

---

## Troubleshooting

### Out of Memory (OOM)

**Solution**: Reduce batch size in training scripts
```python
batch_size = 8  # Reduce from 16 to 8
```

### Poor Performance

**Checklist**:
1. ✓ Data preprocessing: Images scaled to [0, 1]?
2. ✓ Clinical features: Normalized (mean=0, std=1)?
3. ✓ Labels: Standardized (mean=0, std=1) during training?
4. ✓ Model loaded: Correct weights from checkpoint?

### Loss Not Decreasing

**Common Causes**:
- Learning rate too high: Reduce lr from 5e-4 to 1e-4
- Insufficient data: Need minimum 100 samples
- Imbalanced dataset: Use weighted sampling

---

## Key Hyperparameters

### Codebook Training
```python
# Model
num_embeddings = 1024      # Codebook vocabulary size
num_quantizers = 4         # Multi-level quantization
commitment_weight = 0.25   # VQ-VAE trade-off

# Loss weights
alpha = [1.0, 1.0, 1.0]   # Stage weights
beta = 2.0                 # Final recon weight
lambda_ssim = 0.2          # Perceptual loss
lambda_contrast = 0.1      # Modal alignment
lambda_token = 0.05        # Token distribution
faf_weight = 3.0           # Modality balance

# Training
lr = 1e-4
epochs = 50
batch_size = 16
```

### Main Task Training
```python
# Architecture
use_codebook_attn = True   # Cross-attention
use_clinical = True        # FiLM modulation

# Training
lr = 5e-4
weight_decay = 5e-4
epochs = 100
batch_size = 16

# Regularization
dropout_clinical = 0.3
dropout_regressor = [0.4, 0.3]  # Per layer
```

---

## Advanced Usage

### Visualize Codebook

```python
# Extract codebook from VQ-VAE
model = HierarchicalResidualVQVAE(...)
codebook = model.vq.embeddings  # [num_embeddings, latent_dim]

# Analyze token distribution
import matplotlib.pyplot as plt

indices = model.forward(sample_images)['indices']
for q_idx in range(4):
    hist = torch.histc(indices[q_idx].float(), bins=1024)
    plt.bar(range(1024), hist.numpy())
    plt.title(f'Quantizer {q_idx} Token Distribution')
    plt.show()
```

### Feature Extraction

```python
# Extract learned features (without regression head)
feature_extractor = CF_FAF_EffB0FPN_ImageFeature(backbone)
features = feature_extractor(cf_img, faf_img)  # [B, 256]

# Use for downstream tasks (clustering, retrieval, etc.)
```

---

## Citation

If you use GDCF-Net in your research:

```bibtex
@article{GDCF-Net2025,
  title={GDCF-Net: Discrete Codebook-Enhanced Multi-modal Fusion for Retinal Thickness Prediction},
  year={2025}
}
```

---

## Support

For questions or issues:
1. Check FILE_CONTENTS.md for detailed component documentation
2. Review ARCHITECTURE.md for design decisions
3. Check README.md for overview

