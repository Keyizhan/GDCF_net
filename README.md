# GDCF-Net: Codebook-Enhanced Multi-modal Fusion Network

## Overview

GDCF-Net is a deep learning framework for multi-modal ocular feature fusion and thickness prediction, integrating discrete codebook learning with Siamese network architecture.

**Key Features**:
- **Hierarchical Residual VQ-VAE**: Learns discrete codebooks from CF and FAF images
- **Codebook Integration**: Single-modality branch Cross Attention using codebook indices
- **Clinical Feature Modulation**: FiLM-based feature modulation

## Architecture

### Two-Stage Training Pipeline

**Stage 1: Codebook Training**
- Train `HierarchicalResidualVQVAE` to learn discrete codebooks
- Extract codebook index matrices for CF and FAF images
- Save matrices to `datasets/codebook_matrices/`

**Stage 2: Main Task Training**
- Train `CodebookEnhancedSiameseNet` with codebook-enhanced features
- Integrate codebook indices via Cross Attention
- Optional clinical feature modulation (FiLM)

### Model Architecture

```
CF Image [B,3,H,W]          FAF Image [B,1,H,W]
         │                              │
         └──────────┬──────────────────┘
                    │
         ┌──────────▼──────────┐
         │ FPN Backbone       │  EfficientNet-B0 + FPN (4 levels)
         └─────┬──────┬───────┘
               │      │
         ┌─────▼──────▼─────┐
         │ Siamese Fusion   │  Multi-level weighted fusion
         └─────┬────────────┘
               │
         ┌─────▼───────────────────┐
         │ Codebook Cross-Attn    │  CF/FAF各自分支增强
         │ (Index-based)          │  CF feat ← CF codebook
         └─────┬───────────────────┘  FAF feat ← FAF codebook
               │
         ┌─────▼────────────┐
         │ Pyramid Fusion   │
         └─────┬────────────┘
               │
         ┌─────▼────────────┐
         │ Clinical FiLM    │  [Optional]
         └─────┬────────────┘
               │
         ┌─────▼──────────┐
         │ Regressor      │  3-layer MLP
         └─────┬──────────┘
               │
            [B,1]
```

## File Structure

```
GDCF_net/
├── models/
│   ├── codebook/
│   │   └── hier_res_vqvae.py              # Hierarchical Residual VQ-VAE
│   │
│   └── maintask/
│       ├── cf_faf_siamese_efficientnet_fpn.py   # FPN backbone + Siamese fusion
│       ├── codebook_enhanced_siamese.py         # Main model with codebook integration
│       └── codebook_cross_attn_embed.py         # CodebookIndexCrossAttention module
│
├── training/
│   ├── CodebookTraining/
│   │   └── train_hierarchical_residual.py       # Stage 1: Codebook training
│   │
│   └── Main Task Training/
│       └── train_codebook_enhanced_siamese.py   # Stage 2: Main task training
│
├── datasets/
│   ├── dataset_master.py                        # CF-FAF dataset loader
│   ├── mixed_dataset.py                        # Mixed dataset for codebook training
│   └── codebook_matrices/                      # Saved codebook index matrices
│       ├── CF/                                  # CF codebook indices
│       └── FAF/                                 # FAF codebook indices
│
└── utils/
    └── save_codebook_matrices.py                # Extract codebook matrices from trained VQ-VAE
```

## Key Components

### 1. Hierarchical Residual VQ-VAE

```python
from models.codebook.hier_res_vqvae import HierarchicalResidualVQVAE

model = HierarchicalResidualVQVAE(
    in_ch=3,
    latent_dim=256,
    num_embeddings=1024,
    num_quantizers=4
)
```

**Output**: Codebook indices for 3 stages (stage_0, stage_1, stage_2), each with 4 quantizers

### 2. CodebookIndexCrossAttention

Single-modality branch: Feature enhanced by its own codebook indices

```python
from models.maintask.codebook_cross_attn_embed import CodebookIndexCrossAttention

attn = CodebookIndexCrossAttention(
    feat_channels=128,
    num_embeddings=1024,
    code_dim=128,
    num_heads=4
)

# CF branch: CF features enhanced by CF codebook
cf_enhanced = attn(cf_feat, codebook_cf[stage_key])  # [B, C]

# FAF branch: FAF features enhanced by FAF codebook  
faf_enhanced = attn(faf_feat, codebook_faf[stage_key])  # [B, C]
```

### 3. CodebookEnhancedSiameseNet

Main model integrating codebook indices and clinical features

```python
from models.maintask.codebook_enhanced_siamese import CodebookEnhancedSiameseNet

model = CodebookEnhancedSiameseNet(
    fpn_backbone=fpn_backbone,
    num_levels=4,
    fpn_channels=128,
    agg_channels=256,
    reg_hidden_dim=256,
    use_codebook_attn=True,
    use_clinical=True,
    clinical_dim=3
)

# Forward pass
pred = model(
    x_cf,                    # [B, 3, H, W]
    x_faf,                   # [B, 1, H, W]
    clinical,                # [B, 3] (gender, age, SE)
    codebook_cf,             # {'stage_0': [B,4,H,W], ...}
    codebook_faf             # {'stage_0': [B,4,H,W], ...}
)
```

## Training

### Stage 1: Codebook Training

```bash
python training/CodebookTraining/train_hierarchical_residual.py \
    --epochs 50 \
    --batch_size 16 \
    --lr 1e-4
```

**Output**: Trained VQ-VAE model checkpoint

### Extract Codebook Matrices

```bash
python utils/save_codebook_matrices.py \
    --model_path <path_to_trained_vqvae> \
    --save_dir datasets/codebook_matrices
```

**Output**: Codebook index matrices saved as `.npz` files in `datasets/codebook_matrices/CF/` and `FAF/`

### Stage 2: Main Task Training

```bash
python training/Main\ Task\ Training/train_codebook_enhanced_siamese.py
```

**Configuration** (in `train_codebook_enhanced_siamese.py`):
- `USE_CODEBOOK_ATTN = True`: Enable codebook integration
- `USE_CLINICAL = True`: Enable clinical feature modulation
- `BATCH_SIZE = 16`
- `NUM_EPOCHS = 100`
- `BASE_LR = 1e-3`

## Dataset Format

**Image Structure**:
```
image_root/
├── Patient Name OD/
│   ├── CF.jpg
│   └── FAF.jpg
└── Patient Name OS/
    ├── CF.jpg
    └── FAF.jpg
```

**CSV Format** (`PatientInfo.csv`):
- `name`: Patient identifier
- `laterality`: "OD" or "OS"
- `subfoveal thickness`: Target regression value
- `gender`: "k" or "e"
- `sex`: Age
- `spherical equivalent`: Spherical equivalent value

## Loss Functions

**Codebook Training**:
- Reconstruction: MSE + SSIM
- Contrastive: Multi-modal alignment
- Token Distribution: KL divergence alignment
- Commitment: Codebook learning

**Main Task Training**:
- Regression: MSE loss
- Clinical Modulation: FiLM-based feature modulation
