# GDCF-Net: Discrete Codebook-Enhanced Multi-modal Fusion Network

## Overview

**GDCF-Net** is an advanced deep learning framework for multi-modal ocular feature fusion and thickness prediction. The project introduces **discrete codebook training** integrated into mainstream task processing, enabling efficient and interpretable feature representation for medical image analysis.

### Key Innovation

- **Discrete Codebook Training**: Hierarchical Residual VQ-VAE learns a shared discrete codebook from CF (Color Fundus) and FAF (Fundus Autofluorescence) images simultaneously
- **Codebook Integration**: Cross-attention mechanism seamlessly embeds discrete tokens into the Siamese feature extraction pipeline
- **Multi-modal Learning**: Contrastive learning and token distribution alignment ensure coherent feature representation across modalities

---

## Architecture Design

### System Overview

```
┌─────────────────────────────────────────────────────────────┐
│                  GDCF-Net System Architecture                │
└─────────────────────────────────────────────────────────────┘

                    Two-Stage Pipeline
                    
    ┌─────────────────────────┬──────────────────────────┐
    │                         │                          │
    ▼                         ▼                          ▼
[Stage 1]              [Stage 2: Pre-training]    [Stage 3: Fine-tuning]
Codebook               Codebook Training          Main Task Training
Training               (Standalone VQ-VAE)        (Codebook + Siamese)
```

### Stage 1: Discrete Codebook Training (VQ-VAE)

**Model**: `HierarchicalResidualVQVAE` (3-stage hierarchical decomposition)

```
Input CF/FAF Images [B, C, H, W]
         │
         ├─► Stage 0: Encoder ──► Quantize (VQ) ──► Decoder ──► Recon₀
         │        ↓ Residual Error
         │
         ├─► Stage 1: Encode Error ──► Quantize ──► Decode ──► Recon₁
         │        ↓ Residual Error  
         │
         └─► Stage 2: Encode Error ──► Quantize ──► Decode ──► Recon₂
         
         Output: Shared Discrete Codebook (1024 embeddings × 4 quantizers)
```

**Key Components**:
- **ResidualVQ**: Multi-quantizer structure (num_quantizers=4)
- **Hierarchical Decomposition**: Error-residual encoding across 3 stages
- **Loss Function**:
  - Reconstruction: MSE + SSIM
  - Quantization: Commitment loss
  - Multi-modal Alignment: Contrastive learning + Token distribution alignment
  - Modality Balance: Weighted loss (faf_weight=3.0)

### Stage 2 & 3: Main Task with Codebook Enhancement

**Model**: `CodebookEnhancedSiameseNet` (Siamese + Codebook Cross-Attention)

```
CF Image [B,3,H,W]          FAF Image [B,1,H,W]
         │                              │
         └──────────┬──────────────────┘
                    │
         ┌──────────▼──────────┐
         │ FPN Backbone        │  ◄─ Pretrained EfficientNet-B0
         │ (EfficientNet-B0)   │     with FPN (4 levels)
         └─────┬──────┬───────┘
               │      │ [CF: P3,P4,P5,P6]
               │      │ [FAF: P3,P4,P5,P6]
               │      │
         ┌─────▼──────▼─────┐
         │ Siamese Fusion   │  ◄─ Learned weighted combination
         │ (Multi-level)    │     per pyramid level
         └─────┬────────────┘
               │
         ┌─────▼───────────────┐
         │ Codebook Cross-     │  ◄─ [NOTE] See Important Note Below
         │ Attention (4×)      │
         └─────┬───────────────┘
               │
         ┌─────▼────────────┐
         │ Pyramid Fusion   │
         │ Aggregation      │
         └─────┬────────────┘
               │
         ┌─────▼────────────┐
         │ Global Pool +    │
         │ Feature Concat   │
         └─────┬────────────┘
               │
         ┌─────▼───────────────────┐
         │ Clinical Feature        │  ◄─ [Optional] FiLM modulation
         │ Modulation (FiLM)       │     (gender, age, SE)
         └─────┬───────────────────┘
               │
         ┌─────▼──────────┐
         │ Regressor Head │  ◄─ 3-layer MLP
         └─────┬──────────┘
               │
            ▼
      Thickness Prediction
```

**Cross-Attention Module Implementation**:
```
CF Features [B,C,H,W]    FAF Features [B,C,H,W]
         │                        │
  GlobalAvgPool +            GlobalAvgPool +
  Linear Projection          Linear Projection
         │                        │
    [B,1,D] ◄─── Multihead Cross-Attention ───► [B,1,D]
                        │
                  Residual + Norm
                        │
                   Project back [B,C]
```

### ⚠️ Important: Codebook Integration Status

**Current Implementation Note**:
- The `CodebookCrossAttention` module uses **multi-head attention** to fuse CF and FAF features
- It does **NOT directly embed or quantize** using the VQ-VAE codebook tokens
- The discrete codebook trained in Stage 1 (HierarchicalResidualVQVAE) is currently **not used** in the main task pipeline
- The module achieves cross-modal feature fusion through learned attention weights, not through codebook token integration


---

## File Structure

```
GDCF_net/
├── models/
│   ├── codebook/
│   │   └── hier_res_vqvae.py          # Hierarchical ResidualVQ-VAE
│   │
│   └── maintask/
│       ├── cf_faf_siamese_efficientnet_fpn.py   # Backbone + Siamese fusion
│       └── codebook_enhanced_siamese.py         # Codebook-enhanced architecture
│
├── training/
│   ├── CodebookTraining/
│   │   └── train_hierarchical_residual.py       # Stage 1: Codebook pretraining
│   │
│   └── Main Task Training/
│       └── train_codebook_enhanced_siamese.py   # Stage 2-3: Main task training
│
├── datasets/
│   ├── dataset_master.py              # CF-FAF dataset loader
│   └── mixed_dataset.py               # Mixed dataset for multi-modal training
│
├── utils/                             # Utility functions
├── configs/                           # Configuration files
├── requirements.txt                   # Dependencies
└── README.md                          # This file
```

---

## Key Components

### 1. **Hierarchical Residual VQ-VAE** (`hier_res_vqvae.py`)

```python
model = HierarchicalResidualVQVAE(
    in_ch=3,                    # Input channels (CF: RGB, FAF: L→RGB)
    latent_dim=256,             # Latent dimension
    num_embeddings=1024,        # Codebook size
    num_quantizers=4            # Multi-quantizer levels
)

output = model(x)  # Returns: recons, z_qs, indices, commit_losses
```

**Loss Components**:
- MSE Reconstruction Loss
- SSIM Loss (perceptual quality)
- Contrastive Loss (multi-modal alignment)
- Token Distribution Alignment (KL divergence)
- Commitment Loss (codebook learning)

### 2. **Codebook Cross-Attention** (`codebook_enhanced_siamese.py`)

```python
attn = CodebookCrossAttention(fpn_channels=128, embed_dim=128, num_heads=4)
cf_feat = [B, 128, H, W]   # CF pyramid feature
faf_feat = [B, 128, H, W]  # FAF pyramid feature
attn_output = attn(cf_feat, faf_feat)  # [B, 128]
```

### 3. **FPN Backbone** (`cf_faf_siamese_efficientnet_fpn.py`)

```python
backbone = FPNEfficientNetB0MultiLevel(
    eff_name="efficientnet_b0",
    fpn_channels=128,
    num_levels=4
)
feats = backbone(x)  # Returns: [P3, P4, P5, P6] features
```

### 4. **Multi-Level Siamese Fusion**

```python
fusion = MultiLevelSiameseFusion(channels=128, num_levels=4)
fused = fusion(cf_feats, faf_feats)  # Learned weighted combination
```

---

## Loss Functions

### Codebook Training Loss

```
L_total = α₁·L₁^stage0 + α₂·L₂^stage1 + α₃·L₃^stage2 + β·L_final
        + λ_ssim · L_ssim + λ_contrast · L_contrast 
        + λ_token · L_token + L_commit

where:
  L_reconstruction = MSE(recon, target)
  L_ssim = 1 - SSIM(recon, target)
  L_contrast = NT-Xent(z_cf, z_faf, τ=0.07)
  L_token = KL_div(P_cf_tokens, P_faf_tokens)
  L_commit = β · ||z - sg[z_q]||²
```

### Main Task Training Loss

```
L_main = MSE(ŷ, y) + Clinical Modulation Loss
```

---

## Training Pipeline

### Stage 1: Codebook Pretraining
```
python training/CodebookTraining/train_hierarchical_residual.py \
    --epochs 50 \
    --batch_size 16 \
    --lr 1e-4 \
    --alpha1 1.0 --alpha2 1.0 --alpha3 1.0 --beta 2.0 \
    --lambda_ssim 0.2 --lambda_contrast 0.1 --lambda_token 0.05
```

### Stage 2: Main Task Training
```
python training/Main\ Task\ Training/train_codebook_enhanced_siamese.py \
    --use_codebook_attn True \
    --use_clinical True \
    --epochs 100 \
    --batch_size 16 \
    --lr 5e-4
```

---

## Dataset Format

The framework expects:
- **Image Root**: Patient folders with CF and FAF images
- **CSV Metadata**: Patient info with:
  - `name`: Patient identifier
  - `laterality`: "OD" or "OS"
  - `subfoveal_thickness`: Target regression value
  - `gender`, `age`, `spherical_equivalent`: Clinical features

---

