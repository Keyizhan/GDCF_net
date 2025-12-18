# GDCF-Net Architecture Design Document

## 1. Overall System Architecture

### Two-Stage Training Pipeline

```
┌────────────────────────────────────────────────────────────────┐
│                       GDCF-Net Pipeline                        │
└────────────────────────────────────────────────────────────────┘

    STAGE 1: CODEBOOK LEARNING
    ───────────────────────────
    
    Input: Raw CF & FAF Images
           │
           ├─► Hierarchical Residual VQ-VAE
           │   ├─ Stage 0: Error 0 → VQ → Recon 0
           │   ├─ Stage 1: Error 1 → VQ → Recon 1
           │   └─ Stage 2: Error 2 → VQ → Recon 2
           │
           ├─ Loss: Reconstruction + Contrastive + Token Alignment
           │
           └─► Output: Discrete Codebook (frozen, pre-trained)

    ↓ Transfer Learning

    STAGE 2-3: MAIN TASK WITH CODEBOOK
    ──────────────────────────────────
    
    Input: CF & FAF Images + Clinical Metadata
           │
           ├─► EfficientNet-B0 + FPN
           │   └─ Extract multi-scale features: P3, P4, P5, P6
           │
           ├─► Siamese Multi-Level Fusion
           │   └─ Learnable weight combination per level
           │
           ├─► [NEW] Codebook Cross-Attention (4×)
           │   ├─ Project CF & FAF features to embedding space
           │   ├─ Cross-modal attention between modalities
           │   └─ Output: Enhanced codebook-aware features
           │
           ├─► Feature Aggregation
           │   ├─ Pyramid concatenation
           │   ├─ Adaptive pooling
           │   └─ Clinical feature modulation (optional FiLM)
           │
           └─► Output: Thickness Prediction [B, 1]
```

---

## 2. Component-Level Architecture

### 2.1 Hierarchical Residual VQ-VAE

**Purpose**: Learn a shared discrete codebook from multi-modal data

**Architecture**:
```
STAGE-i Module:
   Input: Image or Residual Error [B, C, H, W]
         │
         ├─► Encoder
         │   ├─ Conv2d(C, 64, k=3, s=2, p=1) + ReLU
         │   ├─ Conv2d(64, 128, k=3, s=2, p=1) + ReLU
         │   ├─ Conv2d(128, latent_dim, k=3, s=1, p=1)
         │   └─ AdaptiveAvgPool2d(resolution) → [B, D, res, res]
         │
         ├─► Residual Vector Quantization (ResidualVQ)
         │   ├─ Quantizer 0: Commit loss
         │   ├─ Quantizer 1: Commit loss
         │   ├─ Quantizer 2: Commit loss
         │   └─ Quantizer 3: Commit loss
         │   └─ Output: Quantized [B, D, h, w] + indices + loss
         │
         └─► Decoder
             ├─ ConvTranspose2d layers (progressive upsampling)
             ├─ Output to original resolution
             └─ Result: Reconstruction [B, C, H, W]

HIERARCHICAL CONNECTION:
   Stage 0: x → Encode → VQ → Decode → recon_0 (first approximation)
            │ Error = x - recon_0
   Stage 1: Error → Encode → VQ → Decode → recon_delta_1
            │ recon_1 = recon_0 + recon_delta_1
            │ Error = x - recon_1
   Stage 2: Error → Encode → VQ → Decode → recon_delta_2
            │ recon_2 = recon_1 + recon_delta_2
            └─ Final output: recon_2
```

**Loss Function**:
```
L_total = Σᵢ [L_recon_i + λ_ssim·L_ssim_i + L_commit_i]
        + λ_contrast · L_contrastive(z_cf, z_faf)
        + λ_token · L_token_align(idx_cf, idx_faf)
        + faf_weight · L_faf (modality balance)

where:
  L_recon = MSE(recon, target)
  L_ssim = 1 - SSIM(recon, target, window_size=11)
  L_contrastive = NT-Xent(norm(z_cf), norm(z_faf), τ=0.07)
  L_token_align = KL_div(hist(idx_cf), hist(idx_faf))
  L_commit = β·||z - sg[e]||² + β·||e - sg[z]||²
```

---

### 2.2 EfficientNet-B0 + FPN Backbone

**Purpose**: Extract multi-scale image features

**Configuration**:
```
Input: [B, 3, 224, 224]
       │
       ├─► EfficientNet-B0 (pretrained on ImageNet)
       │   ├─ Block 0-1: stride 1, features = 16
       │   ├─ Block 2-5: stride 2, features = 24-80
       │   ├─ Block 6-9: stride 2, features = 112-320
       │   └─ Output: Multi-scale feature maps
       │
       └─► FPN (Feature Pyramid Network)
           ├─ P7 (1/128): [B, 128, 7, 7]     ◄─ High semantics
           ├─ P6 (1/64):  [B, 128, 14, 14]
           ├─ P5 (1/32):  [B, 128, 28, 28]
           ├─ P4 (1/16):  [B, 128, 56, 56]
           └─ P3 (1/8):   [B, 128, 112, 112] ◄─ High details

Selected for fusion: [P3, P4, P5, P6] (4 levels)
```

---

### 2.3 Siamese Multi-Level Fusion

**Purpose**: Fuse CF and FAF features at each pyramid level

**Architecture**:
```
For each level i ∈ {0,1,2,3}:
    
    CF Feature [B, 128, H, W]      FAF Feature [B, 128, H, W]
              │                                  │
              └──────────┬──────────────────────┘
                         │
              ┌──────────▼──────────┐
              │   Concat → Conv     │
              │   [B, 256, H, W]    │
              │   → Conv2d(256, 2)  │
              │   → Softmax(dim=1)  │
              └──────────┬──────────┘
                         │
              ┌──────────▼──────────┐
              │   Compute Weights   │
              │   w_cf, w_faf       │
              └──────────┬──────────┘
                         │
    Fused = w_cf·CF + w_faf·FAF
           └─► [B, 128, H, W]

KEY INSIGHT: Learned fusion weights allow the network to 
dynamically balance CF and FAF information at each scale.
```

---

### 2.4 Codebook Cross-Attention Module (NEW)

**Purpose**: Integrate discrete codebook tokens into main task

**Architecture**:
```
CF Feature [B, C, H, W]          FAF Feature [B, C, H, W]
         │                                  │
         ├─► GlobalAvgPool                ├─► GlobalAvgPool
         │   + Flatten                    │   + Flatten
         │   + Linear(C → D)              │   + Linear(C → D)
         │   + LayerNorm                  │   + LayerNorm
         │   + ReLU                       │   + ReLU
         │                                 │
    cf_emb: [B, 1, D] ◄─────────────► faf_emb: [B, 1, D]
         │                                 │
         └──────────────┬──────────────────┘
                        │
              ┌─────────▼─────────┐
              │ MultiheadAttention│
              │ (query=cf_emb)    │
              │ (key=faf_emb)     │
              │ (value=faf_emb)   │
              │ num_heads=4       │
              │ dropout=0.2       │
              └─────────┬─────────┘
                        │
              ┌─────────▼─────────┐
              │ Residual + LayerNorm
              │ attn_out + cf_emb
              └─────────┬─────────┘
                        │
              ┌─────────▼─────────┐
              │ Project back      │
              │ Linear(D → C)     │
              └─────────┬─────────┘
                        │
           Output: [B, C] enhanced features

KEY INSIGHT: Cross-attention bridges CF and FAF at 
embedding level, enabling codebook-aware fusion.
```

---

### 2.5 Clinical Feature Modulation (FiLM)

**Purpose**: Condition image features on clinical metadata

**Architecture**:
```
Clinical Features: [B, 3]  (gender, age, SE)
         │
         ├─► Linear(3 → 64)
         ├─► ReLU
         ├─► Dropout(0.3)
         ├─► Linear(64 → final_dim×2)
         │
         └─► Chunk: [scale, shift] each [B, final_dim]

Image Features: [B, final_dim]
         │
    FiLM Modulation: x' = scale ⊙ x + shift
         │
         └─► Modulated Features: [B, final_dim]

KEY INSIGHT: FiLM allows clinical data to modulate
network's decision-making without simple concatenation.
```

---

### 2.6 Regression Head

**Architecture**:
```
Aggregated Features: [B, final_dim]
         │
         ├─► Linear(final_dim → 256) + ReLU + Dropout(0.4)
         ├─► Linear(256 → 128) + ReLU + Dropout(0.3)
         ├─► Linear(128 → 1)
         │
         └─► Output: [B, 1] thickness prediction

KEY: Higher dropout rates (0.4, 0.3) prevent overfitting
     on small medical imaging datasets.
```

---

## 3. Data Flow Diagram

```
┌──────────────┐
│ CF Image     │          ┌──────────────┐
│ [B,3,224,224]├─────────►│ EfficientNet │
└──────────────┘          │     +FPN     │
                          └──────┬───────┘
┌──────────────┐                 │
│ FAF Image    │          ┌──────▼──────────┐
│ [B,1,224,224]├─────────►│ [P3,P4,P5,P6]  │
└──────────────┘          │ per modality    │
                          └──────┬──────────┘
                                 │
                          ┌──────▼──────────┐
                          │ Siamese Fusion  │
                          │ (Multi-level)   │
                          └──────┬──────────┘
                                 │
                    ┌────────────┴────────────┐
                    │                         │
                    ▼                         ▼
            ┌──────────────────┐    ┌──────────────────┐
            │ Codebook Cross-  │    │ Feature Concat   │
            │ Attention (4×)   │    │ & Pooling        │
            └──────┬───────────┘    └──────┬───────────┘
                   │                       │
                   └───────────┬───────────┘
                               │
                        ┌──────▼──────┐
                        │ Clinical    │
┌──────────────────┐    │ Modulation  │
│ Clinical Data   ├───►│ (FiLM)      │
│ [B,3]           │    └──────┬──────┘
└──────────────────┘           │
                        ┌──────▼──────────┐
                        │ Regressor Head  │
                        │ (3-layer MLP)   │
                        └──────┬──────────┘
                               │
                        ┌──────▼──────┐
                        │ Prediction  │
                        │ [B,1]       │
                        └─────────────┘
```

---

## 4. Key Innovations

### 4.1 Discrete Codebook Training
- **What**: Hierarchical ResidualVQ-VAE learns shared tokens
- **Why**: Enables interpretable feature representation
- **How**: Multi-stage error decomposition + multi-quantizer structure
- **Benefit**: Better generalization and reduced memory usage

### 4.2 Codebook Integration
- **What**: Cross-attention mechanism embeds tokens into main task
- **Why**: Preserves learned codebook structure during downstream learning
- **How**: Multi-head attention between CF and FAF embeddings
- **Benefit**: Seamless knowledge transfer from pretraining

### 4.3 Multi-modal Contrastive Learning
- **What**: Aligns CF and FAF representations in codebook space
- **Why**: Ensures modality-consistent token assignments
- **How**: NT-Xent loss + token distribution KL divergence
- **Benefit**: Robust cross-modal fusion

---

## 5. Training Configuration

### Hyperparameters

```python
# Codebook Training
epochs_codebook = 50
batch_size = 16
learning_rate = 1e-4
optimizer = 'AdamW'

# Loss weights
alpha1, alpha2, alpha3 = 1.0  # Stage-wise recon weights
beta = 2.0                     # Final recon weight
lambda_ssim = 0.2              # Perceptual loss
lambda_contrast = 0.1          # Contrastive loss
lambda_token = 0.05            # Token alignment loss
faf_weight = 3.0               # Modality balance

# Codebook VQ-VAE
num_embeddings = 1024
num_quantizers = 4
commitment_weight = 0.25
decay = 0.99
kmeans_init = True

# Main Task Training
epochs_main = 100
batch_size = 16
learning_rate = 5e-4
weight_decay = 5e-4
scheduler = 'CosineAnnealingWarmRestarts'

# Dropout for regularization
dropout_clinical = 0.3
dropout_regressor = 0.4
```

### Data Preprocessing

```python
# Image transforms
transform = Compose([
    Resize((224, 224)),      # Standard size
    ToTensor(),              # [0, 1] normalization
    # Optional: Normalize(mean, std)
])

# Thickness normalization
y_norm = (y - mean) / std   # Standardization for training
```

---

## 6. Evaluation Metrics

```
Primary: MAE (Mean Absolute Error)
Secondary: MSE, RMSE
Correlation: R² coefficient

Evaluation protocol:
  - K-fold cross-validation (typically 5-fold)
  - Held-out test set (20% of data)
  - Per-modality analysis (CF vs FAF correlation)
```

---

## 7. References & Related Work

- **VQ-VAE**: Vector Quantized Variational Autoencoders
- **ResidualVQ**: Multi-quantizer architecture
- **EfficientNet**: Scalable CNN backbone
- **FPN**: Feature Pyramid Networks
- **Siamese**: Dual-stream architecture for comparison learning
- **NT-Xent Loss**: Normalized Temperature-scaled Cross Entropy
- **FiLM**: Feature-wise Linear Modulation

