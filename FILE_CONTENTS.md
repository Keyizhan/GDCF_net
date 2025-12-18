# GDCF-Net: File Contents Documentation

## Overview of Core Files

This document provides detailed descriptions of each core component in GDCF-Net.

---

## 1. Models Directory

### 1.1 Codebook Module: `models/codebook/hier_res_vqvae.py`

**Purpose**: Implements hierarchical residual VQ-VAE for learning discrete codebooks

**Key Functions**:

#### `ssim_loss(x, y, window_size=11)`
- Computes Structural Similarity Index (SSIM) loss
- Compares local patch statistics for perceptual quality
- Returns: `1 - mean(ssim_map)` (lower is better)
- Used in: Reconstruction objective

#### `compute_contrastive_loss(z_cf, z_faf, temperature=0.07)`
- NT-Xent (Normalized Temperature-scaled Cross Entropy) loss
- Aligns CF and FAF latent representations
- Process:
  1. Flatten and normalize z_cf, z_faf → [B, D]
  2. Compute similarity matrix: logits = z_cf @ z_faf.T / τ
  3. Create labels: diagonal entries should have high similarity
  4. Apply cross-entropy loss (bidirectional)
- Returns: Symmetric contrastive loss value

#### `token_distribution_alignment(indices_cf, indices_faf, num_embeddings, num_quantizers)`
- Ensures CF and FAF use codebook tokens similarly
- For each quantizer:
  1. Build histogram of token indices
  2. Normalize to probability distribution
  3. Compute KL divergence between CF and FAF distributions
- Returns: Average KL divergence across quantizers
- Benefit: Prevents modality-specific token clustering

#### `class StageModule(nn.Module)`
Structure:
```
Encoder:
  Conv2d(in_ch, 64, k=3, s=2, p=1) → ReLU
  Conv2d(64, 128, k=3, s=2, p=1) → ReLU
  Conv2d(128, latent_dim, k=3, s=1, p=1)
  AdaptiveAvgPool2d(resolution)
  
Decoder:
  Progressive ConvTranspose2d layers
  Upsampling from resolution to 224×224
  Final Conv2d(current_dim, in_ch, 3, 1, 1)

Methods:
  - encode(x): Returns latent codes [B, latent_dim, H, W]
  - decode(z_q): Returns reconstruction [B, in_ch, 224, 224]
```

#### `class HierarchicalResidualVQVAE(nn.Module)`
Main model implementing 3-stage hierarchical decomposition.

**Forward Pass**:
1. **Stage 0**: 
   - Encode input x → z
   - Quantize z → z_q (via ResidualVQ)
   - Decode z_q → recon_0
2. **Stage 1** (residual encoding):
   - Compute error: error_1 = x - recon_0
   - Encode error → z
   - Quantize → z_q
   - Decode → error_recon_1
   - Accumulate: recon_1 = recon_0 + error_recon_1
3. **Stage 2** (similar to Stage 1)

**Outputs**:
```python
{
  'recons': [recon_0, recon_1, recon_2],     # Multi-stage reconstructions
  'z_qs': [z_q_0, z_q_1, z_q_2],             # Quantized codes per stage
  'indices': [idx_0, idx_1, idx_2],          # Codebook indices per quantizer
  'commit_losses': [loss_0, loss_1, loss_2]  # VQ commitment losses
}
```

**Key Hyperparameters**:
- `num_embeddings=1024`: Codebook vocabulary size
- `num_quantizers=4`: Multi-level quantization
- `latent_dim=256`: Embedding dimension
- `shared_codebook=True`: Single codebook for all stages
- `decay=0.99`: EMA update decay for codebook
- `commitment_weight=0.25`: Balance between encoder and codebook learning

---

### 1.2 Main Task Module: `models/maintask/cf_faf_siamese_efficientnet_fpn.py`

**Purpose**: Baseline Siamese network with FPN backbone

#### `class FPNEfficientNetB0MultiLevel(nn.Module)`
Wraps EfficientNet-B0 with FPN for multi-scale feature extraction.

**Constructor Args**:
- `eff_name="efficientnet_b0"`: Model name
- `out_size=(224, 224)`: Output image size
- `fpn_channels=128`: FPN output channels
- `num_levels=4`: Number of pyramid levels (P3-P6)
- `pretrained="imagenet"`: Pretrained weights source
- `in_channels=3`: Input channels (RGB for both CF and FAF after expansion)

**Forward Pass**:
```python
x: [B, 3, 224, 224]
  │
  ├─► EfficientNetFPNMultiLevel
  │   (from pytorch-fpn-master/fpn/multi_level_efficientnet)
  │
  └─► Returns: dict or list of [P3, P4, P5, P6, ...]
      (selected first num_levels)
```

**Returns**:
- List of 4 tensors: `[P3, P4, P5, P6]`
- Each: `[B, 128, H_i, W_i]` at different scales

#### `class SiameseFusionBlock(nn.Module)`
Learns weighted combination of CF and FAF features.

**Architecture**:
```
Input: [cf_feat: [B, C, H, W], faf_feat: [B, C, H, W]]
  │
  ├─► Concatenate: [B, 2C, H, W]
  ├─► Conv2d(2C, hidden_channels=32, k=3, p=1)
  ├─► BatchNorm2d(32)
  ├─► ReLU
  ├─► Conv2d(32, 2, k=1)  # 2 channels for weights
  ├─► Softmax(dim=1)      # Normalize: w_cf, w_faf
  │
  └─► Output: w_cf * cf_feat + w_faf * faf_feat [B, C, H, W]
```

**Key Insight**: Each spatial location gets its own fusion weights

#### `class MultiLevelSiameseFusion(nn.Module)`
Applies SiameseFusionBlock to each pyramid level.

**Forward**:
```python
cf_feats = [P3_cf, P4_cf, P5_cf, P6_cf]
faf_feats = [P3_faf, P4_faf, P5_faf, P6_faf]

For each level i:
  fused[i] = SiameseFusionBlock(cf_feats[i], faf_feats[i])

Returns: [fused_P3, fused_P4, fused_P5, fused_P6]
```

#### `class CF_FAF_EffB0FPN_SiameseNet(nn.Module)`
Complete baseline model.

**Constructor Args**:
- `fpn_backbone`: Pre-built FPNEfficientNetB0MultiLevel
- `num_levels=4`: Pyramid levels to use
- `fpn_channels=128`: Channels per pyramid level
- `agg_channels=256`: Aggregation layer output channels
- `reg_hidden_dim=256`: Hidden layer in regression head
- `with_regressor=True`: Whether to output predictions or features

**Forward Pass**:
```
cf_image: [B, 3, 224, 224]
faf_image: [B, 1 or 3, 224, 224]
  │
  ├─► Handle FAF: if channels==1, repeat to 3
  │
  ├─► Extract features
  │   cf_feats = backbone(cf_image)    # [P3_cf, P4_cf, P5_cf, P6_cf]
  │   faf_feats = backbone(faf_image)
  │
  ├─► Siamese fusion
  │   fused_feats = siamese_fusion(cf_feats, faf_feats)
  │
  ├─► Upsample to common size (P3's spatial size)
  │
  ├─► Concatenate all levels: [B, 4*128, H, W]
  │
  ├─► Conv1x1 reduction: [B, 256, H, W]
  │
  ├─► Global average pool: [B, 256]
  │
  ├─► Regression head (if with_regressor=True)
  │   Linear(256, 256) → ReLU → Dropout(0.2) → Linear(256, 1)
  │
  └─► Output: [B, 1] or [B, 256]
```

**Backward Compatibility**:
- `CF_FAF_EffB0FPN_ImageFeature`: Alias with `with_regressor=False`

---

### 1.3 Codebook-Enhanced Model: `models/maintask/codebook_enhanced_siamese.py`

**Purpose**: Integrates discrete codebook tokens via cross-attention

#### `class CodebookCrossAttention(nn.Module)`
Learnable cross-attention between CF and FAF modalities.

**Constructor Args**:
- `fpn_channels=128`: Input feature channel dimension
- `embed_dim=128`: Embedding dimension for attention
- `num_heads=4`: Number of attention heads

**Sub-modules**:
```
cf_proj: GlobalAvgPool → Flatten → Linear(128→128) 
         → LayerNorm → ReLU
         [B, C, H, W] → [B, D]

faf_proj: Same as cf_proj

cross_attn: MultiheadAttention(embed_dim=128, num_heads=4, dropout=0.2)

out_proj: Linear(D → C)
```

**Forward Pass**:
```
cf_feat: [B, 128, H, W]
faf_feat: [B, 128, H, W]
  │
  ├─► cf_emb = cf_proj(cf_feat) → [B, D]
  ├─► cf_emb = cf_emb.unsqueeze(1) → [B, 1, D]
  │
  ├─► faf_emb = faf_proj(faf_feat) → [B, D]
  ├─► faf_emb = faf_emb.unsqueeze(1) → [B, 1, D]
  │
  ├─► attn_out, _ = cross_attn(cf_emb, faf_emb, faf_emb)
  │   # cf_emb is query, faf_emb is key and value
  │   # Output: [B, 1, D]
  │
  ├─► attn_out = norm(attn_out + cf_emb)  # Residual connection
  │
  ├─► out = out_proj(attn_out.squeeze(1)) → [B, C]
  │
  └─► Return: [B, 128]
```

**Key Insight**: Global pooling + attention allows integration of 
cross-modal information at embedding level

#### `class ClinicalFeatureModulator(nn.Module)`
FiLM-based modulation of image features using clinical data.

**Constructor Args**:
- `feature_dim=256`: Image feature dimension
- `clinical_dim=3`: Clinical feature dimension (gender, age, SE)
- `dropout=0.3`: Regularization

**Architecture**:
```
clinical_input: [B, 3]
  │
  ├─► Linear(3, 64)
  ├─► ReLU
  ├─► Dropout(0.3)
  ├─► Linear(64, feature_dim*2)  # Generate scale + shift
  │
  └─► Chunk into [scale, shift] each [B, feature_dim]

FiLM Modulation:
  output = scale ⊙ image_features + shift
```

**Why FiLM?**
- Allows clinical metadata to condition network behavior
- More expressive than simple concatenation
- Preserves learned image representations

#### `class CodebookEnhancedSiameseNet(nn.Module)`
Complete model integrating all components.

**Constructor Args**:
- `fpn_backbone`: Pre-built FPN backbone
- `num_levels=4`: Pyramid levels
- `fpn_channels=128`: FPN output channels
- `agg_channels=256`: Aggregation dimension
- `reg_hidden_dim=256`: Regression hidden dim
- `use_codebook_attn=True`: Enable cross-attention
- `use_clinical=False`: Enable clinical modulation
- `clinical_dim=3`: Clinical feature dimension

**Forward Pass**:
```
x_cf: [B, 3, 224, 224]
x_faf: [B, 1 or 3, 224, 224]
clinical: [B, 3] (optional)
  │
  ├─► Handle FAF channels
  │
  ├─► FPN features: cf_feats, faf_feats (each [P3, P4, P5, P6])
  │
  ├─► Siamese fusion: fused_feats = [F_fused_3, F_fused_4, F_fused_5, F_fused_6]
  │
  ├─► [NEW] Codebook cross-attention (if enabled):
  │   For i in range(4):
  │     codebook_feat[i] = CodebookCrossAttention(cf_feats[i], faf_feats[i])
  │   Results: [B, 128] per level → concatenate → [B, 512]
  │
  ├─► Pyramid aggregation
  │   Upsample fused_feats to common size → concatenate
  │   Conv1x1 + BatchNorm + ReLU: [B, 256, H, W]
  │   GlobalAvgPool: [B, 256]
  │
  ├─► Concatenate with codebook features (if enabled)
  │   [B, 256] + [B, 512] → [B, 768]
  │
  ├─► Clinical modulation (if enabled)
  │   x = ClinicalFeatureModulator(x, clinical)
  │
  ├─► Regression head
  │   Linear(768, 256) → ReLU → Dropout(0.4)
  │   Linear(256, 128) → ReLU → Dropout(0.3)
  │   Linear(128, 1)
  │
  └─► Output: [B, 1] thickness prediction
```

**Dropout Strategy**:
- Higher dropout (0.4, 0.3) for overfitting prevention
- Applied at both clinical encoder and regressor head

---

## 2. Training Directory

### 2.1 Codebook Training: `training/CodebookTraining/train_hierarchical_residual.py`

**Purpose**: Pretrains HierarchicalResidualVQVAE

**Key Functions**:

#### `get_args()`
Command-line argument parser.

**Arguments**:
```
Model training:
  --epochs 50
  --batch_size 16
  --lr 1e-4
  --device 'cuda'
  --save_dir 'd:\eyes data\lab\hierarchical_residual'

Loss weights:
  --alpha1 1.0   # Stage 0 weight
  --alpha2 1.0   # Stage 1 weight
  --alpha3 1.0   # Stage 2 weight
  --beta 2.0     # Final recon weight
  --lambda_ssim 0.2       # SSIM loss weight
  --lambda_contrast 0.1   # Contrastive loss weight
  --lambda_token 0.05     # Token alignment weight
  --faf_weight 3.0        # FAF modality balance

Data paths:
  --aux_root 'd:\eyes data\baseline\figures'
  --aux_csv 'd:\eyes data\baseline\processed_data\processed_data.csv'
  --main_root 'd:\eyes data\d'
  --main_csv 'd:\eyes data\PatientInfo.csv'
```

#### `compute_stage_loss(recon, target, commit_loss, args)`
Calculates loss for single stage.

**Formula**:
```
L_stage = MSE(recon, target) + λ_ssim·SSIM_loss(recon, target) + L_commit
```

#### `compute_hierarchical_loss(results_cf, results_faf, cf, faf, args)`
Calculates full hierarchical loss.

**Components**:
1. **Stage losses**: L1, L2, L3 for each stage (CF + FAF separate)
2. **Final recon**: MSE between final reconstructions and targets
3. **Contrastive**: Average NT-Xent across all stages
4. **Token alignment**: Average KL divergence across quantizers
5. **Modality balance**: FAF weighted 3× higher

**Total Loss**:
```
L = α1·(L1_cf + faf_weight·L1_faf)
  + α2·(L2_cf + faf_weight·L2_faf)
  + α3·(L3_cf + faf_weight·L3_faf)
  + β·(L_final_cf + faf_weight·L_final_faf)
  + λ_contrast·L_contrast
  + λ_token·L_token
```

**Training Loop**:
```python
for epoch in range(epochs):
    # Forward pass for both modalities
    results_cf = model(cf_batch)
    results_faf = model(faf_batch)
    
    # Compute loss
    loss = compute_hierarchical_loss(...)
    
    # Backward
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    # Log metrics
    print(f"Epoch {epoch}: Loss={loss:.4f}, ...")
```

---

### 2.2 Main Task Training: `training/Main Task Training/train_codebook_enhanced_siamese.py`

**Purpose**: Trains CodebookEnhancedSiameseNet with optional clinical features

**Configuration Flags**:
```python
USE_CODEBOOK_ATTN = True  # Enable cross-attention
USE_CLINICAL = True       # Enable FiLM modulation
```

**Setup Functions**:

#### `load_and_preprocess_clinical_data(csv_path)`
Processes clinical metadata.

**Processing**:
1. Load CSV with columns: name, gender, age, spherical_equivalent, etc.
2. Encode gender: 'k' (kadin/female) → 0, 'e' (erkek/male) → 1
3. Normalize continuous features:
   - age_norm = (age - mean) / std
   - se_norm = (se - mean) / std
4. Build dictionary: (name, laterality) → [gender_encoded, age_norm, se_norm]

**Returns**:
```python
clinical_dict: {(name, laterality): [g, a, s]}
clinical_stats: {'sex_mean': ..., 'sex_std': ...}
```

#### `get_clinical_features(batch, clinical_dict)`
Extracts clinical features for batch.

**Process**:
1. For each sample in batch, lookup (name, laterality) in dict
2. If found, use stored values; else use [0, 0, 0]
3. Stack into tensor [B, 3]

**Training Loop**:
```python
for epoch in range(100):
    # Train phase
    model.train()
    for batch in train_loader:
        cf = batch['cf'].to(device)
        faf = batch['faf'].to(device)
        target = normalize(batch['thickness'])
        
        if USE_CLINICAL:
            clinical = get_clinical_features(batch, clinical_dict)
            pred = model(cf, faf, clinical)
        else:
            pred = model(cf, faf)
        
        loss = MSELoss(pred, target)
        loss.backward()
        optimizer.step()
    
    # Validation phase
    model.eval()
    with torch.no_grad():
        for batch in val_loader:
            # Similar forward pass
            # Compute MAE, MSE metrics
            # Track best model
```

**Training Details**:
- Optimizer: AdamW with weight_decay=5e-4
- Scheduler: CosineAnnealingWarmRestarts (T_0=10, T_mult=2)
- Gradient clipping: 1.0
- Early stopping: Track best MSE on validation set

---

## 3. Datasets Directory

### 3.1 Baseline Dataset: `datasets/dataset_master.py`

#### `class RetinaCFFAFDataset(Dataset)`
PyTorch Dataset for CF-FAF image pairs with thickness labels.

**Constructor Args**:
- `image_root`: Path to patient folders
- `patient_info_csv`: CSV with metadata
- `cf_transform`: Image augmentation for CF
- `faf_transform`: Image augmentation for FAF

**Data Structure**:
```
image_root/
  ├── Patient_Name_OD/
  │   ├── cf_image_1.jpg
  │   └── faf_image_1.jpg
  ├── Patient_Name_OS/
  │   ├── cf_image_2.jpg
  │   └── faf_image_2.jpg
  └── ...

patient_info_csv columns:
  name, laterality (OD/OS), subfoveal_thickness, 
  gender (k/e), age, spherical_equivalent
```

**Key Methods**:

#### `_build_index(csv_path)`
Indexes valid samples.

**Process**:
1. Load CSV and normalize patient names
2. Scan image directories
3. Match folder name to CSV entry
4. Validate: both CF and FAF images exist, thickness label present
5. Store paths and metadata

**Name Normalization**:
- Lowercase and strip whitespace
- Handle special Turkish characters (NAME_ALIAS dict)
- Extract laterality from last folder token (OD/OS)

#### `__getitem__(idx)`
Returns single sample.

**Returns**:
```python
{
  'cf': tensor([3, 224, 224]),           # CF image
  'faf': tensor([1, 224, 224]),          # FAF image (grayscale)
  'thickness': tensor(scalar),            # Target value
  'clinical': tensor([3]),                # [gender, age, SE]
  'name': str,                            # Patient identifier
  'laterality': str                       # 'od' or 'os'
}
```

---

## Summary

| File | Purpose | Key Classes | Inputs | Outputs |
|------|---------|-------------|--------|---------|
| hier_res_vqvae.py | Codebook learning | HierarchicalResidualVQVAE | Images [B,C,H,W] | Reconstructions + Codebook |
| cf_faf_siamese_efficientnet_fpn.py | Feature extraction | FPNEfficientNetB0MultiLevel | Images [B,3,224,224] | Multi-scale features |
| codebook_enhanced_siamese.py | Main task + codebook | CodebookEnhancedSiameseNet | Images + Clinical | Predictions [B,1] |
| train_hierarchical_residual.py | Codebook pretraining | Training loop | CF + FAF images | Pretrained weights |
| train_codebook_enhanced_siamese.py | Main task training | Training loop | Images + Labels | Trained model |
| dataset_master.py | Data loading | RetinaCFFAFDataset | File paths + CSV | Batches of samples |

