"""训练码本增强的Siamese网络"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import sys
import os
import pandas as pd
import numpy as np

sys.path.insert(0, r'd:\eyes data\1')
from dataset_cf_faf import RetinaCFFAFDataset
import torchvision.transforms as T

from cf_faf_siamese_efficientnet_fpn import FPNEfficientNetB0MultiLevel, CF_FAF_EffB0FPN_SiameseNet
from codebook_enhanced_siamese import CodebookEnhancedSiameseNet

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ==================== 配置区 ====================
USE_CODEBOOK_ATTN = True  # 是否使用码本Cross Attention
USE_CLINICAL = True       # 是否使用临床特征增强 ⭐ 可开关
# ===============================================

# 临床数据预处理
def load_and_preprocess_clinical_data(csv_path):
    """
    加载并预处理临床数据
    返回: clinical_dict, clinical_stats
    """
    df = pd.read_csv(csv_path)

    # 处理 gender: k=0, e=1
    df['gender_encoded'] = df['gender'].map({'k': 0, 'e': 1}).fillna(0)

    # 计算归一化统计量
    sex_mean = df['sex'].mean()
    sex_std = df['sex'].std()
    se_mean = df['spherical equivalent'].mean()
    se_std = df['spherical equivalent'].std()

    # 归一化
    df['sex_norm'] = (df['sex'] - sex_mean) / (sex_std + 1e-8)
    df['se_norm'] = (df['spherical equivalent'] - se_mean) / (se_std + 1e-8)

    # 构建字典: (name, laterality) -> [gender, sex_norm, se_norm]
    clinical_dict = {}
    for _, row in df.iterrows():
        key = (row['name'], row['laterality'])
        clinical_dict[key] = [
            row['gender_encoded'],
            row['sex_norm'],
            row['se_norm']
        ]

    clinical_stats = {
        'sex_mean': sex_mean,
        'sex_std': sex_std,
        'se_mean': se_mean,
        'se_std': se_std
    }

    return clinical_dict, clinical_stats

# 加载临床数据
clinical_dict, clinical_stats = load_and_preprocess_clinical_data(r'D:\rush_JBHI\PatientInfo.csv')
print(f"✓ 加载临床数据: {len(clinical_dict)} 条记录")
print(f"  - Sex: mean={clinical_stats['sex_mean']:.2f}, std={clinical_stats['sex_std']:.2f}")
print(f"  - SE: mean={clinical_stats['se_mean']:.2f}, std={clinical_stats['se_std']:.2f}")

# 数据
transform = T.Compose([T.Resize((224, 224)), T.ToTensor()])
dataset = RetinaCFFAFDataset(
    image_root=r'd:\eyes data\d',
    patient_info_csv=r'd:\eyes data\PatientInfo.csv',
    cf_transform=transform,
    faf_transform=transform
)

train_size = int(0.8 * len(dataset))
train_set, val_set = torch.utils.data.random_split(dataset, [train_size, len(dataset) - train_size])
train_loader = DataLoader(train_set, batch_size=16, shuffle=True, num_workers=0)
val_loader = DataLoader(val_set, batch_size=16, shuffle=False, num_workers=0)

# 归一化参数
all_thickness = [dataset[i]['thickness'] for i in range(len(dataset))]
mean = torch.tensor(all_thickness).mean()
std = torch.tensor(all_thickness).std()

# 辅助函数：获取临床特征
def get_clinical_features(batch, clinical_dict):
    """
    从batch中提取临床特征
    返回: [B, 3] tensor
    """
    batch_size = len(batch['name'])
    clinical_feats = []

    for i in range(batch_size):
        name = batch['name'][i]
        laterality = batch['laterality'][i]
        key = (name, laterality)

        if key in clinical_dict:
            clinical_feats.append(clinical_dict[key])
        else:
            # 如果找不到，使用默认值 [0, 0, 0]
            clinical_feats.append([0.0, 0.0, 0.0])

    return torch.tensor(clinical_feats, dtype=torch.float32)

# 模型构建
fpn_backbone = FPNEfficientNetB0MultiLevel()

if USE_CODEBOOK_ATTN or USE_CLINICAL:
    # 使用增强版模型
    model = CodebookEnhancedSiameseNet(
        fpn_backbone=fpn_backbone,
        num_levels=4,
        fpn_channels=128,
        agg_channels=256,
        reg_hidden_dim=256,
        use_codebook_attn=USE_CODEBOOK_ATTN,
        use_clinical=USE_CLINICAL,
        clinical_dim=3
    ).to(device)

    model_name = "CodebookEnhancedSiameseNet"
    features = []
    if USE_CODEBOOK_ATTN:
        features.append("Codebook")
    if USE_CLINICAL:
        features.append("Clinical")
    print(f"✓ 使用增强模型: {model_name} ({'+'.join(features)})")
else:
    # 使用原始Baseline
    model = CF_FAF_EffB0FPN_SiameseNet(
        fpn_backbone=fpn_backbone,
        num_levels=4,
        fpn_channels=128,
        agg_channels=256,
        reg_hidden_dim=256
    ).to(device)
    print(f"✓ 使用原始Baseline (CF_FAF_EffB0FPN_SiameseNet)")

criterion = nn.MSELoss()
optimizer = optim.AdamW(model.parameters(), lr=5e-4, weight_decay=5e-4)  # ⭐ 增加正则化
scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)  # ⭐ 余弦退火

# 训练
best_mse = float('inf')
for epoch in range(100):
    # Train
    model.train()
    train_loss = 0
    for batch in train_loader:
        cf = batch['cf'].to(device)
        faf = batch['faf'].to(device)
        target = ((batch['thickness'].to(device) - mean.to(device)) / std.to(device)).unsqueeze(1)

        # 准备临床特征
        if USE_CLINICAL:
            clinical = get_clinical_features(batch, clinical_dict).to(device)
            pred = model(cf, faf, clinical)
        else:
            pred = model(cf, faf)

        loss = criterion(pred, target)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()  # ⭐ 余弦退火每个batch更新

        train_loss += loss.item()

    # Val
    model.eval()
    val_preds, val_targets = [], []
    with torch.no_grad():
        for batch in val_loader:
            cf = batch['cf'].to(device)
            faf = batch['faf'].to(device)
            target = batch['thickness'].to(device)

            # 准备临床特征
            if USE_CLINICAL:
                clinical = get_clinical_features(batch, clinical_dict).to(device)
                pred = model(cf, faf, clinical)
            else:
                pred = model(cf, faf)

            pred_real = pred.squeeze().cpu() * std + mean

            val_preds.append(pred_real)
            val_targets.append(target.cpu())

    val_preds = torch.cat(val_preds)
    val_targets = torch.cat(val_targets)
    mse = ((val_preds - val_targets) ** 2).mean().item()
    mae = (val_preds - val_targets).abs().mean().item()

    current_lr = optimizer.param_groups[0]['lr']
    print(f"Epoch {epoch+1}: Train Loss={train_loss/len(train_loader):.4f}, Val MSE={mse:.2f}, MAE={mae:.2f}, LR={current_lr:.6f}")

    if mse < best_mse:
        best_mse = mse
        save_name = 'codebook_clinical_best.pth' if USE_CLINICAL else 'codebook_best.pth'
        torch.save(model.state_dict(), rf'd:\rush_JBHI\{save_name}')
        print(f"  ✓ 保存最佳模型 MSE={best_mse:.2f}")

print(f"\n最佳 MSE: {best_mse:.2f}")

