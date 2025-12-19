"""训练码本增强的Siamese网络"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import sys
import os
import pandas as pd
import numpy as np
from pathlib import Path

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)
sys.path.insert(0, r'd:\eyes data\1')

from dataset_cf_faf import RetinaCFFAFDataset, _norm_name, NAME_ALIAS
import torchvision.transforms as T
from models.maintask.cf_faf_siamese_efficientnet_fpn import FPNEfficientNetB0MultiLevel, CF_FAF_EffB0FPN_SiameseNet
from models.maintask.codebook_enhanced_siamese import CodebookEnhancedSiameseNet

# ==================== 配置 ====================
class Config:
    USE_CODEBOOK_ATTN = True
    USE_CLINICAL = True
    BATCH_SIZE = 16
    NUM_EPOCHS = 100
    BASE_LR = 1e-3
    WEIGHT_DECAY = 1e-4
    T_0 = 5
    
    MAIN_ROOT = r'd:\eyes data\d'
    MAIN_CSV = r'd:\eyes data\PatientInfo.csv'
    CLINICAL_CSV = r'D:\rush_JBHI\PatientInfo.csv'
    SAVE_DIR = r'd:\rush_JBHI'
    
    CODEBOOK_DIR = Path(__file__).resolve().parents[2] / "datasets" / "codebook_matrices"
    CF_CODEBOOK_DIR = CODEBOOK_DIR / "CF"
    FAF_CODEBOOK_DIR = CODEBOOK_DIR / "FAF"
    
    STAGE_SHAPES = {"stage_0": (4, 7, 7), "stage_1": (4, 14, 14), "stage_2": (4, 28, 28)}

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ==================== 工具函数 ====================
def build_codebook_lookup(main_root: str, main_csv: str):
    """构建 (name_norm, laterality) -> npz路径 的映射表"""
    df = pd.read_csv(main_csv)
    if "sex" in df.columns:
        df = df.rename(columns={"sex": "age"})
    df["name_norm"] = df["name"].apply(_norm_name)
    df["laterality"] = df["laterality"].astype(str).str.lower().str.strip()
    key_to_row = {(row["name_norm"], row["laterality"]): i for i, row in df.iterrows()}
    
    lookup, sample_idx = {}, 0
    for entry in sorted(os.scandir(main_root), key=lambda e: e.name):
        if not entry.is_dir():
            continue
        parts = entry.name.strip().split()
        if len(parts) < 2 or parts[-1].lower() not in {"od", "os"}:
            continue
        
        laterality = parts[-1].lower()
        name_norm = NAME_ALIAS.get(_norm_name(" ".join(parts[:-1])), _norm_name(" ".join(parts[:-1])))
        if (name_norm, laterality) in key_to_row:
            npz_name = f"sample_{sample_idx:04d}.npz"
            cf_npz, faf_npz = Config.CF_CODEBOOK_DIR / npz_name, Config.FAF_CODEBOOK_DIR / npz_name
            if cf_npz.exists() and faf_npz.exists():
                lookup[(name_norm, laterality)] = {"cf": cf_npz, "faf": faf_npz}
            sample_idx += 1
    return lookup

def load_codebook_tensors(npz_path: Path):
    """加载单个样本的三层码本矩阵"""
    data = np.load(npz_path)
    return {stage: torch.from_numpy(arr).permute(2, 0, 1) for stage, arr in data.items()}

def build_codebook_batch(names, lateralities, lookup, device):
    """构建batch的码本矩阵"""
    zeros_like = lambda s: torch.zeros(Config.STAGE_SHAPES[s])
    cf_batch = {s: [] for s in Config.STAGE_SHAPES}
    faf_batch = {s: [] for s in Config.STAGE_SHAPES}
    
    for name, lat in zip(names, lateralities):
        key = (NAME_ALIAS.get(_norm_name(name), _norm_name(name)), str(lat).lower().strip())
        paths = lookup.get(key)
        if paths:
            cf_t, faf_t = load_codebook_tensors(paths["cf"]), load_codebook_tensors(paths["faf"])
        else:
            cf_t = faf_t = {s: zeros_like(s) for s in Config.STAGE_SHAPES}
        for stage in Config.STAGE_SHAPES:
            cf_batch[stage].append(cf_t[stage])
            faf_batch[stage].append(faf_t[stage])
    
    return (
        {s: torch.stack(cf_batch[s]).to(device) for s in Config.STAGE_SHAPES},
        {s: torch.stack(faf_batch[s]).to(device) for s in Config.STAGE_SHAPES}
    )

def load_clinical_data(csv_path):
    """加载并预处理临床数据"""
    df = pd.read_csv(csv_path)
    df['gender_encoded'] = df['gender'].map({'k': 0, 'e': 1}).fillna(0)
    sex_mean, sex_std = df['sex'].mean(), df['sex'].std()
    se_mean, se_std = df['spherical equivalent'].mean(), df['spherical equivalent'].std()
    df['sex_norm'] = (df['sex'] - sex_mean) / (sex_std + 1e-8)
    df['se_norm'] = (df['spherical equivalent'] - se_mean) / (se_std + 1e-8)
    return {
        (row['name'], row['laterality']): [row['gender_encoded'], row['sex_norm'], row['se_norm']]
        for _, row in df.iterrows()
    }

def get_clinical_features(batch, clinical_dict):
    """从batch中提取临床特征"""
    keys = [(batch['name'][i], batch['laterality'][i]) for i in range(len(batch['name']))]
    return torch.tensor([clinical_dict.get(k, [0.0, 0.0, 0.0]) for k in keys], dtype=torch.float32)

def prepare_batch(batch, clinical_dict, codebook_lookup, mean, std, is_train=True):
    """准备batch数据"""
    cf = batch['cf'].to(device)
    faf = batch['faf'].to(device)
    target = batch['thickness'].to(device)
    if is_train:
        target = ((target - mean.to(device)) / std.to(device)).unsqueeze(1)
    
    clinical = get_clinical_features(batch, clinical_dict).to(device) if Config.USE_CLINICAL else None
    codebook_cf, codebook_faf = build_codebook_batch(batch['name'], batch['laterality'], codebook_lookup, device)
    return cf, faf, target, clinical, codebook_cf, codebook_faf

# ==================== 数据加载 ====================
print("[*] 加载数据...")
clinical_dict = load_clinical_data(Config.CLINICAL_CSV)
print(f"[OK] 临床数据: {len(clinical_dict)} 条")

transform = T.Compose([T.Resize((224, 224)), T.ToTensor()])
dataset = RetinaCFFAFDataset(Config.MAIN_ROOT, Config.MAIN_CSV, transform, transform)
codebook_lookup = build_codebook_lookup(Config.MAIN_ROOT, Config.MAIN_CSV)
print(f"[OK] 码本映射: {len(codebook_lookup)} 条")

train_size = int(0.8 * len(dataset))
train_set, val_set = torch.utils.data.random_split(dataset, [train_size, len(dataset) - train_size])
train_loader = DataLoader(train_set, batch_size=Config.BATCH_SIZE, shuffle=True, num_workers=0)
val_loader = DataLoader(val_set, batch_size=Config.BATCH_SIZE, shuffle=False, num_workers=0)

thicknesses = torch.tensor([dataset[i]['thickness'] for i in range(len(dataset))])
mean, std = thicknesses.mean(), thicknesses.std()

# ==================== 模型构建 ====================
fpn_backbone = FPNEfficientNetB0MultiLevel()
if Config.USE_CODEBOOK_ATTN or Config.USE_CLINICAL:
    model = CodebookEnhancedSiameseNet(
        fpn_backbone=fpn_backbone, num_levels=4, fpn_channels=128,
        agg_channels=256, reg_hidden_dim=256,
        use_codebook_attn=Config.USE_CODEBOOK_ATTN,
        use_clinical=Config.USE_CLINICAL, clinical_dim=3
    ).to(device)
    features = [("Codebook" if Config.USE_CODEBOOK_ATTN else None), ("Clinical" if Config.USE_CLINICAL else None)]
    print(f"[OK] 模型: CodebookEnhancedSiameseNet ({'+'.join(f for f in features if f)})")
else:
    model = CF_FAF_EffB0FPN_SiameseNet(
        fpn_backbone=fpn_backbone, num_levels=4, fpn_channels=128,
        agg_channels=256, reg_hidden_dim=256
    ).to(device)
    print(f"[OK] 模型: CF_FAF_EffB0FPN_SiameseNet (Baseline)")

# ==================== 训练配置 ====================
criterion = nn.MSELoss()
optimizer = optim.AdamW(model.parameters(), lr=Config.BASE_LR, weight_decay=Config.WEIGHT_DECAY)
scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=Config.T_0, T_mult=1)

# ==================== 训练循环 ====================
best_mse = float('inf')
for epoch in range(Config.NUM_EPOCHS):
    # Train
    model.train()
    train_loss = 0
    for batch in train_loader:
        cf, faf, target, clinical, codebook_cf, codebook_faf = prepare_batch(
            batch, clinical_dict, codebook_lookup, mean, std, is_train=True
        )
        pred = model(cf, faf, clinical, codebook_cf, codebook_faf)
        loss = criterion(pred, target)
        
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        train_loss += loss.item()
    
    # Val
    model.eval()
    val_preds, val_targets = [], []
    with torch.no_grad():
        for batch in val_loader:
            cf, faf, target, clinical, codebook_cf, codebook_faf = prepare_batch(
                batch, clinical_dict, codebook_lookup, mean, std, is_train=False
            )
            pred = model(cf, faf, clinical, codebook_cf, codebook_faf)
            val_preds.append(pred.squeeze().cpu() * std + mean)
            val_targets.append(target.cpu())
    
    val_preds, val_targets = torch.cat(val_preds), torch.cat(val_targets)
    mse = ((val_preds - val_targets) ** 2).mean().item()
    mae = (val_preds - val_targets).abs().mean().item()
    
    print(f"Epoch {epoch+1}: Train={train_loss/len(train_loader):.4f}, Val MSE={mse:.2f}, MAE={mae:.2f}, LR={optimizer.param_groups[0]['lr']:.6f}")
    
    if mse < best_mse:
        best_mse = mse
        save_name = 'codebook_clinical_best.pth' if Config.USE_CLINICAL else 'codebook_best.pth'
        torch.save(model.state_dict(), os.path.join(Config.SAVE_DIR, save_name))
        print(f"  [OK] 保存最佳模型 MSE={best_mse:.2f}")

print(f"\n最佳 MSE: {best_mse:.2f}")
