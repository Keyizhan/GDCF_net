"""码本 + MLP + Cross Attention 预测"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, r'd:\eyes data\1')

from lab.hier_res_vqvae import HierarchicalResidualVQVAE
from dataset_cf_faf import RetinaCFFAFDataset
import torchvision.transforms as T

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 提取码本特征
def extract_codebook_features(dataset, model_cf, model_faf):
    X_cf, X_faf, y = [], [], []
    for idx in range(len(dataset)):
        sample = dataset[idx]
        with torch.no_grad():
            cf_out = model_cf(sample['cf'].unsqueeze(0).to(device))
            faf_out = model_faf(sample['faf'].unsqueeze(0).to(device))
            
            cf_feat = torch.cat([s.flatten() for s in cf_out['indices']]).cpu()
            faf_feat = torch.cat([s.flatten() for s in faf_out['indices']]).cpu()
            
            X_cf.append(cf_feat)
            X_faf.append(faf_feat)
            y.append(sample['thickness'])
        
        if (idx + 1) % 50 == 0:
            print(f"  {idx+1}/{len(dataset)}")
    
    return torch.stack(X_cf), torch.stack(X_faf), torch.tensor(y)

# 改进模型：更简单的架构
class CodebookCrossAttentionMLP(nn.Module):
    def __init__(self, cf_dim, faf_dim, embed_dim=128, num_heads=4):
        super().__init__()
        # 降维
        self.cf_embed = nn.Sequential(
            nn.Linear(cf_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU()
        )
        self.faf_embed = nn.Sequential(
            nn.Linear(faf_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU()
        )

        # Cross Attention
        self.cross_attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=0.2, batch_first=True)
        self.norm = nn.LayerNorm(embed_dim)

        # MLP
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1)
        )

    def forward(self, cf, faf):
        cf_emb = self.cf_embed(cf.float()).unsqueeze(1)  # [B, 1, D]
        faf_emb = self.faf_embed(faf.float()).unsqueeze(1)

        # Cross attention: CF attends to FAF
        attn_out, _ = self.cross_attn(cf_emb, faf_emb, faf_emb)
        attn_out = self.norm(attn_out + cf_emb)  # 残差连接

        out = self.mlp(attn_out.squeeze(1))
        return out

# 加载VQ-VAE
checkpoint = torch.load(r'd:\eyes data\lab\hierarchical_residual\best.pth', map_location=device)
model_cf = HierarchicalResidualVQVAE(in_ch=3, latent_dim=256, num_embeddings=1024, num_quantizers=4).to(device)
model_faf = HierarchicalResidualVQVAE(in_ch=1, latent_dim=256, num_embeddings=1024, num_quantizers=4).to(device)
model_cf.load_state_dict(checkpoint['model_cf'])
model_faf.load_state_dict(checkpoint['model_faf'])
model_cf.eval()
model_faf.eval()

# 加载数据
transform = T.Compose([T.Resize((224, 224)), T.ToTensor()])
dataset = RetinaCFFAFDataset(
    image_root=r'd:\eyes data\d',
    patient_info_csv=r'd:\eyes data\PatientInfo.csv',
    cf_transform=transform,
    faf_transform=transform
)

print("提取特征...")
X_cf, X_faf, y = extract_codebook_features(dataset, model_cf, model_faf)

# 归一化
y_mean, y_std = y.mean(), y.std()
y_norm = (y - y_mean) / y_std

# 划分
train_size = int(0.8 * len(X_cf))
X_cf_train, X_cf_test = X_cf[:train_size], X_cf[train_size:]
X_faf_train, X_faf_test = X_faf[:train_size], X_faf[train_size:]
y_train, y_test = y_norm[:train_size], y_norm[train_size:]
y_test_real = y[train_size:]

# 模型
model = CodebookCrossAttentionMLP(X_cf.shape[1], X_faf.shape[1]).to(device)
criterion = nn.MSELoss()
optimizer = optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-2)  # 更强正则化
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)

# 训练
print("\n训练...")
best_mse = float('inf')
patience = 0
for epoch in range(500):
    model.train()
    optimizer.zero_grad()
    pred = model(X_cf_train.to(device), X_faf_train.to(device))
    loss = criterion(pred.squeeze(), y_train.to(device))
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

    if (epoch + 1) % 10 == 0:
        model.eval()
        with torch.no_grad():
            pred_test = model(X_cf_test.to(device), X_faf_test.to(device))
            pred_real = pred_test.squeeze().cpu() * y_std + y_mean
            mse = ((pred_real - y_test_real) ** 2).mean().item()
            print(f"Epoch {epoch+1}: Train Loss={loss.item():.4f}, Test MSE={mse:.2f}")

            scheduler.step(mse)

            if mse < best_mse:
                best_mse = mse
                patience = 0
                torch.save(model.state_dict(), r'd:\rush_JBHI\lab\codebook_mlp_attn_best.pth')
                print(f"  ✓ 保存最佳模型 MSE={best_mse:.2f}")
            else:
                patience += 1
                if patience >= 50:
                    print("早停")
                    break

# 加载最佳模型评估
model.load_state_dict(torch.load(r'd:\rush_JBHI\lab\codebook_mlp_attn_best.pth'))
model.eval()
with torch.no_grad():
    pred_test = model(X_cf_test.to(device), X_faf_test.to(device))
    pred_real = pred_test.squeeze().cpu() * y_std + y_mean
    mse = ((pred_real - y_test_real) ** 2).mean().item()
    mae = (pred_real - y_test_real).abs().mean().item()

print(f"\n{'='*60}")
print(f"最佳模型 MSE: {mse:.2f}")
print(f"最佳模型 MAE: {mae:.2f}")
print(f"最佳模型 RMSE: {np.sqrt(mse):.2f}")
print(f"{'='*60}")

