"""
训练层次化ResidualVQ-VAE：多模态共享码本
损失：MSE + SSIM + 对比学习 + Token对齐 + Commit
"""
import os
import sys
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lab.hier_res_vqvae import (
    HierarchicalResidualVQVAE, ssim_loss,
    compute_contrastive_loss, token_distribution_alignment
)
from lab.mixed_dataset import MixedCFFAFDataset, MixedBatchSampler


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--save_dir', type=str, default=r'd:\eyes data\lab\hierarchical_residual')
    
    # Loss权重
    parser.add_argument('--alpha1', type=float, default=1.0)
    parser.add_argument('--alpha2', type=float, default=1.0)
    parser.add_argument('--alpha3', type=float, default=1.0)
    parser.add_argument('--beta', type=float, default=2.0)
    parser.add_argument('--lambda_ssim', type=float, default=0.2)
    parser.add_argument('--lambda_contrast', type=float, default=0.1)
    parser.add_argument('--lambda_token', type=float, default=0.05)
    parser.add_argument('--faf_weight', type=float, default=3.0)
    
    parser.add_argument('--aux_root', type=str, default=r'd:\eyes data\baseline\figures')
    parser.add_argument('--aux_csv', type=str, default=r'd:\eyes data\baseline\processed_data\processed_data.csv')
    parser.add_argument('--main_root', type=str, default=r'd:\eyes data\d')
    parser.add_argument('--main_csv', type=str, default=r'd:\eyes data\PatientInfo.csv')
    
    return parser.parse_args()


def compute_stage_loss(recon, target, commit_loss, args):
    """单阶段损失：MSE + SSIM + Commit"""
    loss_mse = F.mse_loss(recon, target)
    loss_ssim = ssim_loss(recon, target)
    return loss_mse + args.lambda_ssim * loss_ssim + commit_loss.mean()


def compute_hierarchical_loss(results_cf, results_faf, cf, faf, args):
    """层次化损失"""
    recons_cf = results_cf['recons']
    recons_faf = results_faf['recons']
    commit_cf = results_cf['commit_losses']
    commit_faf = results_faf['commit_losses']
    
    # 各阶段损失
    loss1_cf = compute_stage_loss(recons_cf[0], cf, commit_cf[0], args)
    loss2_cf = compute_stage_loss(recons_cf[1], cf, commit_cf[1], args)
    loss3_cf = compute_stage_loss(recons_cf[2], cf, commit_cf[2], args)
    
    loss1_faf = compute_stage_loss(recons_faf[0], faf, commit_faf[0], args) * args.faf_weight
    loss2_faf = compute_stage_loss(recons_faf[1], faf, commit_faf[1], args) * args.faf_weight
    loss3_faf = compute_stage_loss(recons_faf[2], faf, commit_faf[2], args) * args.faf_weight
    
    # 最终重建损失
    final_cf = F.mse_loss(recons_cf[-1], cf)
    final_faf = F.mse_loss(recons_faf[-1], faf) * args.faf_weight
    
    # 对比学习（每个阶段）
    loss_contrast = 0
    for z_cf, z_faf in zip(results_cf['z_qs'], results_faf['z_qs']):
        loss_contrast += compute_contrastive_loss(z_cf, z_faf)
    loss_contrast = loss_contrast / 3 * args.lambda_contrast
    
    # Token对齐（每个阶段）
    loss_token = 0
    for idx_cf, idx_faf in zip(results_cf['indices'], results_faf['indices']):
        loss_token += token_distribution_alignment(
            idx_cf, idx_faf, 
            num_embeddings=1024, 
            num_quantizers=4
        )
    loss_token = loss_token / 3 * args.lambda_token
    
    # 总损失
    total_loss = (
        args.alpha1 * (loss1_cf + loss1_faf) +
        args.alpha2 * (loss2_cf + loss2_faf) +
        args.alpha3 * (loss3_cf + loss3_faf) +
        args.beta * (final_cf + final_faf) +
        loss_contrast + loss_token
    )
    
    return total_loss, {
        'loss1_cf': loss1_cf.item(),
        'loss2_cf': loss2_cf.item(),
        'loss3_cf': loss3_cf.item(),
        'loss1_faf': loss1_faf.item(),
        'loss2_faf': loss2_faf.item(),
        'loss3_faf': loss3_faf.item(),
        'final_cf': final_cf.item(),
        'final_faf': final_faf.item(),
        'contrast': loss_contrast.item(),
        'token': loss_token.item(),
        'total': total_loss.item()
    }


def train_epoch(model_cf, model_faf, dataloader, optimizer, args):
    model_cf.train()
    model_faf.train()
    losses = {}
    
    pbar = tqdm(dataloader, desc='Training')
    
    for batch in pbar:
        cf_list = batch['cf']
        faf_list = batch['faf']
        types = batch['data_type']
        
        main_idx = [i for i, t in enumerate(types) if t == 'main']
        
        if not main_idx:
            continue
        
        # 只用配对数据
        cf_batch = torch.stack([cf_list[i] for i in main_idx]).to(args.device)
        faf_batch = torch.stack([faf_list[i] for i in main_idx]).to(args.device)
        
        results_cf = model_cf(cf_batch)
        results_faf = model_faf(faf_batch)
        
        loss, loss_dict = compute_hierarchical_loss(results_cf, results_faf, cf_batch, faf_batch, args)
        
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(model_cf.parameters()) + list(model_faf.parameters()), 1.0
        )
        optimizer.step()
        
        for k, v in loss_dict.items():
            if k not in losses:
                losses[k] = []
            losses[k].append(v)
        
        pbar.set_postfix({'total': f'{loss_dict["total"]:.4f}', 'final_cf': f'{loss_dict["final_cf"]:.4f}'})
    
    return {k: np.mean(v) for k, v in losses.items()}


def main():
    args = get_args()
    
    print("="*60)
    print("训练层次化ResidualVQ-VAE（多模态共享码本）")
    print(f"Loss权重: α₁={args.alpha1}, α₂={args.alpha2}, α₃={args.alpha3}, β={args.beta}")
    print(f"SSIM={args.lambda_ssim}, Contrast={args.lambda_contrast}, Token={args.lambda_token}")
    print("="*60)
    
    os.makedirs(args.save_dir, exist_ok=True)
    
    # 数据
    dataset = MixedCFFAFDataset(args.aux_csv, args.aux_root, args.main_root, args.main_csv)
    sampler = MixedBatchSampler(
        aux_size=len(dataset.aux_samples),
        main_size=len(dataset.main_samples),
        batch_size=args.batch_size,
        main_ratio=0.5
    )
    dataloader = DataLoader(dataset, batch_sampler=sampler, num_workers=4, pin_memory=True)
    
    # 模型
    model_cf = HierarchicalResidualVQVAE(in_ch=3).to(args.device)
    model_faf = HierarchicalResidualVQVAE(in_ch=1).to(args.device)
    
    # 优化器
    optimizer = torch.optim.AdamW(
        list(model_cf.parameters()) + list(model_faf.parameters()),
        lr=args.lr
    )
    
    # 训练
    best_loss = float('inf')
    for epoch in range(args.epochs):
        loss_dict = train_epoch(model_cf, model_faf, dataloader, optimizer, args)
        
        print(f"Epoch {epoch+1}/{args.epochs}:")
        print(f"  Total={loss_dict['total']:.4f}, Final_CF={loss_dict['final_cf']:.4f}, Final_FAF={loss_dict['final_faf']:.4f}")
        print(f"  Contrast={loss_dict['contrast']:.4f}, Token={loss_dict['token']:.4f}")
        
        if loss_dict['total'] < best_loss:
            best_loss = loss_dict['total']
            torch.save({
                'epoch': epoch,
                'model_cf': model_cf.state_dict(),
                'model_faf': model_faf.state_dict(),
                'loss': best_loss,
                'loss_dict': loss_dict,
            }, os.path.join(args.save_dir, 'best.pth'))
            print(f"  ✓ 保存最佳模型")
    
    print("\n训练完成！")


if __name__ == "__main__":
    main()

