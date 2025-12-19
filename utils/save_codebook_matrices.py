"""
保存CF和FAF成对数据的三层码本矩阵
"""
import os
import sys
import torch
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.codebook.hier_res_vqvae import HierarchicalResidualVQVAE
from datasets.mixed_dataset import MixedCFFAFDataset


def get_args():
    parser = argparse.ArgumentParser(description='保存码本矩阵')
    parser.add_argument('--model_path', type=str, 
                       default=r'd:\eyes data\lab\hierarchical_residual\best.pth',
                       help='训练好的模型路径')
    parser.add_argument('--save_dir', type=str, 
                       default='datasets/codebook_matrices',
                       help='保存目录')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                       help='设备')
    parser.add_argument('--batch_size', type=int, default=8,
                       help='批次大小')
    
    # 数据集路径
    parser.add_argument('--aux_csv', type=str, default=r'd:\eyes data\baseline\processed_data\processed_data.csv')
    parser.add_argument('--aux_root', type=str, default=r'd:\eyes data\baseline\figures')
    parser.add_argument('--main_root', type=str, default=r'd:\eyes data\d')
    parser.add_argument('--main_csv', type=str, default=r'd:\eyes data\PatientInfo.csv')
    
    return parser.parse_args()


def load_model(model_path, device):
    """加载训练好的模型"""
    print(f"加载模型: {model_path}")
    checkpoint = torch.load(model_path, map_location=device)
    
    model_cf = HierarchicalResidualVQVAE(in_ch=3, latent_dim=256, num_embeddings=1024, num_quantizers=4)
    model_faf = HierarchicalResidualVQVAE(in_ch=1, latent_dim=256, num_embeddings=1024, num_quantizers=4)
    
    model_cf.load_state_dict(checkpoint['model_cf'])
    model_faf.load_state_dict(checkpoint['model_faf'])
    
    model_cf.to(device).eval()
    model_faf.to(device).eval()
    
    print(f"模型加载完成 (epoch: {checkpoint.get('epoch', 'N/A')})")
    return model_cf, model_faf


def extract_indices(indices_tensor, num_quantizers=4):
    """从tensor中提取索引矩阵"""
    if isinstance(indices_tensor, torch.Tensor):
        if len(indices_tensor.shape) == 4:
            if indices_tensor.shape[-1] == num_quantizers:
                # [B, H, W, num_quantizers]
                return indices_tensor.cpu().numpy()
            elif indices_tensor.shape[1] == num_quantizers:
                # [B, num_quantizers, H, W]
                return indices_tensor.permute(0, 2, 3, 1).cpu().numpy()
    elif isinstance(indices_tensor, (list, tuple)):
        # 如果是列表/元组，每个元素是一个quantizer的索引 [B, H, W]
        batch_size = indices_tensor[0].shape[0]
        h, w = indices_tensor[0].shape[1], indices_tensor[0].shape[2]
        result = np.zeros((batch_size, h, w, len(indices_tensor)), dtype=np.int64)
        for q_idx, idx_tensor in enumerate(indices_tensor):
            result[:, :, :, q_idx] = idx_tensor.cpu().numpy()
        return result
    return None


def save_codebook_matrices(args):
    """保存所有成对数据的码本矩阵"""
    device = torch.device(args.device)
    
    # 加载模型
    model_cf, model_faf = load_model(args.model_path, device)
    
    # 加载数据集（只加载成对数据）
    print("\n加载数据集...")
    dataset = MixedCFFAFDataset(
        aux_csv_path=args.aux_csv,
        aux_figures_dir=args.aux_root,
        main_image_root=args.main_root,
        main_patient_csv=args.main_csv,
    )
    
    # 只使用成对数据（main_samples）
    paired_indices = list(range(dataset.total_aux, dataset.total_samples))
    print(f"找到 {len(paired_indices)} 对成对数据")
    
    # 创建DataLoader
    paired_dataset = torch.utils.data.Subset(dataset, paired_indices)
    dataloader = DataLoader(
        paired_dataset, 
        batch_size=args.batch_size, 
        shuffle=False, 
        num_workers=0,
        pin_memory=True
    )
    
    # 创建保存目录
    os.makedirs(args.save_dir, exist_ok=True)
    cf_dir = os.path.join(args.save_dir, 'CF')
    faf_dir = os.path.join(args.save_dir, 'FAF')
    os.makedirs(cf_dir, exist_ok=True)
    os.makedirs(faf_dir, exist_ok=True)
    
    # 处理每个batch
    sample_idx = 0
    print(f"\n开始提取码本矩阵...")
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc='Processing'):
            cf_batch = batch['cf'].to(device)
            faf_batch = batch['faf'].to(device)
            
            # 前向传播
            results_cf = model_cf(cf_batch)
            results_faf = model_faf(faf_batch)
            
            # 提取每个样本的码本矩阵
            batch_size = cf_batch.shape[0]
            
            for b in range(batch_size):
                # CF的码本矩阵
                cf_matrices = {}
                for stage_idx in range(3):
                    indices = results_cf['indices'][stage_idx]
                    indices_array = extract_indices(indices, num_quantizers=4)
                    if indices_array is not None:
                        cf_matrices[f'stage_{stage_idx}'] = indices_array[b]  # [H, W, 4]
                
                # FAF的码本矩阵
                faf_matrices = {}
                for stage_idx in range(3):
                    indices = results_faf['indices'][stage_idx]
                    indices_array = extract_indices(indices, num_quantizers=4)
                    if indices_array is not None:
                        faf_matrices[f'stage_{stage_idx}'] = indices_array[b]  # [H, W, 4]
                
                # 保存为numpy文件
                cf_path = os.path.join(cf_dir, f'sample_{sample_idx:04d}.npz')
                faf_path = os.path.join(faf_dir, f'sample_{sample_idx:04d}.npz')
                
                np.savez(cf_path, **cf_matrices)
                np.savez(faf_path, **faf_matrices)
                
                sample_idx += 1
    
    print(f"\n完成！共保存 {sample_idx} 对样本的码本矩阵")
    print(f"保存位置:")
    print(f"  - CF: {cf_dir}")
    print(f"  - FAF: {faf_dir}")
    print(f"\n每个文件包含:")
    print(f"  - stage_0: [7, 7, 4] 矩阵")
    print(f"  - stage_1: [14, 14, 4] 矩阵")
    print(f"  - stage_2: [28, 28, 4] 矩阵")


if __name__ == "__main__":
    args = get_args()
    save_codebook_matrices(args)

