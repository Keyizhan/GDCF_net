"""
分析脚本：理解每个样本如何由码本组成

该脚本将展示：
1. 加载训练好的码本模型
2. 输入图像经过 HierarchicalResidualVQVAE 后的量化过程
3. indices 的结构（每个 stage、每个 quantizer 的索引）
4. 如何从 indices 访问 codebook embeddings
5. 量化后的特征向量 z_q 的结构
6. 码本使用统计和分布
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.codebook.hier_res_vqvae import HierarchicalResidualVQVAE


def get_args():
    parser = argparse.ArgumentParser(description='分析训练好的码本模型')
    parser.add_argument('--model_path', type=str, 
                       default=r'd:\eyes data\lab\hierarchical_residual\best.pth',
                       help='训练好的模型路径')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                       help='设备 (cuda/cpu)')
    parser.add_argument('--batch_size', type=int, default=2,
                       help='分析时的批次大小')
    return parser.parse_args()


def load_trained_models(model_path, device):
    """加载训练好的模型"""
    print(f"\n[加载模型] 从 {model_path} 加载...")
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型文件不存在: {model_path}")
    
    checkpoint = torch.load(model_path, map_location=device)
    
    # 创建模型
    model_cf = HierarchicalResidualVQVAE(in_ch=3, latent_dim=256, num_embeddings=1024, num_quantizers=4)
    model_faf = HierarchicalResidualVQVAE(in_ch=1, latent_dim=256, num_embeddings=1024, num_quantizers=4)
    
    # 加载权重
    if 'model_cf' in checkpoint:
        model_cf.load_state_dict(checkpoint['model_cf'])
        print("  [OK] 已加载 model_cf")
    else:
        print("  [WARN] 未找到 model_cf，使用随机初始化")
    
    if 'model_faf' in checkpoint:
        model_faf.load_state_dict(checkpoint['model_faf'])
        print("  [OK] 已加载 model_faf")
    else:
        print("  [WARN] 未找到 model_faf，使用随机初始化")
    
    model_cf.to(device).eval()
    model_faf.to(device).eval()
    
    # 打印训练信息
    if 'epoch' in checkpoint:
        print(f"  - 训练轮次: {checkpoint['epoch'] + 1}")
    if 'loss' in checkpoint:
        print(f"  - 最佳损失: {checkpoint['loss']:.4f}")
    
    return model_cf, model_faf


def visualize_stage0_indices(indices_matrix, save_path=None):
    """
    可视化 Stage 0 (7x7) 的4个quantizer索引矩阵
    
    Args:
        indices_matrix: [7, 7, 4] 的numpy数组
        save_path: 保存路径，如果为None则显示
    """
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    fig.suptitle('Stage 0 (7x7) Codebook Indices - 4 Quantizers', fontsize=14, fontweight='bold')
    
    for q_idx in range(4):
        ax = axes[q_idx]
        quantizer_indices = indices_matrix[:, :, q_idx]  # [7, 7]
        
        # 绘制热力图
        im = ax.imshow(quantizer_indices, cmap='viridis', aspect='auto')
        ax.set_title(f'Quantizer {q_idx}\nIndex Range: [{quantizer_indices.min()}, {quantizer_indices.max()}]', 
                    fontsize=10)
        ax.set_xlabel('Width')
        ax.set_ylabel('Height')
        
        # 添加颜色条
        plt.colorbar(im, ax=ax, label='Codebook Index')
        
        # 在每个格子中显示索引值
        for i in range(7):
            for j in range(7):
                text = ax.text(j, i, int(quantizer_indices[i, j]),
                             ha="center", va="center", color="white", fontsize=8, fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"\n可视化结果已保存到: {save_path}")
    else:
        plt.show()
    
    plt.close()


def analyze_codebook_composition(args):
    """
    输出每个样本的码本索引矩阵表示
    """
    device = torch.device(args.device)
    
    # 加载模型
    model_cf, model_faf = load_trained_models(args.model_path, device)
    
    # 创建测试输入
    batch_size = args.batch_size
    x_cf = torch.randn(batch_size, 3, 224, 224).to(device)
    
    # 前向传播
    with torch.no_grad():
        results_cf = model_cf(x_cf)
    
    indices_list = results_cf['indices']
    
    # 输出每个样本的码本索引矩阵
    print("\n" + "=" * 80)
    print("每个样本的码本索引矩阵表示:")
    print("=" * 80)
    
    for sample_idx in range(batch_size):
        print(f"\n样本 {sample_idx + 1}:")
        print("-" * 80)
        
        for stage_idx in range(len(indices_list)):
            indices = indices_list[stage_idx]
            
            # 提取当前样本的索引矩阵
            if isinstance(indices, torch.Tensor) and len(indices.shape) == 4:
                if indices.shape[-1] == model_cf.num_quantizers:
                    # [B, H, W, num_quantizers]
                    sample_indices = indices[sample_idx].cpu().numpy()  # [H, W, 4]
                elif indices.shape[1] == model_cf.num_quantizers:
                    # [B, num_quantizers, H, W]
                    sample_indices = indices[sample_idx].permute(1, 2, 0).cpu().numpy()  # [H, W, 4]
                else:
                    continue
            elif isinstance(indices, (list, tuple)):
                # 如果是列表/元组，每个元素是一个 quantizer 的索引 [B, H, W]
                h, w = indices[0].shape[1], indices[0].shape[2]
                sample_indices = np.zeros((h, w, len(indices)), dtype=np.int64)
                for q_idx, idx_tensor in enumerate(indices):
                    sample_indices[:, :, q_idx] = idx_tensor[sample_idx].cpu().numpy()
            else:
                continue
            
            print(f"\n  Stage {stage_idx} 索引矩阵: shape={sample_indices.shape}")
            
            # 如果是 Stage 0 (7x7)，进行可视化
            if stage_idx == 0 and sample_indices.shape[0] == 7 and sample_indices.shape[1] == 7:
                save_path = f"stage0_sample{sample_idx+1}_visualization.png"
                visualize_stage0_indices(sample_indices, save_path)
            
            print(f"    矩阵内容 (完整):")
            print(f"    {sample_indices.tolist()}")


if __name__ == "__main__":
    try:
        args = get_args()
        analyze_codebook_composition(args)
    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()
        print("\n提示:")
        print("  1. 确保模型路径正确")
        print("  2. 可能需要安装 vector-quantize-pytorch: pip install vector-quantize-pytorch")
        print("  3. 使用 --model_path 指定模型路径")


