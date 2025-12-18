"""层次化ResidualVQ-VAE：多模态共享码本"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from vector_quantize_pytorch import ResidualVQ


def ssim_loss(x, y, window_size=11):
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    mu_x = F.avg_pool2d(x, window_size, 1, window_size//2)
    mu_y = F.avg_pool2d(y, window_size, 1, window_size//2)
    sigma_x = F.avg_pool2d(x**2, window_size, 1, window_size//2) - mu_x**2
    sigma_y = F.avg_pool2d(y**2, window_size, 1, window_size//2) - mu_y**2
    sigma_xy = F.avg_pool2d(x*y, window_size, 1, window_size//2) - mu_x*mu_y
    ssim_map = ((2*mu_x*mu_y + C1) * (2*sigma_xy + C2)) / ((mu_x**2 + mu_y**2 + C1) * (sigma_x + sigma_y + C2))
    return 1 - ssim_map.mean()


def compute_contrastive_loss(z_cf, z_faf, temperature=0.07):
    B = z_cf.size(0)
    z_cf_flat = F.normalize(z_cf.flatten(2).mean(dim=2), dim=1)
    z_faf_flat = F.normalize(z_faf.flatten(2).mean(dim=2), dim=1)
    logits = torch.matmul(z_cf_flat, z_faf_flat.T) / temperature
    labels = torch.arange(B, device=logits.device)
    return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2


def token_distribution_alignment(indices_cf, indices_faf, num_embeddings=1024, num_quantizers=4):
    total_kl = 0
    for q in range(num_quantizers):
        hist_cf = torch.histc(indices_cf[q].float(), bins=num_embeddings, min=0, max=num_embeddings-1)
        hist_faf = torch.histc(indices_faf[q].float(), bins=num_embeddings, min=0, max=num_embeddings-1)
        p_cf = (hist_cf + 1e-8) / (hist_cf.sum() + 1e-8 * num_embeddings)
        p_faf = (hist_faf + 1e-8) / (hist_faf.sum() + 1e-8 * num_embeddings)
        total_kl += F.kl_div(p_cf.log(), p_faf, reduction='sum')
    return total_kl / num_quantizers


class StageModule(nn.Module):
    def __init__(self, in_ch, latent_dim, resolution):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_ch, 64, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(64, 128, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(128, latent_dim, 3, 1, 1),
            nn.AdaptiveAvgPool2d(resolution)
        )
        layers = []
        current_dim, current_size = latent_dim, resolution
        while current_size < 224:
            next_dim = max(16, current_dim // 2)
            layers.extend([nn.ConvTranspose2d(current_dim, next_dim, 4, 2, 1), nn.ReLU()])
            current_dim, current_size = next_dim, current_size * 2
        layers.append(nn.Conv2d(current_dim, in_ch, 3, 1, 1))
        self.decoder = nn.Sequential(*layers)
    
    def encode(self, x):
        return self.encoder(x)
    
    def decode(self, z_q):
        recon = self.decoder(z_q)
        return F.interpolate(recon, 224, mode='bilinear') if recon.shape[-1] != 224 else recon


class HierarchicalResidualVQVAE(nn.Module):
    def __init__(self, in_ch, latent_dim=256, num_embeddings=1024, num_quantizers=4):
        super().__init__()
        self.num_stages = 3
        self.num_quantizers = num_quantizers
        self.num_embeddings = num_embeddings
        
        self.stages = nn.ModuleList([
            StageModule(in_ch, latent_dim, res) for res in [7, 14, 28]
        ])
        
        self.vq = ResidualVQ(
            dim=latent_dim, num_quantizers=num_quantizers, codebook_size=num_embeddings,
            shared_codebook=True, decay=0.99, commitment_weight=0.25,
            kmeans_init=True, threshold_ema_dead_code=2.0, orthogonal_reg_weight=0.1,
            accept_image_fmap=True
        )
    
    def forward(self, x):
        recons, z_qs, indices_list, commit_losses = [], [], [], []
        
        z = self.stages[0].encode(x)
        z_q, indices, commit_loss = self.vq(z)
        recon = self.stages[0].decode(z_q)
        recons.append(recon)
        z_qs.append(z_q)
        indices_list.append(indices)
        commit_losses.append(commit_loss)
        
        for i in range(1, self.num_stages):
            error = (x - recons[-1]).detach()
            z = self.stages[i].encode(error)
            z_q, indices, commit_loss = self.vq(z)
            error_recon = self.stages[i].decode(z_q)
            recons.append(recons[-1] + error_recon)
            z_qs.append(z_q)
            indices_list.append(indices)
            commit_losses.append(commit_loss)
        
        return {'recons': recons, 'z_qs': z_qs, 'indices': indices_list, 'commit_losses': commit_losses}

