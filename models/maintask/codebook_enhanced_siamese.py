"""在Siamese网络中嵌入码本Cross Attention"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from models.maintask.cf_faf_siamese_efficientnet_fpn import MultiLevelSiameseFusion


class CodebookCrossAttention(nn.Module):
    """FPN特征间的Cross Attention"""
    def __init__(self, fpn_channels=128, embed_dim=128, num_heads=4):
        super().__init__()
        self.cf_proj = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(fpn_channels, embed_dim), nn.LayerNorm(embed_dim), nn.ReLU()
        )
        self.faf_proj = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(fpn_channels, embed_dim), nn.LayerNorm(embed_dim), nn.ReLU()
        )
        self.cross_attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=0.2, batch_first=True)
        self.norm = nn.LayerNorm(embed_dim)
        self.out_proj = nn.Linear(embed_dim, fpn_channels)

    def forward(self, cf_feat: torch.Tensor, faf_feat: torch.Tensor) -> torch.Tensor:
        """cf_feat/faf_feat: [B, C, H, W] -> [B, C]"""
        cf_emb = self.cf_proj(cf_feat).unsqueeze(1)
        faf_emb = self.faf_proj(faf_feat).unsqueeze(1)
        attn_out, _ = self.cross_attn(cf_emb, faf_emb, faf_emb)
        return self.out_proj(self.norm(attn_out + cf_emb).squeeze(1))


class CodebookIndexCrossAttention(nn.Module):
    """单模态分支：特征受自身码本索引影响"""
    def __init__(self, feat_channels=128, num_embeddings=1024, code_dim=128, num_heads=4):
        super().__init__()
        self.embeds = nn.ModuleList([nn.Embedding(num_embeddings, code_dim) for _ in range(4)])
        self.feat_proj = nn.Linear(feat_channels, code_dim)
        self.attn = nn.MultiheadAttention(code_dim, num_heads, batch_first=True, dropout=0.1)
        self.norm = nn.LayerNorm(code_dim)
        self.out_proj = nn.Linear(code_dim, feat_channels)

    def forward(self, feat: torch.Tensor, code_idx: torch.Tensor) -> torch.Tensor:
        """feat: [B, C, Hf, Wf], code_idx: [B, 4, Hc, Wc] -> [B, C]"""
        B, C, _, _ = feat.shape
        _, Q, Hc, Wc = code_idx.shape
        q = self.feat_proj(feat.mean(dim=[2, 3])).unsqueeze(1)
        tokens = [self.embeds[q](code_idx[:, q].long()) for q in range(Q)]
        kv = torch.stack(tokens, dim=0).sum(dim=0).view(B, Hc * Wc, -1)
        attn_out = self.norm(self.attn(q, kv, kv)[0] + q).squeeze(1)
        return self.out_proj(attn_out)


class ClinicalFeatureModulator(nn.Module):
    """使用FiLM机制调制图像特征"""
    def __init__(self, feature_dim: int = 256, clinical_dim: int = 3, dropout: float = 0.3):
        super().__init__()
        self.clinical_encoder = nn.Sequential(
            nn.Linear(clinical_dim, 64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, feature_dim * 2)
        )

    def forward(self, image_features: torch.Tensor, clinical_features: torch.Tensor) -> torch.Tensor:
        """FiLM调制: y = scale * x + shift"""
        scale, shift = self.clinical_encoder(clinical_features).chunk(2, dim=1)
        return scale * image_features + shift


class CodebookEnhancedSiameseNet(nn.Module):
    """增强版Siamese网络：码本Cross Attention + 临床特征FiLM调制"""
    def __init__(
        self,
        fpn_backbone: nn.Module,
        num_levels: int = 4,
        fpn_channels: int = 128,
        agg_channels: int = 256,
        reg_hidden_dim: int = 256,
        use_codebook_attn: bool = True,
        use_clinical: bool = False,
        clinical_dim: int = 3,
    ):
        super().__init__()
        self.backbone = fpn_backbone
        self.num_levels = num_levels
        self.use_codebook_attn = use_codebook_attn
        self.use_clinical = use_clinical
        self.reg_hidden_dim = reg_hidden_dim
        self._clinical_dim = clinical_dim

        self.siamese_fusion = MultiLevelSiameseFusion(fpn_channels, num_levels)

        if use_codebook_attn:
            self.codebook_attns = nn.ModuleList([
                CodebookCrossAttention(fpn_channels) for _ in range(num_levels)
            ])
            self.cf_codebook_index_attn = CodebookIndexCrossAttention(
                feat_channels=fpn_channels, num_embeddings=1024, code_dim=fpn_channels, num_heads=4
            )
            self.faf_codebook_index_attn = CodebookIndexCrossAttention(
                feat_channels=fpn_channels, num_embeddings=1024, code_dim=fpn_channels, num_heads=4
            )

        self.pyramid_conv1x1 = nn.Sequential(
            nn.Conv2d(num_levels * fpn_channels, agg_channels, 1, bias=False),
            nn.BatchNorm2d(agg_channels), nn.ReLU(inplace=True)
        )
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        # 延迟初始化
        self.clinical_modulator = None
        self.regressor = None

    def forward(
        self,
        x_cf: torch.Tensor,
        x_faf: torch.Tensor,
        clinical: Optional[torch.Tensor] = None,
        codebook_cf: Optional[dict] = None,
        codebook_faf: Optional[dict] = None,
    ) -> torch.Tensor:
        """
        Args:
            x_cf: [B, 3, H, W] CF图像
            x_faf: [B, 1/3, H, W] FAF图像
            clinical: [B, 3] 临床特征
            codebook_cf/codebook_faf: {'stage_0': [B,4,H,W], ...}
        Returns:
            y_pred: [B, 1] 预测厚度值
        """
        # FAF单通道转3通道
        if x_faf.size(1) == 1:
            x_faf = x_faf.repeat(1, 3, 1, 1)

        # FPN特征提取与Siamese融合
        cf_feats = self.backbone(x_cf)
        faf_feats = self.backbone(x_faf)
        fused_feats = self.siamese_fusion(cf_feats, faf_feats)

        # 码本Cross Attention增强
        codebook_feats = []
        if self.use_codebook_attn:
            if codebook_cf is not None and codebook_faf is not None:
                for i, stage_key in enumerate(["stage_0", "stage_1", "stage_2"]):
                    if i < len(cf_feats):
                        cf_enh = self.cf_codebook_index_attn(cf_feats[i], codebook_cf[stage_key])
                        faf_enh = self.faf_codebook_index_attn(faf_feats[i], codebook_faf[stage_key])
                        codebook_feats.append(0.5 * (cf_enh + faf_enh))
            else:
                for cf_f, faf_f in zip(cf_feats, faf_feats):
                    codebook_feats.append(self.codebook_attns[len(codebook_feats)](cf_f, faf_f))

        # 金字塔聚合
        target_size = fused_feats[0].shape[-2:]
        upsampled = [F.interpolate(f, size=target_size, mode='bilinear', align_corners=False) for f in fused_feats]
        x = self.pyramid_conv1x1(torch.cat(upsampled, dim=1))
        x = self.global_pool(x).flatten(1)

        # 拼接码本特征
        if self.use_codebook_attn:
            x = torch.cat([x, torch.cat(codebook_feats, dim=1)], dim=1)

        # 动态初始化回归头和临床调制器
        actual_dim = x.shape[1]
        if self.regressor is None:
            self.regressor = nn.Sequential(
                nn.Linear(actual_dim, self.reg_hidden_dim), nn.ReLU(inplace=True), nn.Dropout(0.4),
                nn.Linear(self.reg_hidden_dim, self.reg_hidden_dim // 2), nn.ReLU(inplace=True), nn.Dropout(0.3),
                nn.Linear(self.reg_hidden_dim // 2, 1),
            ).to(x.device)

        if self.use_clinical and clinical is not None:
            if self.clinical_modulator is None:
                self.clinical_modulator = ClinicalFeatureModulator(
                    feature_dim=actual_dim, clinical_dim=self._clinical_dim
                ).to(x.device)
            x = self.clinical_modulator(x, clinical)

        return self.regressor(x)
