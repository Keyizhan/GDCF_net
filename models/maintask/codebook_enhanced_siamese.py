"""在Siamese网络中嵌入码本Cross Attention"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional

# 码本Cross Attention模块
class CodebookCrossAttention(nn.Module):
    def __init__(self, fpn_channels=128, embed_dim=128, num_heads=4):
        super().__init__()
        self.fpn_channels = fpn_channels

        # 特征降维到码本空间
        self.cf_proj = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(fpn_channels, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU()
        )
        self.faf_proj = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(fpn_channels, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU()
        )

        # Cross Attention
        self.cross_attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=0.2, batch_first=True)
        self.norm = nn.LayerNorm(embed_dim)

        # 投影回FPN空间
        self.out_proj = nn.Linear(embed_dim, fpn_channels)

    def forward(self, cf_feat, faf_feat):
        """
        cf_feat: [B, C, H, W]
        faf_feat: [B, C, H, W]
        返回: [B, C] 增强特征
        """
        # 提取全局特征
        cf_emb = self.cf_proj(cf_feat).unsqueeze(1)  # [B, 1, D]
        faf_emb = self.faf_proj(faf_feat).unsqueeze(1)

        # Cross attention
        attn_out, _ = self.cross_attn(cf_emb, faf_emb, faf_emb)
        attn_out = self.norm(attn_out + cf_emb)  # 残差

        # 投影回FPN维度
        out = self.out_proj(attn_out.squeeze(1))  # [B, C]
        return out


# 临床特征调制模块（使用注意力机制）
class ClinicalFeatureModulator(nn.Module):
    """
    使用临床特征调制图像特征，而不是简单拼接
    """
    def __init__(self, feature_dim: int = 256, clinical_dim: int = 3, dropout: float = 0.3):
        super().__init__()
        # 临床特征编码
        self.clinical_encoder = nn.Sequential(
            nn.Linear(clinical_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),  # ⭐ 增加 Dropout
            nn.Linear(64, feature_dim * 2)  # 生成 scale 和 shift
        )

    def forward(self, image_features: torch.Tensor, clinical_features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            image_features: [B, feature_dim] 图像特征
            clinical_features: [B, clinical_dim] 临床特征
        Returns:
            [B, feature_dim] 调制后的特征
        """
        # 生成调制参数
        modulation = self.clinical_encoder(clinical_features)  # [B, feature_dim*2]
        scale, shift = modulation.chunk(2, dim=1)  # 各 [B, feature_dim]

        # FiLM 调制: y = scale * x + shift
        return scale * image_features + shift


# 增强版Siamese网络 + 临床特征（使用 FiLM 调制）
class CodebookEnhancedSiameseNet(nn.Module):
    def __init__(
        self,
        fpn_backbone: nn.Module,
        num_levels: int = 4,
        fpn_channels: int = 128,
        agg_channels: int = 256,
        reg_hidden_dim: int = 256,
        use_codebook_attn: bool = True,
        use_clinical: bool = False,  # 是否使用临床特征
        clinical_dim: int = 3,  # gender(1) + sex(1) + spherical_equivalent(1)
    ):
        super().__init__()
        self.backbone = fpn_backbone
        self.num_levels = num_levels
        self.use_codebook_attn = use_codebook_attn
        self.use_clinical = use_clinical

        # 原始Siamese融合
        from cf_faf_siamese_efficientnet_fpn import MultiLevelSiameseFusion
        self.siamese_fusion = MultiLevelSiameseFusion(fpn_channels, num_levels)

        # 码本Cross Attention (在每个层级上)
        if use_codebook_attn:
            self.codebook_attns = nn.ModuleList([
                CodebookCrossAttention(fpn_channels) for _ in range(num_levels)
            ])

        # 金字塔聚合
        self.pyramid_conv1x1 = nn.Sequential(
            nn.Conv2d(num_levels * fpn_channels, agg_channels, 1, bias=False),
            nn.BatchNorm2d(agg_channels),
            nn.ReLU(inplace=True),
        )

        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        # 临床特征调制模块（使用 FiLM）
        if use_clinical:
            # 计算最终特征维度
            final_dim = agg_channels + (fpn_channels * num_levels if use_codebook_attn else 0)
            self.clinical_modulator = ClinicalFeatureModulator(
                feature_dim=final_dim,
                clinical_dim=clinical_dim
            )

        # 回归头
        final_dim = agg_channels + (fpn_channels * num_levels if use_codebook_attn else 0)

        self.regressor = nn.Sequential(
            nn.Linear(final_dim, reg_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),  # ⭐ 增加 Dropout 从 0.2 到 0.4
            nn.Linear(reg_hidden_dim, reg_hidden_dim // 2),  # ⭐ 增加一层
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(reg_hidden_dim // 2, 1),
        )

    def forward(self, x_cf: torch.Tensor, x_faf: torch.Tensor, clinical: Optional[torch.Tensor] = None):
        """
        Args:
            x_cf: [B, 3, H, W] CF图像
            x_faf: [B, 1/3, H, W] FAF图像
            clinical: [B, 3] 临床特征 (gender, sex, spherical_equivalent)
        Returns:
            y_pred: [B, 1] 预测的厚度值
        """
        # FAF单通道转3通道
        if x_faf.size(1) == 1:
            x_faf = x_faf.repeat(1, 3, 1, 1)

        # FPN特征提取
        cf_feats = self.backbone(x_cf)  # List[Tensor]
        faf_feats = self.backbone(x_faf)

        # Siamese融合
        fused_feats = self.siamese_fusion(cf_feats, faf_feats)

        # 码本Cross Attention增强
        codebook_feats = []
        if self.use_codebook_attn:
            for i, (cf_f, faf_f) in enumerate(zip(cf_feats, faf_feats)):
                attn_feat = self.codebook_attns[i](cf_f, faf_f)  # [B, C]
                codebook_feats.append(attn_feat)

        # 金字塔聚合
        target_size = fused_feats[0].shape[-2:]
        upsampled = [
            F.interpolate(f, size=target_size, mode='bilinear', align_corners=False)
            for f in fused_feats
        ]
        pyramid = torch.cat(upsampled, dim=1)

        # 降维和池化
        x = self.pyramid_conv1x1(pyramid)
        x = self.global_pool(x).flatten(1)  # [B, agg_channels]

        # 拼接码本特征
        if self.use_codebook_attn:
            codebook_feat = torch.cat(codebook_feats, dim=1)  # [B, num_levels*fpn_channels]
            x = torch.cat([x, codebook_feat], dim=1)

        # 使用临床特征调制图像特征（FiLM）
        if self.use_clinical and clinical is not None:
            x = self.clinical_modulator(x, clinical)  # [B, final_dim]

        # 回归预测
        y_pred = self.regressor(x)
        return y_pred

