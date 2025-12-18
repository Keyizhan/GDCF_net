import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple
import sys


class FPNEfficientNetB0MultiLevel(nn.Module):
    def __init__(
        self,
        eff_name: str = "efficientnet_b0",
        out_size: Tuple[int, int] = (224, 224),
        fpn_channels: int = 128,
        num_levels: int = 4,
        pretrained: str = "imagenet",
        in_channels: int = 3,
    ):
        super().__init__()
        
        fpn_root = r"D:\eyes data\1\pytorch-fpn-master"
        if fpn_root not in sys.path:
            sys.path.insert(0, fpn_root)
        
        from fpn.multi_level_efficientnet import EfficientNetFPNMultiLevel
        
        self.fpn_model = EfficientNetFPNMultiLevel(
            name=eff_name,
            out_size=out_size,
            fpn_channels=fpn_channels,
            pretrained=pretrained,
            in_channels=in_channels,
        )
        self.num_levels = num_levels
        self.fpn_channels = fpn_channels

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        feats = self.fpn_model(x)
        
        if isinstance(feats, dict):
            keys_order = ["P3", "P4", "P5", "P6", "P7"]
            selected = [feats[k] for k in keys_order if k in feats][:self.num_levels]
            if len(selected) != self.num_levels:
                raise ValueError(f"Expected {self.num_levels} levels, got {len(selected)}")
            return selected
        
        if isinstance(feats, (list, tuple)):
            return list(feats[:self.num_levels])
        
        raise TypeError(f"Expected dict/list/tuple, got {type(feats)}")


class SiameseFusionBlock(nn.Module):
    def __init__(self, channels: int, hidden_channels: int = 32):
        super().__init__()
        self.conv_head = nn.Sequential(
            nn.Conv2d(2 * channels, hidden_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, 2, 1, bias=True),
        )

    def forward(self, cf_feat: torch.Tensor, faf_feat: torch.Tensor) -> torch.Tensor:
        x = torch.cat([cf_feat, faf_feat], dim=1)
        weights = F.softmax(self.conv_head(x), dim=1)
        return weights[:, 0:1] * cf_feat + weights[:, 1:2] * faf_feat


class MultiLevelSiameseFusion(nn.Module):
    def __init__(self, channels: int, num_levels: int = 4, hidden_channels: int = 32):
        super().__init__()
        self.blocks = nn.ModuleList([
            SiameseFusionBlock(channels, hidden_channels) for _ in range(num_levels)
        ])

    def forward(self, cf_feats: List[torch.Tensor], faf_feats: List[torch.Tensor]) -> List[torch.Tensor]:
        return [block(cf, faf) for cf, faf, block in zip(cf_feats, faf_feats, self.blocks)]


class CF_FAF_EffB0FPN_SiameseNet(nn.Module):
    """
    统一的 Siamese 网络，通过参数控制是否启用回归头

    Args:
        fpn_backbone: FPN 骨干网络
        num_levels: FPN 层级数
        fpn_channels: FPN 通道数
        agg_channels: 聚合后的通道数
        reg_hidden_dim: 回归头隐藏层维度
        with_regressor: 是否启用回归头（True=输出预测值，False=输出特征向量）
    """
    def __init__(
        self,
        fpn_backbone: nn.Module,
        num_levels: int = 4,
        fpn_channels: int = 128,
        agg_channels: int = 256,
        reg_hidden_dim: int = 256,
        with_regressor: bool = True,  # ⭐ 新增参数
    ):
        super().__init__()
        self.backbone = fpn_backbone
        self.num_levels = num_levels
        self.with_regressor = with_regressor

        self.siamese_fusion = MultiLevelSiameseFusion(fpn_channels, num_levels)

        self.pyramid_conv1x1 = nn.Sequential(
            nn.Conv2d(num_levels * fpn_channels, agg_channels, 1, bias=False),
            nn.BatchNorm2d(agg_channels),
            nn.ReLU(inplace=True),
        )

        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        # 只在需要时创建回归头
        if with_regressor:
            self.regressor = nn.Sequential(
                nn.Linear(agg_channels, reg_hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(0.2),
                nn.Linear(reg_hidden_dim, 1),
            )

    def forward(self, x_cf: torch.Tensor, x_faf: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            x_cf: CF 图像 [B, 3, H, W]
            x_faf: FAF 图像 [B, 1/3, H, W]

        Returns:
            如果 with_regressor=True: [B, 1] 预测值
            如果 with_regressor=False: [B, agg_channels] 特征向量
        """
        if x_faf.size(1) == 1:
            x_faf = x_faf.repeat(1, 3, 1, 1)

        cf_feats = self.backbone(x_cf)
        faf_feats = self.backbone(x_faf)
        fused_feats = self.siamese_fusion(cf_feats, faf_feats)

        target_size = fused_feats[0].shape[-2:]
        upsampled = [F.interpolate(f, size=target_size, mode="bilinear", align_corners=False)
                     for f in fused_feats]

        pyramid = torch.cat(upsampled, dim=1)
        x = self.pyramid_conv1x1(pyramid)
        x = self.global_pool(x).flatten(1)

        # 根据配置返回特征或预测值
        if self.with_regressor:
            return self.regressor(x)
        else:
            return x


# ⭐ 保留别名以兼容旧代码
class CF_FAF_EffB0FPN_ImageFeature(CF_FAF_EffB0FPN_SiameseNet):
    """
    特征提取器（不带回归头）
    这是 CF_FAF_EffB0FPN_SiameseNet 的别名，with_regressor=False
    """
    def __init__(
        self,
        fpn_backbone: nn.Module,
        num_levels: int = 4,
        fpn_channels: int = 128,
        agg_channels: int = 256,
    ):
        super().__init__(
            fpn_backbone=fpn_backbone,
            num_levels=num_levels,
            fpn_channels=fpn_channels,
            agg_channels=agg_channels,
            with_regressor=False  # ⭐ 关键：不启用回归头
        )




