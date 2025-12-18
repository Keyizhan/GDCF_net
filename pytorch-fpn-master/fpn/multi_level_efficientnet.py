from typing import Tuple, Optional, List

import torch
from torch import nn

from fpn.backbone import EfficientNetFeatureMapsExtractor
from fpn.fpn import FPN
from fpn.utils import _get_shapes
from fpn.layers import Interpolate


def _load_efficientnet(name: str,
                       num_classes: int = 1000,
                       pretrained: Optional[str] = 'imagenet',
                       in_channels: int = 3) -> nn.Module:
    """Wrap EfficientNet hub loading to keep this file self-contained."""
    model = torch.hub.load(
        'lukemelas/EfficientNet-PyTorch',
        name,
        num_classes=num_classes,
        pretrained=pretrained,
        in_channels=in_channels)
    return model


class EfficientNetFPNMultiLevel(nn.Module):
    """EfficientNet-Bx + FPN returning multi-level feature maps.

    This mirrors make_fpn_efficientnet, but instead of returning a single
    interpolated segmentation map, it returns the tuple of FPN outputs
    (one feature map per backbone stage), which we can then feed into
    a multi-scale Siamese fusion network.
    """

    def __init__(
        self,
        name: str = 'efficientnet_b0',
        out_size: Tuple[int, int] = (224, 224),
        fpn_channels: int = 128,
        pretrained: Optional[str] = 'imagenet',
        in_channels: int = 3,
    ) -> None:
        super().__init__()

        # Build EfficientNet backbone that outputs intermediate feature maps
        if in_channels <= 3:
            effnet = _load_efficientnet(
                name=name,
                num_classes=fpn_channels,  # not used for classification here
                in_channels=in_channels,
                pretrained=pretrained,
            )
            backbone = EfficientNetFeatureMapsExtractor(effnet)
        else:
            # For completeness: support extra channels via split+parallel
            effnet = _load_efficientnet(
                name=name,
                num_classes=fpn_channels,
                in_channels=3,
                pretrained=pretrained,
            )
            new_channels = in_channels - 3
            new_effnet = _load_efficientnet(
                name=name,
                num_classes=fpn_channels,
                pretrained=pretrained,
                in_channels=new_channels,
            )
            from fpn.containers import Parallel
            from fpn.layers import SplitTensor

            backbone = nn.Sequential(
                SplitTensor((3, new_channels), dim=1),
                Parallel([
                    EfficientNetFeatureMapsExtractor(effnet),
                    EfficientNetFeatureMapsExtractor(new_effnet),
                ]),
                # EfficientNetFeatureMapsExtractor returns tuples, Parallel will
                # add them elementwise; that's handled inside the fpn library.
            )

        feat_shapes = _get_shapes(backbone, channels=in_channels, size=out_size)

        # Standard FPN over these feature map shapes, but we keep all outputs
        self.fpn = FPN(
            feat_shapes,
            hidden_channels=fpn_channels,
            out_channels=fpn_channels,
            num_experts=1,
        )

        # We still keep an interpolate layer handy if callers want a fixed size,
        # but for our Siamese fusion we will operate on native FPN resolutions.
        self.interp = Interpolate(size=out_size)

        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Return list of feature maps from FPN (one per backbone level).

        Output is ordered from highest spatial resolution to lowest,
        matching the FPN implementation (after its internal Reverse layers).
        Each element has shape [B, C=fpn_channels, Hi, Wi].
        """
        # backbone returns tuple of feature maps
        feats = self.backbone(x)  # tuple of tensors
        fpn_outs = self.fpn(feats)  # tuple as documented in fpn.FPN
        # Convert to list for easier downstream handling
        return list(fpn_outs)
