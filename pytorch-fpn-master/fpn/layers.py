from functools import partial

import torch
from torch import nn
from torch.nn import functional as F

from fpn.containers import Parallel


class Residual(nn.Sequential):
    """Pass the input through a layer and add the result with the input."""

    def __init__(self, layer):
        # yapf: disable
        layers = [
            Parallel([layer, nn.Identity()]),
            Sum()
        ]
        # yapf: enable
        super().__init__(*layers)


class ModulizedFunction(nn.Module):
    """Convert a function to an nn.Module."""

    def __init__(self, fn, *args, **kwargs):
        super().__init__()
        self.fn = partial(fn, *args, **kwargs)

    def forward(self, x):
        return self.fn(x)


class Interpolate(ModulizedFunction):
    def __init__(self, mode='bilinear', align_corners=False, **kwargs):
        super().__init__(
            F.interpolate, mode='bilinear', align_corners=False, **kwargs)


class SplitTensor(nn.Module):
    """ Wrapper around `torch.split` """

    def __init__(self, size_or_sizes, dim):
        super().__init__()
        self.size_or_sizes = size_or_sizes
        self.dim = dim

    def forward(self, X):
        return X.split(self.size_or_sizes, dim=self.dim)


class Sum(nn.Module):
    def forward(self, inps):
        return sum(inps)


class AddAcross(nn.Module):
    def forward(self, inps):
        return [sum(items) for items in zip(*inps)]


class Reverse(nn.Module):
    def forward(self, inps):
        return inps[::-1]


class SelectOne(nn.Module):
    def __init__(self, idx):
        super().__init__()
        self.idx = idx

    def forward(self, xs):
        return xs[self.idx]


class Debug(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.name = name

    def forward(self, x):
        print(f'{self.name}')
        print(f'type: {type(x)}, len: {len(x)}')
        print(f'shapes: {self._get_shape_recurse(x)}')
        return x

    def _get_shape_recurse(self, x):
        if isinstance(x, torch.Tensor):
            return x.shape
        return [self._get_shape_recurse(a) for a in x]


class MoEConv2d(nn.Module):
    """Mixture-of-Experts Conv2d with feature-driven soft gating.

    For each input sample, compute expert weights via GAP -> MLP -> Softmax,
    then aggregate expert conv outputs using the weights.

    Args:
        in_channels (int): Number of channels in the input image
        out_channels (int): Number of channels produced by the convolution
        kernel_size (int): Size of the convolving kernel
        stride (int): Stride of the convolution
        padding (int): Zero-padding added to both sides of the input
        bias (bool): If True, adds a learnable bias to the output
        num_experts (int): Number of expert convs
        gating_hidden (int): Hidden dimension for the gating MLP
    """

    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 kernel_size: int = 1,
                 stride: int = 1,
                 padding: int = 0,
                 bias: bool = True,
                 num_experts: int = 2,
                 gating_hidden: int = 128):
        super().__init__()
        assert num_experts >= 2, "MoEConv2d requires at least 2 experts"
        self.num_experts = num_experts
        self.experts = nn.ModuleList([
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size,
                      stride=stride, padding=padding, bias=bias)
            for _ in range(num_experts)
        ])
        # Global context for gating
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.gating = nn.Sequential(
            nn.Conv2d(in_channels, gating_hidden, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(gating_hidden, num_experts, kernel_size=1, bias=True)
        )
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute expert weights per sample: [B, E, 1, 1]
        g = self.gating(self.gap(x))
        w = self.softmax(g)
        # Compute each expert output
        outs = []
        for expert in self.experts:
            outs.append(expert(x))  # [B, C_out, H, W]
        # Stack experts: [E, B, C, H, W] -> [B, E, C, H, W]
        y = torch.stack(outs, dim=0).permute(1, 0, 2, 3, 4)
        # Apply weights: broadcast w [B, E, 1, 1, 1]
        y = (w.unsqueeze(2) * y).sum(dim=1)
        return y
