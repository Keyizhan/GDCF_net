"""
基于码本索引矩阵的 Cross Attention（单模态分支）

设计：
- CF 分支：CF 特征作为 Query，CF 码本索引嵌入为 Key/Value，得到 CF 的增强向量
- FAF 分支：独立权重，FAF 特征作为 Query，FAF 码本索引嵌入为 Key/Value

接口：
    CodebookIndexCrossAttention(feat_channels=128, num_embeddings=1024, code_dim=128, num_heads=4)
    forward(feat: [B,C,Hf,Wf], code_idx: [B,4,Hc,Wc]) -> [B,C]
"""
import torch
import torch.nn as nn


class CodebookIndexCrossAttention(nn.Module):
    def __init__(
        self,
        feat_channels: int = 128,
        num_embeddings: int = 1024,
        code_dim: int = 128,
        num_heads: int = 4,
    ):
        super().__init__()
        self.feat_channels = feat_channels
        self.code_dim = code_dim

        # 为 4 个 quantizer 分别建 embedding 表
        self.embeds = nn.ModuleList(
            [nn.Embedding(num_embeddings, code_dim) for _ in range(4)]
        )

        # 将图像分支的全局特征映射到 code_dim 作为 Query
        self.feat_proj = nn.Linear(feat_channels, code_dim)

        # Cross Attention: 图像特征 Query，码本 token 作为 Key/Value
        self.attn = nn.MultiheadAttention(
            embed_dim=code_dim,
            num_heads=num_heads,
            batch_first=True,
            dropout=0.1,
        )
        self.norm = nn.LayerNorm(code_dim)

        # 映射回特征通道维度
        self.out_proj = nn.Linear(code_dim, feat_channels)

    def forward(self, feat: torch.Tensor, code_idx: torch.Tensor) -> torch.Tensor:
        """
        Args:
            feat: [B, C, Hf, Wf] 图像分支特征 (某一层 FPN 特征)
            code_idx: [B, 4, Hc, Wc] 对应层的码本索引矩阵
        Returns:
            [B, C] 增强后的分支特征向量
        """
        B, C, Hf, Wf = feat.shape
        _, Q, Hc, Wc = code_idx.shape  # Q=4

        # 图像分支全局特征 -> Query
        feat_global = feat.mean(dim=[2, 3])  # [B, C]
        q = self.feat_proj(feat_global).unsqueeze(1)  # [B, 1, D]

        # 码本索引嵌入 -> Key/Value（4个quantizer累加）
        tokens = [self.embeds[q](code_idx[:, q].long()) for q in range(Q)]
        kv = torch.stack(tokens, dim=0).sum(dim=0).view(B, Hc * Wc, self.code_dim)

        # Cross Attention: 图像 Query vs 码本 K/V
        attn_out, _ = self.attn(q, kv, kv)  # [B, 1, D]
        attn_out = self.norm(attn_out + q).squeeze(1)  # [B, D]

        # 映射回通道维
        out = self.out_proj(attn_out)  # [B, C]
        return out


if __name__ == "__main__":
    # 简单自测
    B, C = 2, 128
    feat = torch.randn(B, C, 14, 14)
    code_idx = torch.randint(0, 1024, (B, 4, 7, 7))

    net = CodebookIndexCrossAttention(feat_channels=C, num_embeddings=1024, code_dim=128, num_heads=4)
    out = net(feat, code_idx)
    print("out:", out.shape)
