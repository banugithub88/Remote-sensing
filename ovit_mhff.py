
"""
OViT-MHFF: Optimized Vision Transformer with Multi-Head Feature Fusion
----------------------------------------------------------------------
A lightweight ViT backbone with attention refinement and hierarchical
multi-head feature fusion for remote sensing image classification.

Dependencies:
    - Python 3.8+
    - torch >= 2.0
    - torchvision (optional; only used for basic transforms in the example)
*/

Author: (Your Name)
License: MIT
"""

from __future__ import annotations
import math
from dataclasses import dataclass
from typing import List, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler


# -------------------------------
# Utility Layers
# -------------------------------

class PatchEmbedding(nn.Module):
    """
    Lightweight patch embedding using a single Conv2d with kernel_size=stride=patch_size.
    This is faster and memory-friendly compared to unfolding + linear projection.
    """
    def __init__(self, in_ch: int = 3, embed_dim: int = 384, patch_size: int = 16):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(in_ch, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        # x: (B, C, H, W)
        x = self.proj(x)  # (B, E, H/ps, W/ps)
        H, W = x.shape[2], x.shape[3]
        x = x.flatten(2).transpose(1, 2)  # (B, N, E) with N = H*W
        x = self.norm(x)
        return x, (H, W)


class PositionalEncoding(nn.Module):
    """
    Fixed 2D sine-cosine positional encoding, projected to token sequence.
    """
    def __init__(self, embed_dim: int, grid_size: Tuple[int, int]):
        super().__init__()
        H, W = grid_size
        pe = self._build_2d_sincos_pos_embed(embed_dim, H, W)  # (H*W, E)
        self.register_buffer("pe", pe, persistent=False)

    @staticmethod
    def _build_2d_sincos_pos_embed(embed_dim: int, H: int, W: int) -> torch.Tensor:
        def get_1d_sin_cos(pos, dim):
            omega = torch.arange(dim // 2, dtype=torch.float32)
            omega = 1.0 / (10000 ** (omega / (dim / 2)))
            out = torch.einsum('p,d->pd', pos, omega)
            sin = torch.sin(out)
            cos = torch.cos(out)
            return torch.cat([sin, cos], dim=1)

        grid_h = torch.arange(H, dtype=torch.float32).unsqueeze(1)
        grid_w = torch.arange(W, dtype=torch.float32).unsqueeze(1)
        emb_h = get_1d_sin_cos(grid_h, embed_dim // 2)
        emb_w = get_1d_sin_cos(grid_w, embed_dim // 2)
        emb = torch.cat([
            emb_h[:, None, :].expand(H, W, -1),
            emb_w[None, :, :].expand(H, W, -1)
        ], dim=2)
        emb = emb.view(H * W, embed_dim)
        return emb

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, N, E) assumes N matches pe.N
        return x + self.pe[None, :, :].to(x.dtype)


class AttentionRefinement(nn.Module):
    """
    Token-wise attention refinement: a lightweight SE-style gating on the token dimension.
    Works as a content-adaptive reweighting before each Transformer block.
    """
    def __init__(self, embed_dim: int, reduction: int = 4):
        super().__init__()
        hidden = max(embed_dim // reduction, 8)
        self.fc1 = nn.Linear(embed_dim, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, embed_dim, bias=False)
        self.act = nn.GELU()
        self.sig = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, N, E)
        # Global context pooling over tokens
        context = x.mean(dim=1)  # (B, E)
        gate = self.fc2(self.act(self.fc1(context)))  # (B, E)
        gate = self.sig(gate).unsqueeze(1)  # (B, 1, E)
        return x * (1 + gate)  # residual-style gating


class MLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, drop: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int = 6, mlp_ratio: float = 4.0, attn_drop: float = 0.0, drop: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=attn_drop, batch_first=True)
        self.drop_path1 = nn.Dropout(drop)

        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, int(dim * mlp_ratio), drop=drop)
        self.drop_path2 = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Self-attention
        x_res = x
        x = self.norm1(x)
        attn_out, _ = self.attn(x, x, x, need_weights=False)
        x = x_res + self.drop_path1(attn_out)

        # FFN
        x_res = x
        x = self.norm2(x)
        x = x_res + self.drop_path2(self.mlp(x))
        return x


class MHFF(nn.Module):
    """
    Multi-Head Feature Fusion over hierarchical [CLS] tokens.
    Takes M layer-wise CLS tokens, runs self-attention across them, and aggregates.
    """
    def __init__(self, dim: int, num_layers_to_fuse: int, num_heads: int = 4, drop: float = 0.0):
        super().__init__()
        self.num_layers_to_fuse = num_layers_to_fuse
        self.proj = nn.Linear(dim, dim)  # per-token projection if dims vary in future
        self.mha = nn.MultiheadAttention(dim, num_heads, dropout=drop, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.ffn = MLP(dim, dim * 4, drop=drop)
        self.pool = nn.AdaptiveAvgPool1d(1)  # across fused-token dimension

    def forward(self, cls_tokens: List[torch.Tensor]) -> torch.Tensor:
        # cls_tokens: list of (B, 1, E)
        x = torch.cat(cls_tokens, dim=1)  # (B, M, E)
        x = self.proj(x)
        x_res = x
        x, _ = self.mha(self.norm(x), self.norm(x), self.norm(x), need_weights=False)  # (B, M, E)
        x = x + x_res
        x = x + self.ffn(self.norm(x))
        # pool across M fused tokens -> (B, E)
        x = x.transpose(1, 2)  # (B, E, M)
        x = self.pool(x).squeeze(-1)
        return x  # (B, E)


# -------------------------------
# OViT-MHFF Backbone
# -------------------------------

@dataclass
class OViTMHFFConfig:
    image_size: int = 224
    in_chans: int = 3
    patch_size: int = 16
    embed_dim: int = 384
    depth: int = 8
    num_heads: int = 6
    mlp_ratio: float = 4.0
    dropout: float = 0.1
    attn_dropout: float = 0.0
    num_classes: int = 10
    fuse_layers: Tuple[int, ...] = (2, 4, 6, 8)  # 1-indexed layers to fuse (CLS tokens)


class OViTMHFF(nn.Module):
    def __init__(self, cfg: OViTMHFFConfig):
        super().__init__()
        self.cfg = cfg
        self.patch_embed = PatchEmbedding(cfg.in_chans, cfg.embed_dim, cfg.patch_size)

        # Class token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, cfg.embed_dim))
        self.pos_embed: Optional[PositionalEncoding] = None  # built on first forward

        # Attention refinement
        self.refine = AttentionRefinement(cfg.embed_dim, reduction=4)

        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(cfg.embed_dim, cfg.num_heads, cfg.mlp_ratio, cfg.attn_dropout, cfg.dropout)
            for _ in range(cfg.depth)
        ])
        self.norm = nn.LayerNorm(cfg.embed_dim)

        # MHFF on hierarchical CLS tokens
        num_layers_to_fuse = len(cfg.fuse_layers)
        self.mhff = MHFF(cfg.embed_dim, num_layers_to_fuse, num_heads=4, drop=cfg.dropout)

        # Classifier
        self.head = nn.Sequential(
            nn.LayerNorm(cfg.embed_dim),
            nn.Linear(cfg.embed_dim, cfg.embed_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.embed_dim, cfg.num_classes)
        )

        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Patch embedding
        x, grid = self.patch_embed(x)  # (B, N, E)
        B, N, E = x.shape

        # Positional encoding (build once based on grid)
        if self.pos_embed is None:
            self.pos_embed = PositionalEncoding(E, grid).to(x.device)

        x = self.pos_embed(x)

        # prepend CLS token
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)  # (B, 1+N, E)

        # attention refinement
        x = self.refine(x)

        # pass through blocks and collect selected CLS tokens
        cls_tokens_for_fusion: List[torch.Tensor] = []
        for i, blk in enumerate(self.blocks, start=1):
            x = blk(x)
            if i in self.cfg.fuse_layers:
                cls_tokens_for_fusion.append(x[:, :1, :])  # (B, 1, E)

        x = self.norm(x)
        # Fuse hierarchical CLS tokens
        fused = self.mhff(cls_tokens_for_fusion)  # (B, E)
        logits = self.head(fused)  # (B, num_classes)
        return logits


# -------------------------------
# Example Dataset Placeholder
# -------------------------------

class RemoteSensingDataset(Dataset):
    """
    Minimal example dataset.
    Implement __getitem__ to load an image and return (tensor, label).
    """
    def __init__(self, images: List[torch.Tensor], labels: List[int]):
        assert len(images) == len(labels)
        self.images = images
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.images[idx], self.labels[idx]


# -------------------------------
# Training Utilities
# -------------------------------

def make_weighted_sampler(labels: List[int], num_classes: int) -> WeightedRandomSampler:
    import numpy as np
    labels_t = torch.tensor(labels, dtype=torch.long)
    class_counts = torch.bincount(labels_t, minlength=num_classes).float()
    # Avoid division by zero
    class_counts = torch.where(class_counts > 0, class_counts, torch.ones_like(class_counts))
    class_weights = 1.0 / class_counts
    sample_weights = class_weights[labels_t]
    return WeightedRandomSampler(sample_weights, num_samples=len(labels), replacement=True)


def train_one_epoch(model: nn.Module, loader: DataLoader, criterion, optimizer, device: torch.device) -> Tuple[float, float]:
    model.train()
    correct, total, total_loss = 0, 0, 0.0
    for x, y in loader:
        x, y = x.to(device), torch.as_tensor(y, dtype=torch.long, device=device)
        logits = model(x)
        loss = criterion(logits, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * x.size(0)
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += x.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[float, float]:
    model.eval()
    correct, total, total_loss = 0, 0, 0.0
    criterion = nn.CrossEntropyLoss()
    for x, y in loader:
        x, y = x.to(device), torch.as_tensor(y, dtype=torch.long, device=device)
        logits = model(x)
        loss = criterion(logits, y)
        total_loss += loss.item() * x.size(0)
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += x.size(0)
    return total_loss / total, correct / total


# -------------------------------
# Example Usage
# -------------------------------

def example_run():
    """
    A minimal sanity check using random tensors (NOT a real training run).
    Replace with actual dataset + transforms for real experiments.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = OViTMHFFConfig(image_size=224, num_classes=5)

    # Dummy data (B, C, H, W)
    num_samples = 64
    images = [torch.randn(3, cfg.image_size, cfg.image_size) for _ in range(num_samples)]
    labels = [int(i % cfg.num_classes) for i in range(num_samples)]

    ds = RemoteSensingDataset(images, labels)
    sampler = make_weighted_sampler(labels, num_classes=cfg.num_classes)
    loader = DataLoader(ds, batch_size=8, sampler=sampler)

    model = OViTMHFF(cfg).to(device)

    # Class-weighted loss to handle imbalance
    labels_t = torch.tensor(labels)
    class_counts = torch.bincount(labels_t, minlength=cfg.num_classes).float()
    class_weights = 1.0 / torch.where(class_counts > 0, class_counts, torch.ones_like(class_counts))
    class_weights = class_weights.to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.05)

    # One epoch sanity pass
    loss, acc = train_one_epoch(model, loader, criterion, optimizer, device)
    val_loss, val_acc = evaluate(model, loader, device)

    print(f"Train Loss: {loss:.4f} | Train Acc: {acc:.4f}")
    print(f"Val   Loss: {val_loss:.4f} | Val   Acc: {val_acc:.4f}")


if __name__ == "__main__":
    example_run()
