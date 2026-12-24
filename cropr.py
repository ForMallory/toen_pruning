"""Single-query Cropr (Bergner et al., CVPR 2025) for paired spatial patches."""
import math
import torch
from torch import nn


class Cropr(nn.Module):
    def __init__(self, dim, keep, classes):
        super().__init__()
        self.keep = keep  # Includes the target pixel, always stored at index zero.
        self.query = nn.Parameter(torch.randn(dim) * 0.02)
        self.mlp = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 4 * dim),
                                 nn.GELU(), nn.Linear(4 * dim, dim))
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, classes))

    def forward(self, x, return_indices=False):
        features = x.detach()
        scores = features @ self.query
        aux = None
        if self.training:
            weights = (scores / math.sqrt(x.size(-1))).softmax(-1)
            pooled = (weights.unsqueeze(1) @ features).squeeze(1)
            aux = self.head(pooled + self.mlp(pooled))
        indices = scores[:, 1:].topk(self.keep - 1, dim=1).indices + 1
        # Gather from the original tensor so main loss gradients reach both stems.
        selected = x.gather(1, indices.unsqueeze(-1).expand(-1, -1, x.size(-1)))
        kept = torch.cat((x[:, :1], selected), dim=1)
        if return_indices:
            return kept, aux, indices
        return kept, aux


def stem(channels, width):
    return nn.Sequential(nn.Conv2d(channels, width, 1, bias=False),
                         nn.BatchNorm2d(width), nn.GELU(),
                         nn.Conv2d(width, width, 3, padding=1, bias=False),
                         nn.BatchNorm2d(width), nn.GELU())


class HoustonCropr(nn.Module):
    def __init__(self, bands=144, classes=15, patch=11, dim=64, keeps=(81, 41), dropout=0.1):
        super().__init__()
        n = patch ** 2
        full = tuple(keeps) == (n, n)
        if patch % 2 != 1 or len(keeps) != 2 or not (full or n > keeps[0] > keeps[1] >= 1):
            raise ValueError("Expected odd patch and decreasing positive keeps or two full grids")
        self.hsi = stem(bands, dim // 2)
        self.lidar = stem(1, dim // 2)
        self.fuse = nn.Conv2d(dim, dim, 1)
        self.pos = nn.Parameter(torch.randn(1, n, dim) * 0.02)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(dim, 4, dim * 3, dropout=dropout,
                                       activation="gelu", batch_first=True, norm_first=True)
            for _ in range(4)])
        self.routers = nn.ModuleList([Cropr(dim, k, classes) for k in keeps])
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, classes))
        # Preserve the original RNG sequence for identical shared weights across all arms.
        if full:
            self.routers = nn.ModuleList()

    def forward(self, hsi, lidar, return_positions=False):
        fused = self.fuse(torch.cat([self.hsi(hsi), self.lidar(lidar)], dim=1))
        x = fused.flatten(2).transpose(1, 2) + self.pos
        mid = x.size(1) // 2
        x = torch.cat([x[:, mid:mid+1], x[:, :mid], x[:, mid+1:]], dim=1)
        auxiliary = []
        if return_positions:
            ids = torch.arange(x.size(1), device=x.device)
            ids = torch.cat([ids[mid:mid+1], ids[:mid], ids[mid+1:]])
            positions = [ids.expand(x.size(0), -1)]
        for i, block in enumerate(self.blocks):
            x = block(x)
            if i < len(self.routers):
                if return_positions:
                    x, logits, indices = self.routers[i](x, return_indices=True)
                    prev = positions[-1]
                    positions.append(torch.cat([prev[:, :1], prev.gather(1, indices)], 1))
                else:
                    x, logits = self.routers[i](x)
                if logits is not None:
                    auxiliary.append(logits)
            elif return_positions and i < 2:
                positions.append(positions[-1])
        predictions = self.head(x[:, 0])
        if return_positions:
            return predictions, auxiliary, positions
        return predictions, auxiliary
