"""Multi-query Cropr + Last Layer Fusion (Bergner et al., CVPR 2025, Sec. 3)."""
import math
import torch
from torch import nn

from cropr import stem


def take(x, indices):
    return x.gather(1, indices.unsqueeze(-1).expand(-1, -1, x.size(-1)))


def restore(parts):
    """Parts partition the original grid. Scatter features without severing gradients."""
    ids = torch.cat([p[0] for p in parts], dim=1)
    values = torch.cat([p[1] for p in parts], dim=1)
    return torch.zeros_like(values).scatter(1, ids.unsqueeze(-1).expand_as(values), values)


class DenseCropr(nn.Module):
    def __init__(self, positions, dim, classes):
        super().__init__()
        self.query = nn.Parameter(torch.randn(positions, dim) * 0.02)
        self.ff = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 4*dim),
                                nn.GELU(), nn.Linear(4*dim, dim))
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, classes))

    def forward(self, x, ids, remove):
        features = x.detach()
        auxiliary = None
        if self.training:
            # Queries refer to ALL original locations, even in deeper routers.
            attention = self.query @ features.transpose(1, 2)
            scores = attention.sum(dim=1)
            weights = (attention / math.sqrt(x.size(-1))).softmax(dim=-1)
            pooled = weights @ features
            auxiliary = self.head(pooled + self.ff(pooled))
        else:
            # Eq. (7): equivalent raw scores, no full query-by-key attention.
            scores = features @ self.query.sum(dim=0)
        keep = scores.topk(x.size(1)-remove, dim=1, sorted=False).indices
        dropped = torch.ones_like(scores, dtype=torch.bool).scatter_(1, keep, False)
        # Fixed number per tile. Use original x for both paths, including LLF.
        drop = torch.arange(x.size(1), device=x.device).expand_as(ids)[dropped]
        drop = drop.reshape(x.size(0), remove)
        saved = (ids.gather(1, drop), take(x, drop))
        return take(x, keep), ids.gather(1, keep), saved, auxiliary


class HoustonSegmenter(nn.Module):
    def __init__(self, tile=32, dim=64, bands=144, classes=15, depth=6):
        super().__init__()
        if depth < 3 or tile < 2 or dim % 4:
            raise ValueError("Require depth >= 3, tile >= 2 and dimension divisible by 4")
        self.tile = tile
        self.hsi = stem(bands, dim//2)
        self.lidar = stem(1, dim//2)
        self.fuse = nn.Conv2d(dim, dim, 1)
        self.pos = nn.Parameter(torch.randn(1, tile*tile, dim) * 0.02)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(dim, 4, 3*dim, dropout=0.1, activation="gelu",
                                       batch_first=True, norm_first=True) for _ in range(depth)])
        self.routers = nn.ModuleList([DenseCropr(tile*tile, dim, classes) for _ in range(depth-2)])
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, classes))

    def forward(self, hsi, lidar, remove, trace=False):
        if remove < 0 or remove * len(self.routers) >= self.tile**2:
            raise ValueError("Invalid tokens removed per router")
        if hsi.shape[-2:] != (self.tile, self.tile):
            raise ValueError("Input shape does not match query grid")
        fused = self.fuse(torch.cat((self.hsi(hsi), self.lidar(lidar)), 1))
        x = fused.flatten(2).transpose(1, 2) + self.pos
        ids = torch.arange(x.size(1), device=x.device).expand(x.size(0), -1)
        saved, aux = [], []
        for block, router in zip(self.blocks, self.routers):
            x = block(x)
            if remove:
                x, ids, part, logits = router(x, ids, remove)
                saved.append(part)
                if logits is not None:
                    aux.append(logits)
        x = self.blocks[-2](x)
        if saved:
            x = restore([*saved, (ids, x)])
        # The final attention layer sees the entire grid, including reactivated tokens.
        logits = self.head(self.blocks[-1](x))
        def grid(z):
            return z.transpose(1, 2).reshape(z.size(0), -1, self.tile, self.tile)
        outputs = (grid(logits), [grid(a) for a in aux])
        if trace:
            return (*outputs, [part[0] for part in saved] + [ids])
        return outputs
