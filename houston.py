"""Read co-registered Houston 2013 MAT rasters. Extract patches lazily."""
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset


def locate(root):
    files = {}
    for path in Path(root).rglob("*"):
        if path.suffix.lower() == ".mat":
            files.setdefault(path.parent, {})[path.stem.lower()] = path
    matches = [v for v in files.values() if {"hsi", "lidar", "trlabel", "tslabel"} <= v.keys()]
    if len(matches) != 1:
        raise ValueError(f"Expected one folder with HSI, LiDAR, TRLabel, TSLabel .mat "
                         f"under {root}. Found {len(matches)}. Set --data to the dataset folder. "
                         f"MAT folders: {list(files)[:10]}")
    return matches[0]


def read_mat(path):
    try:
        from scipy.io import loadmat
    except ModuleNotFoundError as exc:
        if exc.name != "scipy":
            raise
        return read_single_v5(path)
    data = loadmat(path)
    keys = [k for k in data if not k.startswith("__")]
    match = [k for k in keys if k.lower() == path.stem.lower()]
    if len(match or keys) != 1:
        raise ValueError(f"Ambiguous arrays in {path}: {keys}")
    return data[(match or keys)[0]].squeeze()


def read_single_v5(path):
    """Fallback for the supplied single-array, little-endian MATLAB v5 files."""
    import struct
    import zlib
    with path.open("rb") as f:
        if f.read(128)[126:] != b"IM":
            raise ValueError(f"Install scipy to read {path}")
        buf = f.read()
    if struct.unpack_from("<I", buf)[0] == 15:
        buf = zlib.decompress(memoryview(buf)[8:])
    if struct.unpack_from("<II", buf) != (14, len(buf) - 8):
        raise ValueError(f"Expected one MAT matrix in {path}")
    nd = struct.unpack_from("<I", buf, 28)[0]
    shape = struct.unpack_from("<" + "i" * (nd // 4), buf, 32)
    off = 32 + (nd + 7) // 8 * 8
    kind, length = struct.unpack_from("<II", buf, off)
    off += 8 if kind >> 16 else 8 + (length + 7) // 8 * 8
    dtype, size = struct.unpack_from("<II", buf, off)
    fmt = {2: "u1", 4: "<u2", 7: "<f4", 9: "<f8"}[dtype]
    return np.frombuffer(buf, fmt, count=size // np.dtype(fmt).itemsize,
                         offset=off + 8).reshape(shape, order="F").squeeze()


class Patches(Dataset):
    def __init__(self, image, labels, patch, augment):
        self.image, self.patch, self.augment = image, patch, augment
        self.rotate = False
        self.coords = np.argwhere(labels > 0)
        self.targets = labels[labels > 0].astype(np.int64) - 1

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, i):
        r, c = self.coords[i]
        x = self.image[:, r:r+self.patch, c:c+self.patch]
        if self.augment:
            if torch.rand(()) < 0.5:
                x = x.flip(1)
            if torch.rand(()) < 0.5:
                x = x.flip(2)
            if self.rotate and torch.rand(()) < 0.5:
                x = x.rot90(1, (1, 2))
        return x, int(self.targets[i])


def stratified_holdout(labels, fraction, rng):
    """Allocate an exact rounded holdout size using largest remainders."""
    classes, counts = np.unique(labels[labels > 0], return_counts=True)
    quota = counts * fraction
    sizes = np.floor(quota).astype(int)
    extra = round(counts.sum() * fraction) - sizes.sum()
    sizes[np.argsort(sizes - quota, kind="stable")[:extra]] += 1
    if np.any(sizes < 1) or np.any(sizes >= counts):
        raise ValueError("Too few samples to represent each class in both splits")
    holdout = np.zeros_like(labels)
    for cls, size in zip(classes, sizes):
        indices = rng.choice(np.flatnonzero(labels == cls), size, replace=False)
        holdout.flat[indices] = cls
    return np.where(holdout > 0, 0, labels), holdout


def load_scene(root):
    paths = locate(root)
    tr, ts, h, l = (read_mat(paths[k]) for k in ("trlabel", "tslabel", "hsi", "lidar"))
    if h.shape == (144, *tr.shape):
        h = h.transpose(1, 2, 0)
    if tr.ndim != 2 or tr.shape != ts.shape or l.shape != tr.shape or h.shape != (*tr.shape, 144):
        raise ValueError(f"Unaligned HSI/LiDAR/train/test: {h.shape}, {l.shape}, {tr.shape}, {ts.shape}")
    if any(not np.array_equal(np.unique(y), np.arange(16)) for y in (tr, ts)):
        raise ValueError("Expected background 0 and classes 1..15 in both masks")
    if np.any((tr > 0) & (ts > 0)):
        raise ValueError("Training and test centers overlap")
    print(f"Data: {paths['hsi'].parent} HSI={h.shape} LiDAR={l.shape}", flush=True)
    return np.concatenate([h, l[..., None]], axis=2).astype(np.float32), tr, ts


def make_pair(raw, tr, ts, patch):
    train = raw[tr > 0]
    mean, std = train.mean(0), train.std(0).clip(min=1e-6)
    image = raw - mean
    image /= std
    if not np.isfinite(image).all():
        raise ValueError("Non-finite data")
    p = patch // 2
    padded = np.pad(image.transpose(2, 0, 1), ((0, 0), (p, p), (p, p)), mode="reflect")
    tensor = torch.from_numpy(np.ascontiguousarray(padded))
    return Patches(tensor, tr, patch, True), Patches(tensor, ts, patch, False)


def datasets(root, patch=11):
    return make_pair(*load_scene(root), patch)


def ablation_data(root, seed, patch=11):
    raw, tr, ts = load_scene(root)
    rng = np.random.default_rng(seed)
    train, test = stratified_holdout(np.maximum(tr, ts), 0.20, rng)
    inner, val = stratified_holdout(train, 0.10, rng)
    # Fit normalization independently on each phase's training centers.
    return make_pair(raw, inner, val, patch), make_pair(raw, train, test, patch)


def spatial_holdout(labels, seed, patch=11, fraction=0.15):
    """Select compact same-class neighborhoods and exclude overlapping fit patches."""
    rng = np.random.default_rng(seed)
    coords = np.argwhere(labels > 0)
    y = labels[tuple(coords.T)]
    # Two square patches intersect iff their Chebyshev distance is < patch.
    near = np.abs(np.subtract.outer(coords[:, 0], coords[:, 0])) < patch
    near &= np.abs(np.subtract.outer(coords[:, 1], coords[:, 1])) < patch
    valid = np.zeros(len(y), bool)
    excluded = valid.copy()
    classes, counts = np.unique(y, return_counts=True)
    sizes = np.floor(counts * fraction).astype(int)
    extra = round(len(y)*fraction) - sizes.sum()
    sizes[np.argsort(sizes - counts*fraction, kind="stable")[:extra]] += 1
    for cls, size in zip(classes, sizes):
        ids = np.flatnonzero(y == cls)
        if not 0 < size < len(ids):
            raise ValueError(f"Insufficient centers for class {cls}")
        xy = coords[ids]
        # Explore every anchor. Prefer regions that sacrifice fewer training centers.
        dist = ((xy[:, None] - xy[None, :])**2).sum(-1)
        candidates = ids[dist.argsort(axis=1, kind="stable")[:, :size]]
        def cost(group):
            return np.count_nonzero(near[group].any(0) & ~excluded) - np.count_nonzero(~excluded[group])
        chosen = min(rng.permutation(candidates), key=cost)
        valid[chosen] = True
        excluded |= near[chosen].any(0)
    if not np.array_equal(np.unique(y[~excluded]), classes):
        raise ValueError("Spatial buffer removed an entire class from training")

    def mask(index):
        result = np.zeros_like(labels)
        result[tuple(coords[index].T)] = y[index]
        return result
    return mask(~excluded), mask(valid), mask(excluded & ~valid)


def regularized_data(root, seed, patch=11):
    raw, tr, ts = load_scene(root)
    fit, val, gap = spatial_holdout(tr, seed, patch)
    train, test = make_pair(raw, fit, ts, patch)
    train.rotate = True
    return (train, Patches(train.image, val, patch, False), test,
            Patches(train.image, gap, patch, False))
