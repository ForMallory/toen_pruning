"""Forward-only estimates and measurements for HoustonCropr."""
from statistics import median
from time import perf_counter

import torch


def estimate_flops(model):
    """Per patch, count two FLOPs per MAC. All convolutions preserve resolution."""
    n, d = model.pos.shape[1:]
    macs = n * sum(layer.weight.numel() for layer in model.modules()
                   if isinstance(layer, torch.nn.Conv2d))
    for i, block in enumerate(model.blocks):
        # QKV, output projection, attention scores, attention values and FFN.
        macs += n * (4*d*d + 2*n*d + 2*d*block.linear1.out_features)
        if i < len(model.routers):
            macs += n*d
            n = model.routers[i].keep
    return 2 * (macs + model.head[-1].weight.numel())


@torch.inference_mode()
def benchmark(model, test, batch_size):
    device = model.pos.device
    cuda = device.type == "cuda"
    model.eval()
    batch = torch.stack([test[i][0] for i in range(min(batch_size, len(test)))]).to(device)
    h, l = batch[:, :144], batch[:, 144:]
    for _ in range(10):
        model(h, l)
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    times = []
    for _ in range(5):
        start = perf_counter()
        for _ in range(20):
            model(h, l)
        if cuda:
            torch.cuda.synchronize(device)
        times.append((perf_counter() - start) / 20)
    seconds = median(times)
    peak = torch.cuda.max_memory_allocated(device) / 2**20 if cuda else None
    return dict(MFLOPs=estimate_flops(model)/1e6, batch_ms=seconds*1000,
                samples_per_s=len(batch)/seconds, peak_gpu_MiB=peak,
                bench_batch=len(batch), hardware=torch.cuda.get_device_name(device) if cuda else str(device))
