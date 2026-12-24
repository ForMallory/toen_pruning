"""Map the actual retained fused tokens back to the original spatial grid."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont


def font(size, bold=False):
    style = "-Bold" if bold else ""
    for name in (f"/usr/share/fonts/truetype/dejavu/DejaVuSans{style}.ttf",
                 "arialbd.ttf" if bold else "arial.ttf", f"DejaVuSans{style}.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def stretch(x):
    low, high = np.percentile(x, [2, 98], axis=(0, 1))
    return (np.clip((x - low) / np.maximum(high - low, 1e-6), 0, 1) * 255).astype("uint8")


def render(patch, stages, coord, label, prediction):
    side = patch.shape[-1]
    rgb = stretch(patch[[59, 39, 19]].transpose(1, 2, 0))
    height = np.repeat(stretch(patch[-1])[..., None], 3, axis=2)
    canvas = Image.new("RGB", (1080, 844), "#101c2b")
    draw = ImageDraw.Draw(canvas)
    white, muted, accent = "#f4f8fb", "#b9cad9", "#57e6c4"

    def text(x, y, s, size=19, color=white, bold=False, anchor="lm"):
        draw.text((x, y), s, font=font(size, bold), fill=color, anchor=anchor)

    text(32, 39, "Houston 2013   /   Token pruning", 30, bold=True)
    text(1046, 39, f"Class {label}    Prediction {prediction}", 20, accent, True, "rm")
    text(32, 79, f"Test center (row, col)  {tuple(map(int, coord))}      |      {side} x {side} spatial grid", 18, muted)
    titles = ("Input", "Block 1", "Block 2") if len(stages[-1]) == side**2 else ("Input", "Cropr 1", "Cropr 2")
    for j, (title, indices) in enumerate(zip(titles, stages)):
        left = 142 + j * 310
        text(left, 130, title, 22, bold=True)
        text(left + 286, 130, f"{len(indices)} / {side**2}", 19, accent, True, "rm")
        mask = np.zeros(side**2, dtype=bool)
        mask[indices] = True
        for row, (name, data) in enumerate((("HSI", rgb), ("LiDAR", height))):
            top = 158 + 310 * row
            if j == 0:
                text(31, top + 132, name, 22, bold=True)
                text(31, top + 160, "Composite" if not row else "Height", 16, muted)
            pixels = data.copy()
            pixels[~mask.reshape(side, side)] = (49, 65, 85)
            tile = Image.fromarray(pixels).resize((286, 286), Image.Resampling.NEAREST)
            canvas.paste(tile, (left, top))
            a = (side // 2) * 286 // side
            b = (side // 2 + 1) * 286 // side - 1
            draw.rectangle((left+a, top+a, left+b, top+b), outline=accent, width=3)
    draw.rectangle((142, 790, 162, 810), fill="#314155")
    text(174, 800, "Removed token", 17, muted)
    draw.rectangle((386, 790, 406, 810), outline=accent, width=3)
    text(418, 800, "Target pixel", 17, muted)
    text(1048, 800, "Same spatial mask for both modalities", 17, muted, anchor="rm")
    return canvas


@torch.inference_mode()
def save_comparisons(model, test, device, out):
    folder = Path(out) / "comparisons"
    folder.mkdir(exist_ok=True)
    # Fixed middle sample per class, independent of predictions and seed.
    samples = []
    for label in np.unique(test.targets):
        ids = np.flatnonzero(test.targets == label)
        samples.append(ids[len(ids) // 2])
    batch = torch.stack([test[i][0] for i in samples]).to(device)
    logits, _, stages = model.eval()(batch[:, :144], batch[:, 144:], return_positions=True)
    stages = [s.cpu().numpy() for s in stages]
    pred = logits.argmax(1).cpu().tolist()
    for j, (idx, patch) in enumerate(zip(samples, batch.cpu().numpy())):
        label = int(test.targets[idx]) + 1
        image = render(patch, [s[j] for s in stages], test.coords[idx], label, pred[j] + 1)
        image.save(folder / f"class_{label:02d}.png")
    print(f"Pruning comparisons: {folder.resolve()} ({len(samples)} PNGs)", flush=True)
