"""Render a summary CSV using Pillow, also available on headless machines."""
import argparse
import csv
from pathlib import Path

from PIL import Image, ImageDraw
from visualize import font


def plot(path):
    with Path(path).open(encoding="utf8") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: float(r["pruning_pct"]))
    if not rows:
        raise ValueError("Empty summary")
    image = Image.new("RGB", (1400, 1020), "#f3f6fa")
    draw = ImageDraw.Draw(image)
    ink, muted = "#142947", "#526580"
    draw.text((48, 32), "Houston 2013   /   Token pruning", font=font(34, True), fill=ink)
    phase = "Validation-selected epoch" if "best_epoch" in rows[0] else f"Final epoch {rows[0]['epochs']}"
    draw.text((48, 90), f"{phase}    |    Seed {rows[0]['seed']}    |    "
              f"Batch {rows[0]['bench_batch']}    |    {rows[0]['hardware']}", font=font(21), fill=muted)
    panels = [("OA", "Overall accuracy (%)", "#1767a7"), ("AA", "Average accuracy (%)", "#107968"),
              ("MFLOPs", "Estimated MFLOPs per sample", "#7447ad"),
              ("samples_per_s", "Throughput (samples/s)", "#ae511a")]
    for i, (field, label, color) in enumerate(panels):
        x, y = 42 + 670*(i % 2), 145 + 415*(i // 2)
        draw.rounded_rectangle((x, y, x+646, y+391), radius=14, fill="white")
        draw.text((x+24, y+18), label, font=font(22, True), fill=ink)
        values = [float(r[field]) for r in rows]
        span = max(max(values)-min(values), 1)
        low, high = max(0, min(values)-span*0.25), max(values)+span*0.28
        for j in range(5):
            h = y + 306 - j*56
            draw.line((x+91, h, x+620, h), fill="#dce4ee")
            draw.text((x+81, h), f"{low+(high-low)*j/4:.1f}", font=font(15),
                      fill=muted, anchor="rm")
        points = [(x+121+(470*j/(len(rows)-1) if len(rows)>1 else 235),
                   y+306-224*(v-low)/(high-low)) for j, v in enumerate(values)]
        if len(points) > 1:
            draw.line(points, fill=color, width=3)
        for (px, py), v, r in zip(points, values, rows):
            draw.ellipse((px-5, py-5, px+5, py+5), fill=color)
            draw.text((px, py-12), f"{v:.2f}" if i < 2 else f"{v:.1f}" if i == 2 else f"{v:.0f}",
                      anchor="mb", font=font(15, True), fill=ink, stroke_width=2, stroke_fill="white")
            draw.text((px, y+330), r["experiment"], anchor="mm", font=font(16, True), fill=ink)
            draw.text((px, y+358), f"{float(r['pruning_pct']):.1f}%", anchor="mm", font=font(15), fill=muted)
    draw.text((700, 988), "Experiment and percentage of original tokens removed after stage 2",
              anchor="mm", font=font(18), fill=muted)
    image.save(Path(path).with_name("curves.png"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    plot(parser.parse_args().summary)
