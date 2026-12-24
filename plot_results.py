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


def plot_history(out, selection):
    with (out / "metrics.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    best, last = selection["best_epoch"], len(rows)
    reason = "Early stop" if selection["early_stopped"] else "Epoch limit"
    canvas = Image.new("RGB", (1130, 870), "white")
    draw = ImageDraw.Draw(canvas)
    ink = "#172c47"
    colors = ["#1167ab", "#a33e02", "#00845f"]
    draw.text((36, 22), f"{out.name}   /   Best epoch {best}     {reason} {last}",
              font=font(27, True), fill=ink)
    for j, label in enumerate(["Train (evaluation)", "Validation", "Test"]):
        draw.text((38+j*280, 74), label, font=font(20, True), fill=colors[j])
    for panel, (label, fields) in enumerate([
            ("Main cross-entropy", ["train_ce", "val_loss", "test_loss"]),
            ("Overall accuracy (%)", ["train_OA", "val_OA", "OA"])]):
        top = 165 + 365*panel
        draw.text((38, top-46), label, font=font(21, True), fill=ink)
        series = [[float(r[k]) for r in rows] for k in fields]
        low = 0 if not panel else max(0, int(min(map(min, series)))-2)
        high = max(0.01, max(map(max, series))*1.05) if not panel else 100
        def xpos(step):
            return 106 + (step-1)*965/max(1, last-1)
        for tick in range(6):
            y = top+245-49*tick
            draw.line((106, y, 1071, y), fill="#dbe1e9")
            draw.text((94, y), f"{low+(high-low)*tick/5:.3f}" if not panel else
                      f"{low+(high-low)*tick/5:.1f}", anchor="rm", font=font(16), fill=ink)
        for step in sorted({1, last, *(round(1+j*(last-1)/8) for j in range(1, 8))}):
            draw.text((xpos(step), top+264), str(step), anchor="mm", font=font(16), fill=ink)
        for step, color in [(last, "#8795a9"), (best, "#a64bb0")]:
            draw.line((xpos(step), top, xpos(step), top+245), fill=color, width=3)
        for values, color in zip(series, colors):
            pts = [(xpos(i), top+245*(high-v)/(high-low)) for i, v in enumerate(values, 1)]
            if last > 1:
                draw.line(pts, fill=color, width=3)
            x, y = pts[best-1]
            draw.ellipse((x-5, y-5, x+5, y+5), fill=color)
    draw.text((560, 844), "Epoch    |    Purple: selected by validation loss    |    Gray: last epoch",
              anchor="mm", font=font(17), fill=ink)
    canvas.save(out / "history.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    plot(parser.parse_args().summary)
