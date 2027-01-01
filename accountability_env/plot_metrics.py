"""Write a local HTML plot of train/eval loss, perplexity, and token accuracy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_metrics(path: Path) -> list[dict]:
    rows = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def series(rows: list[dict], key: str) -> list[dict]:
    points = []
    for row in rows:
        if key in row and "step" in row:
            points.append({"step": int(row["step"]), "value": float(row[key])})
    return points


def write_loss_plot(run_dir: Path) -> Path | None:
    run_dir = Path(run_dir)
    rows = load_metrics(run_dir / "metrics.jsonl")
    train_loss = series(rows, "loss")
    eval_loss = series(rows, "eval_loss")
    train_ppl = series(rows, "perplexity")
    eval_ppl = series(rows, "eval_perplexity")
    accuracy = series(rows, "mean_token_accuracy")
    eval_accuracy = series(rows, "eval_mean_token_accuracy")
    if not train_loss and not eval_loss:
        return None
    payload = {
        "train_loss": train_loss,
        "eval_loss": eval_loss,
        "train_perplexity": train_ppl,
        "eval_perplexity": eval_ppl,
        "train_accuracy": accuracy,
        "eval_accuracy": eval_accuracy,
        "latest": _latest(train_loss, eval_loss, train_ppl, eval_ppl, accuracy),
    }
    html = _html(payload, run_dir.name)
    path = run_dir / "loss.html"
    path.write_text(html, encoding="utf-8")
    return path


def _latest(train_loss, eval_loss, train_ppl, eval_ppl, accuracy) -> dict:
    latest = {}
    if train_loss:
        latest["step"] = train_loss[-1]["step"]
        latest["loss"] = train_loss[-1]["value"]
    if train_ppl:
        latest["perplexity"] = train_ppl[-1]["value"]
    if accuracy:
        latest["mean_token_accuracy"] = accuracy[-1]["value"]
    if eval_loss:
        latest["eval_loss"] = eval_loss[-1]["value"]
        latest["eval_step"] = eval_loss[-1]["step"]
    if eval_ppl:
        latest["eval_perplexity"] = eval_ppl[-1]["value"]
    return latest


def _html(payload: dict, title: str) -> str:
    data = json.dumps(payload)
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta http-equiv="refresh" content="15">
  <title>{title} loss</title>
  <style>
    body {{ font-family: ui-sans-serif, system-ui, sans-serif; margin: 24px; color: #1b1b1b; background: #fafafa; }}
    h1 {{ font-size: 20px; font-weight: 600; margin: 0 0 8px; }}
    .meta {{ color: #555; margin-bottom: 20px; }}
    .grid {{ display: grid; grid-template-columns: 1fr; gap: 20px; }}
    @media (min-width: 900px) {{ .grid {{ grid-template-columns: 1fr 1fr; }} }}
    figure {{ margin: 0; background: #fff; border: 1px solid #ddd; padding: 12px; }}
    figcaption {{ font-size: 14px; margin-bottom: 8px; }}
    svg {{ width: 100%; height: 260px; }}
    .axis {{ stroke: #888; stroke-width: 1; }}
    .gridline {{ stroke: #eee; stroke-width: 1; }}
    .train {{ fill: none; stroke: #c45c26; stroke-width: 2; }}
    .eval {{ fill: none; stroke: #2b6cb0; stroke-width: 2; }}
    .dot-train {{ fill: #c45c26; }}
    .dot-eval {{ fill: #2b6cb0; }}
    .legend {{ font-size: 13px; color: #444; }}
  </style>
</head>
<body>
  <h1>{title} training curves</h1>
  <p class="meta" id="latest"></p>
  <div class="grid">
    <figure>
      <figcaption>Loss</figcaption>
      <svg id="loss" viewBox="0 0 640 260" role="img" aria-label="Train and eval loss by step"></svg>
      <div class="legend">Orange: train loss. Blue: holdout eval loss.</div>
    </figure>
    <figure>
      <figcaption>Perplexity</figcaption>
      <svg id="ppl" viewBox="0 0 640 260" role="img" aria-label="Train and eval perplexity by step"></svg>
      <div class="legend">Orange: train perplexity. Blue: holdout eval perplexity.</div>
    </figure>
    <figure>
      <figcaption>Token accuracy</figcaption>
      <svg id="acc" viewBox="0 0 640 260" role="img" aria-label="Train and eval token accuracy by step"></svg>
      <div class="legend">Orange: train token accuracy. Blue: holdout eval token accuracy.</div>
    </figure>
  </div>
  <script>
    const data = {data};
    const latest = data.latest || {{}};
    const bits = [];
    if (latest.step != null) bits.push("step " + latest.step);
    if (latest.loss != null) bits.push("loss " + latest.loss.toFixed(4));
    if (latest.perplexity != null) bits.push("perplexity " + latest.perplexity.toFixed(2));
    if (latest.mean_token_accuracy != null) bits.push("token accuracy " + latest.mean_token_accuracy.toFixed(3));
    if (latest.eval_loss != null) bits.push("eval loss " + latest.eval_loss.toFixed(4));
    if (latest.eval_perplexity != null) bits.push("eval perplexity " + latest.eval_perplexity.toFixed(2));
    document.getElementById("latest").textContent = bits.join(" · ") || "Waiting for the first log line.";

    function draw(svgId, train, evalRows, yMin, yMax) {{
      const svg = document.getElementById(svgId);
      const w = 640, h = 260, l = 48, r = 16, t = 12, b = 32;
      const xs = train.concat(evalRows).map(d => d.step);
      const ys = train.concat(evalRows).map(d => d.value);
      const minX = Math.min(...xs, 0);
      const maxX = Math.max(...xs, 1);
      const minY = yMin != null ? yMin : Math.min(...ys);
      const maxY = yMax != null ? yMax : Math.max(...ys);
      const x = v => l + (v - minX) / (maxX - minX || 1) * (w - l - r);
      const y = v => t + (1 - (v - minY) / (maxY - minY || 1)) * (h - t - b);
      const ns = "http://www.w3.org/2000/svg";
      function el(name, attrs) {{
        const node = document.createElementNS(ns, name);
        for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
        return node;
      }}
      svg.appendChild(el("line", {{ class: "axis", x1: l, y1: h - b, x2: w - r, y2: h - b }}));
      svg.appendChild(el("line", {{ class: "axis", x1: l, y1: t, x2: l, y2: h - b }}));
      for (let i = 0; i <= 4; i++) {{
        const yy = t + i * (h - t - b) / 4;
        svg.appendChild(el("line", {{ class: "gridline", x1: l, y1: yy, x2: w - r, y2: yy }}));
        const label = el("text", {{ x: 6, y: yy + 4, "font-size": 11, fill: "#555" }});
        label.textContent = (maxY - i * (maxY - minY) / 4).toFixed(2);
        svg.appendChild(label);
      }}
      function line(rows, cls, dot) {{
        if (!rows.length) return;
        const d = rows.map((p, i) => (i ? "L" : "M") + x(p.step) + " " + y(p.value)).join(" ");
        svg.appendChild(el("path", {{ class: cls, d }}));
        rows.forEach(p => svg.appendChild(el("circle", {{ class: dot, cx: x(p.step), cy: y(p.value), r: 3 }})));
      }}
      line(train, "train", "dot-train");
      line(evalRows, "eval", "dot-eval");
    }}
    draw("loss", data.train_loss, data.eval_loss);
    draw("ppl", data.train_perplexity, data.eval_perplexity);
    draw("acc", data.train_accuracy, data.eval_accuracy, 0, 1);
  </script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    path = write_loss_plot(args.run_dir)
    print(path if path else "no loss rows yet")


if __name__ == "__main__":
    main()
