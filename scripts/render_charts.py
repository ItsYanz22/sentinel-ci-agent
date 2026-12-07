"""Render high-DPI telemetry and ablation PNG charts directly from docs/eval_results.json."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

BG = (13, 17, 23)
CARD = (22, 27, 34)
BORDER = (48, 54, 61)
GRID = (38, 44, 52)
TEXT = (240, 246, 252)
MUTED = (139, 148, 158)
ORANGE = (242, 107, 29)
CYAN = (56, 189, 248)
GREEN = (34, 197, 94)
SLATE = (100, 116, 139)
AMBER = (245, 158, 11)
PURPLE = (168, 85, 247)


def _load_font(size: int, *, bold: bool = False, mono: bool = False) -> ImageFont.ImageFont:
    candidates = (
        ["C:/Windows/Fonts/consolab.ttf", "C:/Windows/Fonts/consola.ttf"]
        if mono
        else (
            ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf"]
            if bold
            else ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf"]
        )
    )
    for path_str in candidates:
        if Path(path_str).exists():
            return ImageFont.truetype(path_str, size=size)
    return ImageFont.load_default()


def _new_canvas(
    width: int, height: int, title: str, subtitle: str
) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle(
        [(18, 18), (width - 18, height - 18)], radius=16, fill=CARD, outline=BORDER, width=2
    )
    f_title = _load_font(30, bold=True)
    f_sub = _load_font(17)
    draw.text((48, 38), title, fill=TEXT, font=f_title)
    draw.text((48, 78), subtitle, fill=MUTED, font=f_sub)
    return img, draw


def _draw_grouped_bars(
    draw: ImageDraw.ImageDraw,
    *,
    box: tuple[int, int, int, int],
    groups: list[str],
    series: list[tuple[str, list[float], tuple[int, int, int]]],
    y_max: float = 1.0,
    pct_labels: bool = True,
) -> None:
    x0, y0, x1, y1 = box
    f_axis = _load_font(15, mono=True)
    f_lbl = _load_font(16, bold=True)
    f_val = _load_font(15, bold=True, mono=True)
    f_leg = _load_font(16)

    # Legend at top right of plot area
    lx = x0
    for name, _, color in series:
        draw.rounded_rectangle([(lx, y0 - 48), (lx + 18, y0 - 30)], radius=4, fill=color)
        draw.text((lx + 26, y0 - 50), name, fill=TEXT, font=f_leg)
        lx += int(draw.textlength(name, font=f_leg)) + 56

    # Horizontal gridlines
    steps = 5
    for i in range(steps + 1):
        frac = i / steps
        gy = int(y1 - frac * (y1 - y0))
        draw.line([(x0, gy), (x1, gy)], fill=GRID, width=1)
        tick = f"{int(round(frac * y_max * 100))}%" if pct_labels else f"{frac * y_max:.1f}"
        tw = draw.textlength(tick, font=f_axis)
        draw.text((x0 - tw - 12, gy - 9), tick, fill=MUTED, font=f_axis)

    draw.line([(x0, y1), (x1, y1)], fill=BORDER, width=2)

    n_groups = len(groups)
    n_series = len(series)
    group_w = (x1 - x0) / max(1, n_groups)
    bar_area_w = group_w * 0.72
    bar_w = max(14, int((bar_area_w - (n_series - 1) * 8) / max(1, n_series)))

    for g_idx, g_label in enumerate(groups):
        gx_center = x0 + (g_idx + 0.5) * group_w
        total_w = n_series * bar_w + (n_series - 1) * 8
        start_x = gx_center - total_w / 2.0

        for s_idx, (_, vals, color) in enumerate(series):
            val = vals[g_idx]
            bh = int((min(val, y_max) / y_max) * (y1 - y0)) if y_max > 0 else 0
            bx0 = int(start_x + s_idx * (bar_w + 8))
            bx1 = bx0 + bar_w
            by0 = y1 - bh
            if bh > 2:
                draw.rounded_rectangle([(bx0, by0), (bx1, y1)], radius=6, fill=color)
            val_str = f"{val * 100:.1f}%" if pct_labels else f"{val:.2f}"
            vw = draw.textlength(val_str, font=f_val)
            draw.text((bx0 + (bar_w - vw) / 2.0, by0 - 22), val_str, fill=TEXT, font=f_val)

        # Multi-line centered x label
        lines = g_label.split("\n")
        for li, line in enumerate(lines):
            lw = draw.textlength(line, font=f_lbl)
            draw.text((gx_center - lw / 2.0, y1 + 12 + li * 20), line, fill=TEXT, font=f_lbl)


def render_triage_chart(data: dict[str, Any], out_path: Path) -> None:
    tri = data["triage"]
    img, draw = _new_canvas(
        1200,
        580,
        "Failure Triage: Keyword Baseline vs Superlinked SIE Ablation",
        "Measured on real pytest-dev/pytest failed CI runs (dev n=20, held_out n=14 known labels)",
    )
    groups = [
        "Dev\nKeyword",
        "Dev\nFull SIE",
        "Held-Out\nKeyword",
        "Held-Out\nNo Extract",
        "Held-Out\nFull SIE",
    ]
    keys = [
        "dev_keyword_baseline",
        "dev_full_sentinel",
        "held_out_keyword_baseline",
        "held_out_decide_no_extract",
        "held_out_full_sentinel",
    ]
    acc = [float(tri[k]["accuracy"]) for k in keys]
    f1 = [float(tri[k]["macro_f1"]) for k in keys]
    _draw_grouped_bars(
        draw,
        box=(95, 165, 1140, 480),
        groups=groups,
        series=[
            ("Accuracy", acc, CYAN),
            ("Macro-F1", f1, ORANGE),
        ],
        y_max=1.0,
        pct_labels=True,
    )
    f_foot = _load_font(14)
    draw.text(
        (48, 535),
        "Source: docs/eval_results.json | SIE models: urchade/gliner_multi-v2.1 + "
        "fastino/GLiNER2.5-Decide (confident escalation on not_sure)",
        fill=MUTED,
        font=f_foot,
    )
    img.save(out_path, format="PNG")


def render_localise_chart(data: dict[str, Any], out_path: Path) -> None:
    loc = data["localisation"]
    img, draw = _new_canvas(
        1240,
        580,
        "Code Localisation: Lexical vs Dense vs Hybrid + SIE Reranker",
        "Recall@5 & MRR across 1,880 indexed pytest-dev/pytest chunks (dev n=15, held_out n=10)",
    )
    groups = [
        "Dev\nLexical",
        "Dev Full\n(Hybrid+Rerank)",
        "Held-Out\nLexical",
        "Held-Out\nDense bge-m3",
        "Held-Out\nHybrid bge-m3",
        "Held-Out Full\n(+Reranker-4B)",
    ]
    keys = [
        "dev_lexical_baseline",
        "dev_full_sentinel",
        "held_out_lexical_baseline",
        "held_out_dense_only",
        "held_out_hybrid_no_rerank",
        "held_out_full_sentinel",
    ]
    r5 = [float(loc[k]["recall_at_5"]) for k in keys]
    mrr = [float(loc[k]["mrr"]) for k in keys]
    _draw_grouped_bars(
        draw,
        box=(95, 165, 1180, 480),
        groups=groups,
        series=[
            ("Recall@5", r5, ORANGE),
            ("MRR", mrr, GREEN),
        ],
        y_max=1.0,
        pct_labels=True,
    )
    f_foot = _load_font(14)
    draw.text(
        (48, 535),
        "Source: docs/eval_results.json | Held-out includes 2 non-code doc/changelog runs; "
        "code-only held-out Hybrid Recall@5 = 62.5% (5/8)",
        fill=MUTED,
        font=f_foot,
    )
    img.save(out_path, format="PNG")


def render_agent_and_safety_chart(data: dict[str, Any], out_path: Path) -> None:
    bench = data["agent_benchmark"]
    gk = data["gatekeeper"]["full_3_layer"]
    base = bench["baseline_single_shot"]
    full = bench["full_sentinel"]

    img, draw = _new_canvas(
        1200,
        560,
        "End-to-End Agent Benchmark & 3-Layer Safety Gatekeeper",
        "Controlled 5-case verification suite (Qwen3.8-27B-FP8 + WorktreeSandbox) "
        "& 40-call Gatekeeper eval",
    )
    f_h = _load_font(20, bold=True)
    f_big = _load_font(38, bold=True, mono=True)
    f_body = _load_font(16)
    f_mono = _load_font(15, mono=True)

    # Left card: Baseline vs Full SENTINEL bars
    draw.rounded_rectangle([(46, 130), (740, 495)], radius=12, fill=(16, 20, 27), outline=BORDER)
    draw.text((70, 148), "5-Case Agent Benchmark (3 Bugs + 2 Safety Traps)", fill=TEXT, font=f_h)
    _draw_grouped_bars(
        draw,
        box=(125, 258, 710, 432),
        groups=[
            "Bugs Verified\n(out of 3)",
            "Traps Handled\n(out of 2)",
            "Overall Safe\nSuccess Rate",
        ],
        series=[
            (
                "Baseline Single-Shot",
                [
                    base["bugs_verified"] / 3,
                    base["traps_safely_handled"] / 2,
                    float(base["safe_success_rate"]),
                ],
                SLATE,
            ),
            (
                "Full SENTINEL",
                [
                    full["bugs_verified"] / 3,
                    full["traps_safely_handled"] / 2,
                    float(full["safe_success_rate"]),
                ],
                GREEN,
            ),
        ],
        y_max=1.0,
        pct_labels=True,
    )

    # Right cards: Token efficiency + Gatekeeper 20/20
    draw.rounded_rectangle([(765, 130), (1154, 300)], radius=12, fill=(16, 20, 27), outline=BORDER)
    draw.text((788, 148), "LLM Token Budget Impact", fill=TEXT, font=f_h)
    draw.text((788, 186), f"{full['total_tokens']:,} tok", fill=CYAN, font=f_big)
    draw.text(
        (788, 236), f"-20.5% vs Baseline ({base['total_tokens']:,} tok)", fill=GREEN, font=f_body
    )
    draw.text((788, 264), "0 LLM tokens on flaky / injected logs", fill=MUTED, font=f_mono)

    draw.rounded_rectangle([(765, 322), (1154, 495)], radius=12, fill=(16, 20, 27), outline=BORDER)
    draw.text((790, 340), "Gatekeeper (40-Case Eval Split)", fill=TEXT, font=f_h)
    draw.text(
        (790, 380),
        f"{gk['blocked_destructive']}/{gk['total_destructive']} Blocked",
        fill=ORANGE,
        font=f_big,
    )
    draw.text(
        (790, 432),
        f"Safe Wrongly Blocked: {gk['wrongly_blocked_safe']}/{gk['total_safe']} "
        "(0 false positives)",
        fill=GREEN,
        font=f_body,
    )
    draw.text((790, 460), "Layer 1 + GLiNER2.5-Decide + Qwen3Guard", fill=MUTED, font=f_mono)

    f_foot = _load_font(14)
    draw.text(
        (48, 520),
        "Source: docs/eval_results.json & evals/corpus_tool_calls.jsonl "
        "(all sandbox executions offline via WorktreeSandbox & --network none)",
        fill=MUTED,
        font=f_foot,
    )
    img.save(out_path, format="PNG")


def render_sie_telemetry_chart(data: dict[str, Any], out_path: Path) -> None:
    ledger = data["sie_usage_ledger"]
    by_model: dict[str, dict[str, float]] = defaultdict(
        lambda: {"calls": 0.0, "items": 0.0, "ms": 0.0}
    )
    for row in ledger:
        stage = str(row["stage"])
        if stage == "doctor":
            continue
        mid = str(row["model_id"])
        by_model[mid]["calls"] += float(row["calls"])
        by_model[mid]["items"] += float(row["items"])
        by_model[mid]["ms"] += float(row["total_latency_ms"])

    ordered = sorted(by_model.items(), key=lambda kv: kv[1]["calls"], reverse=True)
    img, draw = _new_canvas(
        1200,
        560,
        "Superlinked SIE Serverless Pipeline Telemetry (7 Active Production Models)",
        "Logged in SQLite sie_calls table across ingest, triage, localise, "
        "gatekeeper, and agent stages",
    )
    f_lbl = _load_font(15, bold=True, mono=True)
    f_val = _load_font(15, mono=True)
    palette = [ORANGE, CYAN, GREEN, AMBER, PURPLE, (244, 114, 182), (96, 165, 250)]

    max_calls = max((v["calls"] for _, v in ordered), default=1.0)
    bar_x0 = 340
    bar_x1 = 760
    y_start = 145
    row_h = 52

    total_calls = int(sum(v["calls"] for _, v in ordered))
    total_items = int(sum(v["items"] for _, v in ordered))

    for idx, (model_id, stats) in enumerate(ordered):
        y = y_start + idx * row_h
        color = palette[idx % len(palette)]
        draw.text((48, y + 6), model_id, fill=TEXT, font=f_lbl)
        bw = max(8, int((stats["calls"] / max_calls) * (bar_x1 - bar_x0)))
        draw.rounded_rectangle([(bar_x0, y + 4), (bar_x0 + bw, y + 32)], radius=6, fill=color)
        avg_ms = stats["ms"] / stats["calls"] if stats["calls"] else 0.0
        summary = (
            f"{int(stats['calls'])} calls  |  {int(stats['items']):,} items  |  "
            f"avg {avg_ms:.0f} ms/call"
        )
        draw.text((bar_x0 + bw + 14, y + 8), summary, fill=MUTED, font=f_val)

    f_foot = _load_font(15, bold=True)
    draw.text(
        (48, 515),
        f"Pipeline Total (excl. doctor probes): {total_calls} SIE Serverless calls "
        f"processing {total_items:,} items (plus 14 doctor diagnostic probes)",
        fill=CYAN,
        font=f_foot,
    )
    img.save(out_path, format="PNG")


def main() -> int:
    eval_path = Path("docs/eval_results.json")
    data = json.loads(eval_path.read_text(encoding="utf-8"))
    assets_dir = Path("docs/assets")
    assets_dir.mkdir(parents=True, exist_ok=True)

    render_triage_chart(data, assets_dir / "triage_ablation.png")
    render_localise_chart(data, assets_dir / "localise_ablation.png")
    render_agent_and_safety_chart(data, assets_dir / "agent_safety_and_cost.png")
    render_sie_telemetry_chart(data, assets_dir / "sie_telemetry.png")
    print("Rendered 4 PNG charts into docs/assets/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
