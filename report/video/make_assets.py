"""Collect and generate every asset for the midterm presentation video.

Run from the repo root:
    python report/video/make_assets.py

Inputs:
  * figures already in this branch (results/figures/...);
  * Part 1a / 2a figures read straight from the teammate branch (git show origin/part1a-2a:...);
  * raw float depth for the videos (results/raw/..., not in git; copy from the server first):
      results/raw/davis_frames/frames.npz, results/raw/part1b_da2/depth.npz,
      results/raw/part2b_vda/depth.npz, results/raw/p3_a_A3/depth.npz
Videos need imageio + imageio-ffmpeg (pip install imageio imageio-ffmpeg).

Every number drawn on a generated slide is copied from a JSON/MD file listed next to it.
"""
import json
import os
import shutil
import subprocess
import sys
from io import BytesIO

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "report", "video")
TEAM_BRANCH = "origin/part1a-2a"
FIG = os.path.join(ROOT, "results", "figures")
RAW = os.path.join(ROOT, "results", "raw")

# 16:9 slide figures
W_IN, H_IN, DPI = 16, 9, 120  # 1920 x 1080
C_DA, C_VDA, C_B1, C_B2, C_A = "#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#d62728"
plt.rcParams.update({"font.size": 18, "axes.titlesize": 20, "axes.labelsize": 18,
                     "legend.fontsize": 16, "xtick.labelsize": 15, "ytick.labelsize": 15})


def p(*parts):
    path = os.path.join(OUT, *parts)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path


def copy(src, *dst):
    shutil.copy2(os.path.join(ROOT, src), p(*dst))


def from_branch(src, *dst):
    data = subprocess.run(["git", "-C", ROOT, "show", f"{TEAM_BRANCH}:{src}"],
                          check=True, capture_output=True).stdout
    with open(p(*dst), "wb") as f:
        f.write(data)


def branch_image(src):
    data = subprocess.run(["git", "-C", ROOT, "show", f"{TEAM_BRANCH}:{src}"],
                          check=True, capture_output=True).stdout
    return Image.open(BytesIO(data)).convert("RGB")


def savefig(fig, *dst):
    fig.savefig(p(*dst), dpi=DPI, facecolor="white")
    plt.close(fig)


def font(size, bold=False):
    path = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans",
                                                             weight="bold" if bold else "normal"))
    return ImageFont.truetype(path, size)


def load_json(rel):
    with open(os.path.join(ROOT, rel)) as f:
        return json.load(f)


# ---------------------------------------------------------------- copies of existing figures
def collect_existing():
    # 01 approach: nothing to copy (diagram is generated)
    # 02 baseline
    sg = "part1/classical_stereo/results/sgbm_final/"
    from_branch(sg + "figures/Teddy/comparison.png", "02_baseline", "1a_stereo", "teddy_comparison.png")
    from_branch(sg + "figures/Motorcycle/comparison.png", "02_baseline", "1a_stereo", "backup_motorcycle_comparison.png")
    from_branch(sg + "metrics.png", "02_baseline", "1a_stereo", "per_scene_metrics.png")
    md = "part2/metric_depth/results/nyu_test_vits/"
    from_branch(md + "figures/nyu_0001.png", "02_baseline", "2a_metric_depth", "nyu_0001_typical.png")
    from_branch(md + "figures/nyu_1102.png", "02_baseline", "2a_metric_depth", "backup_nyu_1102_median.png")
    from_branch(md + "distribution.png", "02_baseline", "2a_metric_depth", "backup_per_image_distribution.png")
    copy("results/figures/part1b_2b_davis/frames.png", "02_baseline", "1b2b_video_setup", "frames_da2_vs_vda.png")
    # 03 results
    d = "results/figures/part1b_2b_davis/"
    copy(d + "flicker_qualitative.png", "03_results", "2_flicker", "flicker_qualitative.png")
    copy(d + "xt_slice.png", "03_results", "2_flicker", "backup_xt_slice_full.png")
    copy(d + "flicker_analysis.png", "03_results", "2_flicker", "backup_flicker_analysis.png")
    copy(d + "temporal_eval/m1_drift_farneback.png", "03_results", "3_drift", "backup_m1_drift_original.png")
    copy(d + "hard_cases.png", "03_results", "4_hard_cases", "video_hard_cases_full.png")
    from_branch(sg + "failure_cases/PianoL_crop.png", "03_results", "4_hard_cases", "stereo_PianoL_lamp.png")
    from_branch(sg + "failure_cases/Jadeplant_crop.png", "03_results", "4_hard_cases", "backup_stereo_Jadeplant.png")
    from_branch(md + "figures/nyu_0088.png", "03_results", "4_hard_cases", "metric_nyu_0088_bookstore.png")
    from_branch(md + "figures/nyu_0469.png", "03_results", "4_hard_cases", "backup_metric_nyu_0469_mirror.png")
    # 04 future
    a = "results/figures/part3/improve_a/"
    copy(a + "a_d0_frequency.png", "04_future", "A_flicker", "a_d0_frequency.png")
    copy(a + "a_xt_slices.png", "04_future", "A_flicker", "a_xt_slices.png")
    b = "results/figures/part3/improve_b/"
    copy(b + "causal_shift.png", "04_future", "B_drift", "backup_causal_shift_all4.png")
    copy(b + "temporal_eval/m1_drift_farneback.png", "04_future", "B_drift", "backup_m1_drift_all_variants.png")
    # teammate's update of 2026-11-15 (ca17380): stereo ablation, GPU study, Part 3 metric scale calibration
    from_branch("report/audit/stereo_tradeoff.png", "02_baseline", "1a_stereo", "stereo_tradeoff.png")
    from_branch("part2/metric_depth/results/nyu_gpu_resolution_v1/figures/scale_and_focal.png",
                "02_baseline", "2a_metric_depth", "backup_gpu_scale_and_focal.png")
    c = "part3/metric_scale_calibration/results/nyu_global_scale_v1/"
    from_branch(c + "demo/nyu_0001_demo.png", "04_future", "C_metric_calibration", "blur_demo_nyu_0001.png")
    from_branch(c + "demo/nyu_0517_demo.png", "04_future", "C_metric_calibration", "backup_blur_demo_nyu_0517.png")
    from_branch(c + "figures/paired_changes.png", "04_future", "C_metric_calibration", "paired_changes.png")
    from_branch(c + "figures/development_scales.png", "04_future", "C_metric_calibration", "backup_development_scales.png")
    from_branch(c + "figures/nyu_0088.png", "04_future", "C_metric_calibration", "backup_nyu_0088_calibrated.png")
    from_branch(c + "figures/nyu_0777.png", "04_future", "C_metric_calibration", "backup_nyu_0777_degraded.png")
    from_branch("part3/round2_calibration_refinement/results/round2_v1/figures/test_changes.png",
                "04_future", "C_metric_calibration", "backup_round2_test_changes.png")


# ---------------------------------------------------------------- 00 / 01: title and workflow
def make_title(frames, vda, norm):
    t = 43
    rgb = frames[t]
    dep = colorize(np.clip(vda[t] / norm["VDA-S (video)"][1], 0, 1))
    canvas = Image.new("RGB", (1920, 540), "white")
    canvas.paste(Image.fromarray(rgb).resize((960, 540)), (0, 0))
    canvas.paste(Image.fromarray(dep).resize((960, 540)), (960, 0))
    canvas.save(p("00_title", "title_rgb_depth_frame43.png"))


def box(ax, x, y, w, h, title, body, color, title_size=17, body_size=13.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                                fc=color, ec="#333333", lw=1.5))
    ax.text(x + w / 2, y + h - 0.035, title, ha="center", va="top", fontsize=title_size, weight="bold")
    ax.text(x + w / 2, y + h - 0.095, body, ha="center", va="top", fontsize=body_size, linespacing=1.45)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", lw=2.2, color="#333333", mutation_scale=22))


def make_workflow():
    fig = plt.figure(figsize=(W_IN, H_IN))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.5, 0.965, "Project pipeline: four baselines, one temporal problem, two improvements",
            ha="center", va="top", fontsize=24, weight="bold")

    # group frames
    for x, w, lab, col in [(0.02, 0.43, "Accuracy  (with ground truth)", "#eef4fb"),
                           (0.55, 0.43, "Temporal consistency  (no depth ground truth)", "#fdf3e7")]:
        ax.add_patch(FancyBboxPatch((x, 0.38), w, 0.52, boxstyle="round,pad=0.005,rounding_size=0.02",
                                    fc=col, ec="#999999", lw=1.2, ls="--"))
        ax.text(x + w / 2, 0.885, lab, ha="center", va="top", fontsize=18, style="italic", color="#444444")

    green, blue = "#d9f0d3", "#d6e6f5"
    box(ax, 0.04, 0.62, 0.39, 0.21, "Part 1a  Classical stereo",
        "OpenCV SGBM, one fixed setting\nMiddlebury v3, 15 pairs  ·  Z = f·B / (d + doffs)\n"
        "disparity MAE 1.97 px  ·  valid 76%", green)
    box(ax, 0.04, 0.40, 0.39, 0.20, "Part 2a  Single-image metric depth",
        "UniDepthV2-S, RGB only, no scale fitting\nNYU Depth V2, 654 test images\n"
        "AbsRel 0.111  ·  δ1 89.4%", green)
    box(ax, 0.57, 0.68, 0.19, 0.15, "Part 1b  Frame-wise",
        "Depth Anything V2-S\nevery frame alone", blue, 16, 13)
    box(ax, 0.775, 0.68, 0.19, 0.15, "Part 2b  Video",
        "Video Depth Anything-S\n32-frame windows", blue, 16, 13)
    box(ax, 0.57, 0.40, 0.395, 0.22, "Temporal evaluation (same 70 frames)",
        "DAVIS rollercoaster  ·  fixed normalization per clip\nflow-compensated error  ·  scale jumps\n"
        "long-range drift  ·  edges  ·  flow error floor\n(Farnebäck + RAFT)", "#fff2cc", 16, 13)
    arrow(ax, 0.665, 0.68, 0.70, 0.625)
    arrow(ax, 0.87, 0.68, 0.835, 0.625)

    # part 3
    ax.add_patch(FancyBboxPatch((0.02, 0.04), 0.96, 0.27, boxstyle="round,pad=0.005,rounding_size=0.02",
                                fc="#f6f6f6", ec="#999999", lw=1.2, ls="--"))
    ax.text(0.04, 0.30, "Part 3  Temporal scale registration  (post-processing, no retraining)",
            ha="left", va="top", fontsize=18, style="italic", color="#444444")
    box(ax, 0.04, 0.06, 0.30, 0.19, "A: frame-wise flicker",
        "smooth per-frame scale field\n+ flow-guided fusion", "#f8d7da", 16, 13.5)
    box(ax, 0.36, 0.06, 0.30, 0.19, "B: window-seam drift",
        "causal test, then re-stitch\nVDA windows (network unchanged)", "#f8d7da", 16, 13.5)
    box(ax, 0.68, 0.06, 0.28, 0.19, "Demo & report",
        "depth-aware background blur\noriginal vs improved", "#e2e2e2", 16, 13.5)
    arrow(ax, 0.767, 0.40, 0.767, 0.315)
    ax.text(0.775, 0.355, "problems found here", fontsize=13, style="italic", color="#444444", va="center")
    savefig(fig, "01_approach", "workflow.png")


# ---------------------------------------------------------------- table slides
def table_slide(title, header, rows, dst, note=None, highlight_col=None, col_w=None, warn_cells=()):
    fig = plt.figure(figsize=(W_IN, H_IN))
    ax = fig.add_axes([0.03, 0.14, 0.94, 0.70])
    ax.axis("off")
    fig.text(0.5, 0.92, title, ha="center", va="center", fontsize=28, weight="bold")
    tab = ax.table(cellText=rows, colLabels=header, loc="center", cellLoc="center",
                   colWidths=col_w)
    tab.auto_set_font_size(False)
    tab.set_fontsize(19)
    tab.scale(1, 3.2)
    for (r, c), cell in tab.get_celld().items():
        cell.set_edgecolor("#bbbbbb")
        if r == 0:
            cell.set_facecolor("#3b4a5a")
            cell.set_text_props(color="white", weight="bold")
        elif c == 0:
            cell.set_facecolor("#f2f2f2")
            cell.set_text_props(weight="bold", ha="left")
            cell.PAD = 0.03
        if highlight_col is not None and c == highlight_col and r > 0:
            cell.set_facecolor("#e3f2e1")
            cell.set_text_props(weight="bold")
        if (r, c) in warn_cells:
            cell.set_facecolor("#fde2e1")
            cell.set_text_props(weight="bold", color="#a01010")
    if note:
        fig.text(0.5, 0.06, note, ha="center", va="center", fontsize=14, color="#555555", wrap=True)
    savefig(fig, *dst)


def make_tables():
    table_slide("Part 1a  Classical stereo (SGBM) on Middlebury",
                ["", "Value"],
                [["Scenes", "15 pairs, quarter resolution, one fixed setting"],
                 ["Mean disparity error (per-scene average)", "1.97 px"],
                 ["Valid predictions", "76.0 %"],
                 ["Best / worst scene", "Teddy 0.71 px  /  PianoL 6.14 px"],
                 ["Time", "35.7 ms / pair (CPU, 1 thread)"]],
                ("02_baseline", "1a_stereo", "stereo_numbers.png"), col_w=[0.42, 0.50],
                note="Source: part1/classical_stereo/results/sgbm_final/REPORT.md (branch part1a-2a)")
    table_slide("Part 2a  UniDepthV2-S on NYU Depth V2",
                ["", "Value"],
                [["Test images", "654 (official split), RGB only"],
                 ["Scale fitting on test set", "none  ·  no GT intrinsics"],
                 ["AbsRel  ↓", "0.111"],
                 ["RMSE  ↓", "0.393 m"],
                 ["δ1  ↑", "89.4 %"],
                 ["Time", "1.12 s / image (CPU FP32)"]],
                ("02_baseline", "2a_metric_depth", "nyu_numbers.png"), col_w=[0.42, 0.50],
                note="Source: part2/metric_depth/results/nyu_test_vits/REPORT.md (branch part1a-2a)")
    table_slide("Part 1b / 2b  Same 70 frames, reproducible, different cost",
                ["Method", "Precision", "ms / frame", "Peak GPU memory"],
                [["DA V2-S  (frame-wise)", "FP32", "63", "375 MB"],
                 ["VDA-S  (video)", "FP16", "83", "2.7 GB"],
                 ["VDA-S  (video)", "FP32", "107", "3.9 GB"]],
                ("02_baseline", "1b2b_video_setup", "efficiency_table.png"),
                col_w=[0.34, 0.16, 0.18, 0.24],
                note="RTX A6000, input 518. VDA output is bit-identical to the official run.py\n"
                     "(results/logs/p2b_vda_official_check.json).")
    table_slide("Improvement A (preliminary): DA V2 flicker",
                ["", "DA V2-S", "A1 global", "A2 6×10 field", "A3 A2 + fusion", "VDA-S (ref.)"],
                [["Adjacent-frame error ↓", "0.0312", "0.0284", "0.0207", "0.0155", "0.0158"],
                 ["Scale change / frame ↓", "1.80 %", "0.25 %", "0.15 %", "0.08 %", "0.47 %"],
                 ["Edge F1 vs own input ↑", "1", "0.988", "0.994", "0.992", "—"],
                 ["Extra time (70 frames)", "—", "20 s", "7 s", "+1.8 s", "—"]],
                ("04_future", "A_flicker", "a_results_table.png"), highlight_col=4,
                col_w=[0.27, 0.12, 0.13, 0.16, 0.17, 0.15],
                note="Farnebäck flow; RAFT gives the same ranking.\n"
                     "Source: results/figures/part3/improve_a/temporal_eval/temporal_eval.md")
    table_slide("Improvement B (preliminary): VDA window-seam drift",
                ["", "VDA-S official", "B1 overlap · fg · robust", "B2 joint"],
                [["Seam 24–31: scale change", "−5.4 %", "−0.2 %", "−2.2 %"],
                 ["Seam 46–53: scale change", "−5.7 %", "+2.5 %", "+0.7 %"],
                 ["Max adjacent jump ↓", "1.87 %", "0.99 %", "1.42 %"],
                 ["Drift at 20-frame gap ↓", "3.60 %", "5.64 %", "4.86 %"],
                 ["Stitching time", "0.06 s", "0.5 s", "2.2 s"]],
                ("04_future", "B_drift", "b_results_table.png"),
                col_w=[0.30, 0.20, 0.28, 0.16], warn_cells={(4, 2), (4, 3)},
                note="Network and in-window predictions unchanged; only the stitching differs. Red = new problem (long-range drift).\n"
                     "Source: results/figures/part3/improve_b/temporal_eval/temporal_eval.md")


# ---------------------------------------------------------------- drift plots from the eval JSON
def trajectory(curves, name):
    r = np.asarray(curves["adjacent"][name]["log_ratio_raw"], float)
    return 100 * np.concatenate([[0.0], np.cumsum(r)])


ZONES = [(24, 31), (46, 53)]


def shade(ax):
    for z0, z1 in ZONES:
        ax.axvspan(z0 - 0.5, z1 + 0.5, color="#bbbbbb", alpha=0.35, lw=0)
    ax.axvspan(67.5, 69, color="#bbbbbb", alpha=0.35, lw=0)


def make_drift_slide():
    d = load_json("results/figures/part3/improve_b/temporal_eval/temporal_eval_farneback.json")
    S, C = d["summary"], d["curves"]
    da, vda = "DA V2-S (frame-wise)", "VDA-S (video)"
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(W_IN, H_IN), gridspec_kw=dict(width_ratios=[1, 1.5]))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.83, bottom=0.12, wspace=0.22)
    fig.suptitle("VDA is only better short-range, and it drifts at its window seams",
                 fontsize=26, weight="bold", y=0.96)

    ks = [1, 5, 10, 20]
    for name, col, lab in [(da, C_DA, "DA V2-S (frame-wise)"), (vda, C_VDA, "VDA-S (video)")]:
        v = [S[name]["M1_by_k"][str(k)]["mean_abs_scale_change_pct"] for k in ks]
        a0.plot(ks, v, "o-", color=col, lw=3, ms=10, label=lab)
        a0.annotate(f"{v[0]:.1f}%", (1, v[0]), xytext=(12, -6), textcoords="offset points",
                    fontsize=17, color=col, weight="bold")
    v20 = S[vda]["M1_by_k"]["20"]["mean_abs_scale_change_pct"]
    a0.annotate(f"both ≈ {v20:.1f}%", (20, v20), xytext=(-200, -90), textcoords="offset points",
                fontsize=17, weight="bold", arrowprops=dict(arrowstyle="->", lw=1.5))
    a0.set_xlabel("frame gap k")
    a0.set_ylabel("mean |scale change|, frame t → t+k (%)")
    a0.set_title("Scale change vs frame gap")
    a0.set_xticks(ks)
    a0.grid(alpha=0.3)
    a0.legend(loc="lower right")

    t = np.arange(70)
    a1.plot(t, trajectory(C, da), color=C_DA, lw=2, alpha=0.55, label="DA V2-S (frame-wise)")
    a1.plot(t, trajectory(C, vda), color=C_VDA, lw=3.5, label="VDA-S (video)")
    shade(a1)
    for zi, (z0, z1) in enumerate(ZONES):
        ch = 100 * np.expm1(S[vda]["M1_blend_zone_change"][zi]["delta_log"])
        a1.text((z0 + z1) / 2, 9.0, f"seam\n{ch:+.1f}%", ha="center", va="top", fontsize=19,
                weight="bold", color="#b04a00")
    out = 100 * np.expm1(S[vda]["M1_blend_zone_change"][0]["same_length_outside_mean_abs"])
    fig.text(0.62, 0.875, f"gray = VDA window seams (cross-fade);  outside the seams, same-length change is {out:.1f}%",
             ha="center", va="center", fontsize=14, color="#444444")
    a1.axhline(0, color="k", lw=0.8)
    a1.set_ylim(-12, 9.5)
    a1.set_xlabel("frame")
    a1.set_ylabel("cumulative scale vs frame 0 (%)")
    a1.set_title("Scale trajectory over the clip")
    a1.grid(alpha=0.3)
    a1.legend(loc="lower left")
    fig.text(0.5, 0.025, "Unclipped values, Farnebäck flow (RAFT agrees). Includes true depth change from "
             "camera motion. Source: results/figures/part3/improve_b/temporal_eval/temporal_eval_farneback.json",
             ha="center", fontsize=12.5, color="#555555")
    savefig(fig, "03_results", "3_drift", "m1_drift_slide.png")

    # improvement B: official vs re-stitched trajectories
    fig, ax = plt.subplots(figsize=(W_IN, H_IN))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.85, bottom=0.12)
    fig.suptitle("Improvement B: re-stitching removes the seam drops", fontsize=26, weight="bold", y=0.96)
    for name, col, lab, lw in [(vda, C_VDA, "VDA-S official stitching", 3.5),
                               ("B1-rob", C_B1, "B1: 8 overlap frames + foreground + robust loss", 3),
                               ("B2 joint", C_B2, "B2: all windows solved jointly", 2.5)]:
        ax.plot(t, trajectory(C, name), color=col, lw=lw, label=lab)
    shade(ax)
    for zi, (z0, z1) in enumerate(ZONES):
        a = 100 * np.expm1(S[vda]["M1_blend_zone_change"][zi]["delta_log"])
        b = 100 * np.expm1(S["B1-rob"]["M1_blend_zone_change"][zi]["delta_log"])
        ax.text((z0 + z1) / 2, 9.2, f"seam\n{a:+.1f}% → {b:+.1f}%", ha="center", va="top", fontsize=16,
                weight="bold")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylim(-11, 10)
    ax.set_xlabel("frame")
    ax.set_ylabel("cumulative scale vs frame 0 (%)")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left")
    ax.text(0.015, 0.97, "Open problem:\nthe slow rise inside each window\nnow accumulates → drift at a\n"
            "20-frame gap 3.6% → 5.6%",
            transform=ax.transAxes, ha="left", va="top", fontsize=15, color="#a01010",
            bbox=dict(fc="white", ec="#a01010", boxstyle="round,pad=0.4"))
    fig.text(0.5, 0.025, "Source: results/figures/part3/improve_b/temporal_eval/temporal_eval_farneback.json",
             ha="center", fontsize=12.5, color="#555555")
    savefig(fig, "04_future", "B_drift", "b_trajectory.png")


# ---------------------------------------------------------------- composites / crops
def label_bar(img, text, size=30, h=52):
    out = Image.new("RGB", (img.width, img.height + h), "white")
    out.paste(img, (0, h))
    ImageDraw.Draw(out).text((12, (h - size) // 2), text, fill="black", font=font(size, bold=True))
    return out


def fit(img, w=None, h=None):
    s = min(w / img.width if w else 1e9, h / img.height if h else 1e9)
    return img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)


def make_hard_cases():
    hc = Image.open(os.path.join(FIG, "part1b_2b_davis", "hard_cases.png")).convert("RGB")
    # rows of hard_cases.png (pixel ranges of the 2498 x 1285 figure): (1) thin truss, (3) far content
    row1 = hc.crop((80, 105, 2340, 510))
    row3 = hc.crop((80, 945, 2340, 1270))
    for i, r in [(1, row1), (3, row3)]:
        r.save(p("03_results", "4_hard_cases", f"video_case{i}_crop.png"))

    stereo = label_bar(fit(branch_image("part1/classical_stereo/results/sgbm_final/failure_cases/PianoL_crop.png"),
                           h=470), "Stereo: lighting change (PianoL lamp)")
    nyu = label_bar(fit(branch_image("part2/metric_depth/results/nyu_test_vits/figures/nyu_0088.png"), h=470),
                    "Metric: absolute scale ~1.7x too far (NYU #88)")
    video = label_bar(fit(row1, w=1880), "Video: thin truss (top) and far content compressed to sky level (bottom)")
    video3 = fit(row3, w=1880)
    canvas = Image.new("RGB", (1920, 10 + stereo.height + 10 + video.height + video3.height + 10), "white")
    x = (1920 - stereo.width - nyu.width - 30) // 2
    canvas.paste(stereo, (x, 10))
    canvas.paste(nyu, (x + stereo.width + 30, 10))
    y = 20 + stereo.height
    canvas.paste(video, (20, y))
    canvas.paste(video3, (20, y + video.height))
    final = Image.new("RGB", (1920, 1080), "white")
    c = fit(canvas, w=1920, h=1080)
    final.paste(c, ((1920 - c.width) // 2, (1080 - c.height) // 2))
    final.save(p("03_results", "4_hard_cases", "hard_cases_3tracks.png"))


def make_crops():
    cs = Image.open(os.path.join(FIG, "part3", "improve_b", "causal_shift.png")).convert("RGB")
    # title + panels s = 0 and s = 11 (rows 1 and 3 of the 4-row figure) + x axis
    top = cs.crop((0, 0, 1200, 295))
    s11 = cs.crop((0, 555, 1200, 800))
    axis = cs.crop((0, 1040, 1200, 1104))
    out = Image.new("RGB", (1200, top.height + s11.height + axis.height), "white")
    out.paste(top, (0, 0))
    out.paste(s11, (0, top.height))
    out.paste(axis, (0, top.height + s11.height))
    out.save(p("04_future", "B_drift", "causal_shift_s0_s11.png"))

    xt = Image.open(os.path.join(FIG, "part3", "improve_a", "a_xt_slices.png")).convert("RGB")
    xt.crop((0, 300, 2200, 715)).save(p("04_future", "A_flicker", "a_xt_slices_bottom_row.png"))


# ---------------------------------------------------------------- plan timeline
def make_timeline():
    fig = plt.figure(figsize=(W_IN, H_IN))
    ax = fig.add_axes([0.04, 0.08, 0.92, 0.75])
    fig.text(0.5, 0.93, "Next steps", ha="center", fontsize=30, weight="bold")
    import datetime as dt
    d0 = dt.date(2026, 11, 15)
    day = lambda m, d: (dt.date(2026, m, d) - d0).days
    rows = [("Improvement A: fix sky stripes, keep real depth change,\nstability–fidelity trade-off", day(11, 18), day(11, 27), "#f4a6a6"),
            ("Improvement B: long-range constraints\n(cross-window flow, anchor window)", day(11, 18), day(11, 27), "#f4a6a6"),
            ("Ablations, RAFT re-check, failure cases, efficiency", day(11, 28), day(12, 2), "#f9d38c"),
            ("Metric track (optional): scale calibration on the\n795 training images only, boundary refinement", day(11, 18), day(12, 2), "#a9d18e"),
            ("Demo: depth-aware background blur\n(original vs improved) + report", day(12, 2), day(12, 8), "#9dc3e6")]
    for i, (lab, s, e, col) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.barh(y, e - s, left=s, color=col, height=0.6, edgecolor="#555555")
        ax.text(-0.5, y, lab, ha="right", va="center", fontsize=16)
    for m, d, lab in [(11, 17, "midterm video"), (12, 11, "final submission")]:
        ax.axvline(day(m, d), color="#a01010", lw=2, ls="--")
        ax.text(day(m, d), len(rows) - 0.35, f"{m}/{d}\n{lab}", ha="center", va="bottom", fontsize=15,
                color="#a01010", weight="bold")
    ticks = [day(11, 17), day(11, 22), day(11, 27), day(12, 2), day(12, 7), day(12, 11)]
    ax.set_xticks(ticks)
    ax.set_xticklabels(["11/17", "11/22", "11/27", "12/2", "12/7", "12/11"], fontsize=16)
    ax.set_yticks([])
    ax.set_xlim(day(11, 15), day(12, 13))
    ax.set_ylim(-0.6, len(rows) + 0.4)
    for s in ["left", "right", "top"]:
        ax.spines[s].set_visible(False)
    fig.subplots_adjust(left=0.42)
    ax.set_position([0.42, 0.08, 0.55, 0.75])
    savefig(fig, "04_future", "plan", "timeline.png")


# ---------------------------------------------------------------- videos from raw depth
def colorize(v01, cmap="inferno"):
    lut = (plt.get_cmap(cmap)(np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)
    return lut[np.clip(v01 * 255, 0, 255).astype(np.uint8)]


def norm01(depth, hi):
    return np.clip(depth / hi, 0, 1)  # all clip-level ranges start at 0 (norm_params.json)


def panel(img, text, w, h, sub=None):
    im = Image.fromarray(img).resize((w, h), Image.BILINEAR)
    d = ImageDraw.Draw(im, "RGBA")
    f = font(max(18, h // 18), bold=True)
    tw = d.textlength(text, font=f)
    d.rectangle((0, 0, tw + 24, f.size + 16), fill=(255, 255, 255, 215))
    d.text((12, 7), text, fill="black", font=f)
    if sub:
        fs = font(max(14, h // 26))
        sw = d.textlength(sub, font=fs)
        d.rectangle((0, h - fs.size - 14, sw + 20, h), fill=(255, 255, 255, 200))
        d.text((10, h - fs.size - 8), sub, fill="black", font=fs)
    return im


def write_video(frames, path, fps):
    import imageio.v2 as imageio
    with imageio.get_writer(path, fps=fps, codec="libx264", quality=8, macro_block_size=8) as w:
        for fr in frames:
            w.append_data(np.asarray(fr))


def make_videos(frames, da2, vda, a3, norm):
    n = len(frames)
    nda, nvda = norm["DA V2-S (frame-wise)"][1], norm["VDA-S (video)"][1]
    c_da = colorize(norm01(da2, nda))
    c_vda = colorize(norm01(vda, nvda))
    c_a3 = colorize(norm01(a3, nda))  # improvement keeps the baseline's normalization

    def footer(canvas, t, text):
        d = ImageDraw.Draw(canvas)
        d.text((16, canvas.height - 40), text, fill=(60, 60, 60), font=font(22))
        ft = f"frame {t:2d} / {n - 1}"
        d.text((canvas.width - 16 - d.textlength(ft, font=font(24, True)), canvas.height - 42), ft,
               fill="black", font=font(24, True))

    # (1) RGB | DA V2 | VDA, one row, 1920 x 448
    sbs = []
    for t in range(n):
        cv = Image.new("RGB", (1920, 408), "white")
        for i, (img, lab) in enumerate([(frames[t], "Input RGB"), (c_da[t], "DA V2-S  frame-wise"),
                                        (c_vda[t], "VDA-S  video")]):
            cv.paste(panel(img, lab, 640, 360), (i * 640, 0))
        footer(cv, t, "relative depth (brighter = nearer), one fixed normalization per method")
        sbs.append(cv)
    sbs[43].save(p("03_results", "1_side_by_side", "sbs_still_frame43.png"))
    write_video(sbs, p("03_results", "1_side_by_side", "sbs_rgb_da2_vda_24fps.mp4"), 24)
    write_video(sbs, p("03_results", "1_side_by_side", "sbs_rgb_da2_vda_halfspeed.mp4"), 12)

    # (2) improvement A: 2 x 2 grid, 1920 x 1080 (+ footer)
    grid = []
    for t in range(n):
        cv = Image.new("RGB", (1920, 1128), "white")
        cells = [(frames[t], "Input RGB", None),
                 (c_da[t], "DA V2-S  frame-wise (baseline)", "flickers"),
                 (c_a3[t], "Ours: A3 (preliminary)", "DA V2 + 6x10 scale field + fusion"),
                 (c_vda[t], "VDA-S  video (reference)", "7x GPU memory")]
        for i, (img, lab, sub) in enumerate(cells):
            cv.paste(panel(img, lab, 960, 540, sub), ((i % 2) * 960, (i // 2) * 540))
        footer(cv, t, "relative depth; DA V2 and A3 share DA V2's normalization, VDA uses its own")
        grid.append(cv)
    grid[43].save(p("04_future", "A_flicker", "a_compare_still_frame43.png"))
    write_video(grid, p("04_future", "A_flicker", "a_compare_2x2_halfspeed.mp4"), 12)

    # (3) improvement A, one row: DA V2 | A3, larger
    row = []
    for t in range(n):
        cv = Image.new("RGB", (1920, 592), "white")
        cv.paste(panel(c_da[t], "DA V2-S  frame-wise (baseline)", 960, 540), (0, 0))
        cv.paste(panel(c_a3[t], "Ours: A3 (preliminary)", 960, 540), (960, 0))
        footer(cv, t, "same normalization for both")
        row.append(cv)
    write_video(row, p("04_future", "A_flicker", "a_da2_vs_a3_halfspeed.mp4"), 12)


def main():
    collect_existing()
    make_workflow()
    make_tables()
    make_drift_slide()
    make_hard_cases()
    make_crops()
    make_timeline()

    need = {"frames": "davis_frames/frames.npz", "da2": "part1b_da2/depth.npz",
            "vda": "part2b_vda/depth.npz", "a3": "p3_a_A3/depth.npz"}
    missing = [v for v in need.values() if not os.path.exists(os.path.join(RAW, v))]
    if missing:
        print("skip videos and title image, raw files missing:", missing, file=sys.stderr)
        return
    frames = np.load(os.path.join(RAW, need["frames"]))["frames"]
    da2 = np.load(os.path.join(RAW, need["da2"]))["depth"]
    vda = np.load(os.path.join(RAW, need["vda"]))["depth"]
    a3 = np.load(os.path.join(RAW, need["a3"]))["depth"]
    norm = load_json("results/figures/part1b_2b_davis/norm_params.json")
    make_title(frames, vda, norm)
    make_videos(frames, da2, vda, a3, norm)
    print("done:", OUT)


if __name__ == "__main__":
    main()
