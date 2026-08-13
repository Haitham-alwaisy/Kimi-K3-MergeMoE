import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import FuncFormatter
from datetime import datetime, timedelta
import numpy as np
import os

OUT = os.path.dirname(os.path.abspath(__file__))
DPI = 200

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.facecolor": "white",
})


def save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


# ---------------------------------------------------------------------------
# Figure 1: timeline (gantt style) - Section 2
# ---------------------------------------------------------------------------
D = datetime

tasks = [
    # (label, start, end_or_None, color, note)
    ("Initial model-source survey",
     D(2026, 7, 28), None, "#7f7f7f",
     "865 GB Q2_K evaluated, abandoned for 1-bit"),
    ("Download 14-shard 1-bit GGUF (~594 GB)",
     D(2026, 7, 29), D(2026, 8, 1), "#4c72b0",
     "resume + retries; 14 shards verified"),
    ("Toolchain build; first full-model load",
     D(2026, 8, 1), None, "#7f7f7f",
     "~0.006 t/s baseline (HDD streaming)"),
    ("Expert-usage calibration (92 layers x 896)",
     D(2026, 8, 2), None, "#7f7f7f",
     "usage counts written by merge utility"),
    ("Merged 66.3 GB model copied to NVMe",
     D(2026, 8, 2), None, "#7f7f7f",
     "~92 MB/s, ~12 min"),
    ("NVMe-only run; physics audit begins",
     D(2026, 8, 4), None, "#7f7f7f",
     "0.13 t/s; 16 GB/s premise questioned"),
    ("Four failed slice-build attempts",
     D(2026, 8, 4), D(2026, 8, 5), "#c44e52",
     "prune-remap bug; readahead OOM"),
    ("Research: quant A/B/C/D, decode, RL",
     D(2026, 8, 8), D(2026, 8, 10), "#55a868",
     "incl. hardware audit (2026-08-10)"),
    ("Vision projector MoonViT-V2 (904 MB)",
     D(2026, 8, 9), None, "#7f7f7f", ""),
    ("8-layer TQ2_0 slice served (~3.4-4.0 t/s)",
     D(2026, 8, 10), None, "#4c72b0", ""),
    ("Corruption incident (silent Q4_K corruption)",
     D(2026, 8, 11), None, "#c44e52", "degenerate Q3_K rebuild"),
    ("Clean one-pass Q3_K slice; metadata fix",
     D(2026, 8, 11), None, "#55a868", "5.26 GB serving artifact"),
    ("Final verification (loads, generates, exits)",
     D(2026, 8, 11), None, "#55a868", ""),
]

fig, ax = plt.subplots(figsize=(14, 8.6))
n = len(tasks)
ys = np.arange(n)[::-1]  # oldest at top

for i, (label, start, end, color, note) in enumerate(tasks):
    y = ys[i]
    if end is None:
        ax.vlines(start, y - 0.32, y + 0.32, color=color, lw=3, zorder=3)
        ax.plot([start], [y], marker="D", ms=6, color=color, zorder=4)
        xend = start
    else:
        ax.barh(y, (end - start).days, left=start, height=0.62,
                color=color, alpha=0.85, edgecolor="white", zorder=3)
        xend = end
    if note:
        ax.text(xend + timedelta(days=0.45), y, note, va="center", ha="left",
                fontsize=8.2, color="#333333")

ax.set_yticks(ys)
ax.set_yticklabels([t[0] for t in tasks], fontsize=9.5)
ax.set_xlim(D(2026, 7, 26), D(2026, 8, 17))
ax.set_ylim(-0.6, n - 0.4)
ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
ax.grid(axis="x", linestyle=":", alpha=0.5, zorder=0)
ax.set_axisbelow(True)
ax.set_title("Project timeline, 2026-07-28 to 2026-08-11 (from file timestamps and logs)")
ax.set_xlabel("Date")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.subplots_adjust(left=0.26, right=0.965, top=0.93, bottom=0.14)
save(fig, "fig1_timeline.png")

# ---------------------------------------------------------------------------
# Figure 2: quantization schemes - Section 5.2
# ---------------------------------------------------------------------------
schemes = ["(all Q8_0/F32)", "A\n(TQ1_0 routed)", "B\n(TQ2_0 routed,\nrecommended)",
           "C\n(IQ1_S routed)", "D\n(Q4 attn/SSM +\nTQ2 routed)"]
sizes = [66.30, 61.13, 61.41, 61.03, 43.37]
colors = ["#666666", "#4c72b0", "#2a7d46", "#4c72b0", "#c44e52"]

fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.bar(np.arange(len(schemes)), sizes, color=colors, width=0.62,
              edgecolor="white", zorder=3)
for i, v in enumerate(sizes):
    ax.text(i, v + 1.2, f"{v:.2f} GB", ha="center", va="bottom", fontsize=10.5,
            fontweight="bold")
ax.axhline(59.9, color="#b0413e", ls="--", lw=1.3, zorder=2)
ax.text(3.45, 60.6, "Q8_0 trunk floor ~59.9 GB", color="#b0413e", fontsize=9,
        ha="left", va="bottom")
ax.set_xticks(np.arange(len(schemes)))
ax.set_xticklabels(schemes, fontsize=9)
ax.set_ylim(0, 78)
ax.set_ylabel("Full model size (GB)")
ax.set_title("Candidate quantization schemes: dry-run full-model sizes (Section 5.2)")
ax.grid(axis="y", linestyle=":", alpha=0.5, zorder=0)
ax.set_axisbelow(True)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.subplots_adjust(left=0.09, right=0.97, top=0.91, bottom=0.16)
save(fig, "fig2_quantization.png")

# ---------------------------------------------------------------------------
# Figure 3: thread scaling (honest envelope) - Section 7.1
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 6))
threads = np.arange(1, 9)
ax.fill_between(threads, 2.2, 2.6, color="#4c72b0", alpha=0.18, zorder=1)
ax.hlines([2.2, 2.6], 1, 8, colors=["#4c72b0", "#4c72b0"], ls="--", lw=1.0,
          alpha=0.7, zorder=2)
ax.axvline(6, color="#c44e52", ls="--", lw=1.4, zorder=3)
ax.text(1.0, 2.41, "measured decode range\n2.2-2.6 t/s (tg128)\n(single-stream 2.5-2.6)",
        fontsize=9.5, color="#1f4e8c", va="center", ha="left")
ax.text(6.12, 1.35, "peaks at ~6 threads;\nplateaus beyond\n(8 logical threads)",
        fontsize=9.5, color="#c44e52", va="center", ha="left")
ax.text(0.5, 3.12, "Band = measured envelope from the server log; per-thread points were not recorded, "
                   "so no per-thread curve is drawn.",
        fontsize=8, color="#666666", va="center", ha="left")
ax.set_xlim(0.5, 8.6)
ax.set_ylim(0, 3.45)
ax.set_xticks(threads)
ax.set_xlabel("Thread count (logical threads, 8 available)")
ax.set_ylabel("Decode throughput (tokens/s)")
ax.set_title("Thread scaling: throughput peaks at ~6 threads (Section 7.1)")
ax.grid(axis="y", linestyle=":", alpha=0.5, zorder=0)
ax.set_axisbelow(True)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.subplots_adjust(left=0.1, right=0.97, top=0.91, bottom=0.11)
save(fig, "fig3_threads.png")

# ---------------------------------------------------------------------------
# Figure 4: batching - Sections 7.1 / 7.4
# ---------------------------------------------------------------------------
labels = ["Single\nstream", "Six parallel streams\n(aggregate)", "Per stream\nwithin batch"]
vals = [2.6, 5.3, 0.88]
cols = ["#7f7f7f", "#2a7d46", "#4c72b0"]

fig, ax = plt.subplots(figsize=(10, 6.2))
ax.bar(np.arange(3), vals, color=cols, width=0.5, edgecolor="white", zorder=3)
for i, v in enumerate(vals):
    ax.text(i, v + 0.18, f"~{v:.2f} t/s", ha="center", va="bottom", fontsize=11,
            fontweight="bold")
ax.text(0.4, 6.4, "Six-way batching = ~2x single-stream, not 6x:\n"
                  "the weight read is amortized, but the 4-core CPU saturates.",
        fontsize=9, color="#333333", va="top", ha="left")
ax.set_xticks(np.arange(3))
ax.set_xticklabels(labels, fontsize=10)
ax.set_ylim(0, 7.0)
ax.set_ylabel("Throughput (tokens/s)")
ax.set_title("Continuous batching on the server (Sections 7.1 and 7.4)")
ax.grid(axis="y", linestyle=":", alpha=0.5, zorder=0)
ax.set_axisbelow(True)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.subplots_adjust(left=0.09, right=0.97, top=0.91, bottom=0.14)
save(fig, "fig4_batching.png")

# ---------------------------------------------------------------------------
# Figure 5: bandwidth - Sections 7.2 / 7.7
# ---------------------------------------------------------------------------
labels = ["memcpy\n(read+write)", "Effective decode read\n(5.26 GB x 2.6 t/s)",
          "Single-channel\nraw read", "Dual-channel\n(derived estimate)"]
vals = [8.5, 13.5, 17.0, 34.0]
cols = ["#666666", "#2a7d46", "#4c72b0", "#4c72b0"]

fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.bar(np.arange(4), vals, color=cols, width=0.55, edgecolor="white", zorder=3)
annot = ["~8.5 GB/s", "~13.5 GB/s\n(~80% of memcpy ceiling)", "~17 GB/s",
         "~34 GB/s\n(true dual-channel)"]
for i, (v, a) in enumerate(zip(vals, annot)):
    ax.text(i, v + 0.8, a, ha="center", va="bottom", fontsize=9.5, fontweight="bold")
ax.axhline(17.0, color="#1f4e8c", ls="--", lw=1.0, alpha=0.6, zorder=2)
ax.text(3.55, 17.6, "memcpy read ceiling ~17 GB/s", color="#1f4e8c", fontsize=8.5,
        ha="left", va="bottom")
ax.set_xticks(np.arange(4))
ax.set_xticklabels(labels, fontsize=9.5)
ax.set_ylim(0, 42)
ax.set_ylabel("Bandwidth (GB/s)")
ax.set_title("Measured and derived memory bandwidth: single-channel diagnosis (Sections 7.2, 7.7)")
ax.grid(axis="y", linestyle=":", alpha=0.5, zorder=0)
ax.set_axisbelow(True)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.subplots_adjust(left=0.09, right=0.97, top=0.91, bottom=0.16)
save(fig, "fig5_bandwidth.png")

# ---------------------------------------------------------------------------
# Figure 6: tokens/day - Section 7.1
# ---------------------------------------------------------------------------
tpd = 5.3 * 86400  # 457,920

fig, ax = plt.subplots(figsize=(10, 3.4))
ax.barh([0], [tpd], color="#2a7d46", height=0.55, edgecolor="white", zorder=3)
ax.text(tpd + 9000, 0, f"{tpd:,.0f} tokens/day  (~458K)", va="center", ha="left",
        fontsize=12, fontweight="bold", color="#1c4d2f")
ax.text(tpd * 0.5, 0.42, "5.3 tokens/s x 86,400 s = 457,920", va="bottom",
        ha="center", fontsize=9.5, color="#1c4d2f", fontweight="bold", zorder=4)
ax.set_yticks([])
ax.set_xlim(0, 545000)
ax.set_ylim(-0.7, 0.8)
ax.set_xticks([0, 100000, 200000, 300000, 400000, 500000])
ax.xaxis.set_major_formatter(FuncFormatter(lambda x, p: f"{int(x/1000)}K"))
ax.set_xlabel("Tokens per day (K)")
ax.set_title("Sustained aggregate ceiling: ~458K tokens/day (Section 7.1)")
ax.grid(axis="x", linestyle=":", alpha=0.5, zorder=0)
ax.set_axisbelow(True)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.subplots_adjust(left=0.03, right=0.97, top=0.86, bottom=0.22)
save(fig, "fig6_tokensday.png")

print("All figures generated.")
