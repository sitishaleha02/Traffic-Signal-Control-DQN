from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
CSV_PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else RESULTS / "q_value_steps.csv"
if not CSV_PATH.exists():
    raise FileNotFoundError(
        f"Cannot find {CSV_PATH}. Run analyze_q_values.py first, "
        "or pass the path to q_value_steps.csv as an argument."
    )

df = pd.read_csv(CSV_PATH)

# I(s) = number waiting at red - number waiting at green.
if "red_minus_green" not in df.columns:
    raise ValueError(f"Expected 'red_minus_green'. Available columns: {list(df.columns)}")
imbalance = pd.to_numeric(df["red_minus_green"], errors="coerce")

# Delta Q(s) = DQN Q(s, Switch) - Q(s, Stay).
if {"q_switch", "q_stay"}.issubset(df.columns):
    difference = pd.to_numeric(df["q_switch"], errors="coerce") - pd.to_numeric(df["q_stay"], errors="coerce")
elif "q_difference" in df.columns:
    difference = pd.to_numeric(df["q_difference"], errors="coerce")
else:
    raise ValueError(f"Expected q_switch/q_stay or q_difference. Columns: {list(df.columns)}")

# Only include states where Switch is permitted by min-green constraint.
legal_columns = ("switch_legal", "switch_allowed", "can_switch", "legal_switch", "is_switch_legal")
found = next((c for c in legal_columns if c in df.columns), None)
if found:
    col = df[found]
    if pd.api.types.is_bool_dtype(col) or pd.api.types.is_numeric_dtype(col):
        legal = col.astype(bool)
    else:
        legal = col.astype(str).str.lower().isin(("true", "1", "yes"))
elif "green_elapsed" in df.columns:
    legal = pd.to_numeric(df["green_elapsed"], errors="coerce") >= 3
else:
    raise ValueError(
        "Could not identify legal-switch states. Expected one of "
        f"{legal_columns}, or green_elapsed (in steps). Columns: {list(df.columns)}"
    )

plot_data = pd.DataFrame({"imbalance": imbalance, "delta_q": difference})
plot_data = plot_data.loc[legal & np.isfinite(imbalance) & np.isfinite(difference)].copy()
if plot_data.empty:
    raise ValueError("No valid states where switching is legal were found.")

# Preserve the eight intervals used in the original Q-value analysis.
edges = [-np.inf, -20, -10, -5, 0, 5, 10, 20, np.inf]
labels = [r"$\leq-20$", r"$-20:-10$", r"$-10:-5$", r"$-5:0$",
          r"$0:5$", r"$5:10$", r"$10:20$", r"$>20$"]
plot_data["bin"] = pd.cut(plot_data["imbalance"], bins=edges, labels=labels, right=True)
summary = (plot_data.groupby("bin", observed=False)["delta_q"]
           .agg(mean="mean", count="size").reindex(labels))

# Save the exact aggregated results for reproducibility.
RESULTS.mkdir(parents=True, exist_ok=True)
summary.to_csv(RESULTS / "qvalue_imbalance_bin_summary.csv")

plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "ps.fonttype": 42})
fig, ax = plt.subplots(figsize=(4.1, 3.35))
fig.subplots_adjust(left=0.17, right=0.985, bottom=0.29, top=0.86)
x = np.arange(len(labels))
y = summary["mean"].to_numpy(dtype=float)
valid = np.isfinite(y)
ax.plot(x[valid], y[valid], marker="o", markersize=5, linewidth=1.8)
ax.axhline(0, linestyle="--", color="0.35", linewidth=1)
ax.set_xticks(x, labels, rotation=35, ha="right")
ax.set_xlim(-0.2, 7.2)
ax.set_xlabel(r"Queue imbalance $I(s)=q_{\mathrm{red}}-q_{\mathrm{green}}$ (vehicles)", labelpad=5)
ax.set_ylabel(r"Mean $\Delta Q(s)$", labelpad=5)
# Only the mathematical definition, not a second title or narrative box.
ax.text(0.5, 1.04,
        r"$\Delta Q(s)=Q(s,\mathrm{Switch})-Q(s,\mathrm{Stay})$",
        transform=ax.transAxes, ha="center", va="bottom", fontsize=8)
ax.grid(axis="y", alpha=0.22)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.set_axisbelow(True)

out_png = RESULTS / "qvalue_imbalance_paper.png"
out_pdf = RESULTS / "qvalue_imbalance_paper.pdf"
fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.08)
fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.08)
plt.close(fig)
print(f"Analyzed {len(plot_data):,} legal-switch states from: {CSV_PATH}")
print(summary.to_string(float_format=lambda v: f"{v:.4f}"))
print(f"Saved: {out_png}\nSaved: {out_pdf}")
