import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# =========================
# 1) Read CSV files
# =========================
df_pso = pd.read_csv("results_PSO_IEEE33BUS_statistical.csv")
df_jaya = pd.read_csv("results_JAYA_IEEE33BUS_statistical.csv")
df_lmo = pd.read_csv("results_LMO_IEEE33BUS_statistical.csv")

# =========================
# 2) Extract losses and convert from MW to kW
# =========================
losses_pso = df_pso["losses"] * 1000
losses_jaya = df_jaya["losses"] * 1000
losses_lmo = df_lmo["losses"] * 1000

# =========================
# 3) Create figure with two panels
# =========================
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))

# -------------------------
# (a) Full comparison
# -------------------------
data_all = [losses_lmo, losses_pso, losses_jaya]

axes[0].boxplot(
    data_all,
    tick_labels=["LMO", "PSO", "JAYA"],
    showmeans=True
)
axes[0].set_ylabel("Active Power Losses (kW)")
axes[0].set_xlabel("Metaheuristic")
axes[0].set_title("(a)")
axes[0].grid(True, axis="y", linestyle="--", alpha=0.5)

# -------------------------
# (b) Zoom: PSO and JAYA only
# -------------------------
data_zoom = [losses_pso, losses_jaya]

axes[1].boxplot(
    data_zoom,
    tick_labels=["PSO", "JAYA"],
    showmeans=True
)
axes[1].set_ylabel("Active Power Losses (kW)")
axes[1].set_xlabel("Metaheuristic")
axes[1].set_title("(b)")
axes[1].grid(True, axis="y", linestyle="--", alpha=0.5)

# Automatic zoom range
zoom_min = min(losses_pso.min(), losses_jaya.min())
zoom_max = max(losses_pso.max(), losses_jaya.max())
margin = (zoom_max - zoom_min) * 0.25

# if dispersion is extremely small, enforce a minimum margin
if margin == 0:
    margin = 0.01

axes[1].set_ylim(zoom_min - margin, zoom_max + margin)

# =========================
# 4) Final layout and save
# =========================
plt.tight_layout()

plt.savefig("boxplot_losses_with_zoom_ieee33.png", dpi=300, bbox_inches="tight")
plt.savefig("boxplot_losses_with_zoom_ieee33.pdf", bbox_inches="tight")

plt.show()