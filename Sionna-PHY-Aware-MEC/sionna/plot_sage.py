"""Figures for the SAGE extension: twin-driven channel planning and physical-layer security."""
import json, os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MPoly

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out_twin"); FIG = os.path.join(HERE, "fig_sage"); os.makedirs(FIG, exist_ok=True)
OSM = os.environ.get("OSM", os.path.join(HERE, "osm_najah.json"))
osm = json.load(open(OSM))
summ = json.load(open(f"{OUT}/twin_summary.json"))
plt.rcParams.update({"font.size": 9, "font.family": "serif", "savefig.bbox": "tight"})
W = 3.45
m = np.load(f"{OUT}/plan_maps.npz")
c = m["centers"]; aps = m["aps"]
ext = [c[..., 0].min(), c[..., 0].max(), c[..., 1].min(), c[..., 1].max()]
COLS = ["#1f77b4", "#ff7f0e", "#2ca02c"]


def campus(ax):
    for b in osm["blds"]:
        ax.add_patch(MPoly(b["p"], closed=True, fc="#9a9a9a", ec="#4d4d4d", lw=.3))
    cp = np.array(osm["campus"]); ax.plot(cp[:, 0], cp[:, 1], "w--", lw=.8)
    ax.set_xlim(-300, 300); ax.set_ylim(-200, 180); ax.set_xticks([]); ax.set_yticks([])


# 1) channel plans: SINR maps before / after
fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.5))
for ax, key, plan, title in [(axs[0], "base", m["plan_base"], "Reuse-3 by index (baseline)"),
                             (axs[1], "opt", m["plan_opt"], "Twin-optimised channel plan")]:
    im = ax.imshow(m[key], origin="lower", extent=ext, cmap="viridis", vmin=-10, vmax=40, interpolation="nearest")
    ax.set_facecolor("#e6e6e6"); campus(ax)
    for a, ch in zip(aps, plan):
        ax.scatter(a[0], a[1], marker="^", s=30, c=COLS[ch], edgecolor="k", lw=.5, zorder=5)
    out = summ[key]["outage_pct"]
    ax.set_title(f"{title}: {out:.1f}% outage", fontsize=8)
cb = fig.colorbar(im, ax=axs, fraction=.025, pad=.01); cb.set_label("DL SINR [dB]")
fig.savefig(f"{FIG}/plan_maps.pdf"); fig.savefig(f"{FIG}/plan_maps.png", dpi=220); plt.close(fig)

# 2) annealing convergence
fig, ax = plt.subplots(figsize=(W, 1.9))
ax.plot(100*m["hist"], color="C0"); ax.set_xlabel("Annealing iteration"); ax.set_ylabel("Outage share [%]"); ax.grid(alpha=.3)
fig.savefig(f"{FIG}/plan_convergence.pdf"); plt.close(fig)

# 3) secrecy-outage map without / with AN
s = np.load(f"{OUT}/secrecy.npz")
fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.5))
for ax, key, title in [(axs[0], "sop0", "No artificial noise"), (axs[1], "sop3", f"AN superposition, $\\phi$={summ.get('phi_an', 0.3)}")]:
    ax.set_facecolor("#f2f2f2"); campus(ax)
    sc = ax.scatter(s["xy"][:, 0], s["xy"][:, 1], c=s[key], s=4, cmap="RdYlGn_r", vmin=0, vmax=0.5)
    ax.scatter(aps[:, 0], aps[:, 1], marker="^", s=26, c="red", edgecolor="k", lw=.5, zorder=5)
    ax.set_title(f"{title}: mean SOP {100*s[key].mean():.1f}%", fontsize=8)
cb = fig.colorbar(sc, ax=axs, fraction=.025, pad=.01); cb.set_label("Secrecy-outage prob.")
fig.savefig(f"{FIG}/secrecy_maps.pdf"); fig.savefig(f"{FIG}/secrecy_maps.png", dpi=220); plt.close(fig)

# 4) security-rate trade-off of AN
sec = summ["secrecy"]
fig, ax = plt.subplots(figsize=(W, 2.3)); ax2 = ax.twinx()
for Rs, ls in [(0.5, ":"), (1.0, "-"), (2.0, "--")]:
    ph = sorted({v["phi"] for v in sec.values()})
    sh = [100*sec[f"{p}_{Rs}"]["share_secure"] for p in ph]
    ax.plot(ph, sh, "o"+ls, color="C2", ms=3, label=f"secure users, $R_s$={Rs}")
loss_key = "bob_capacity_loss_pct" if "bob_capacity_loss_pct" in next(iter(sec.values())) else "bob_rate_loss_pct"
ph = sorted({v["phi"] for v in sec.values()})
ax2.plot(ph, [sec[f"{p}_1.0"][loss_key] for p in ph], "s-", color="C3", ms=3, label="Bob capacity loss")
ax.set_xlabel("AN power share $\\phi$"); ax.set_ylabel("Users with SOP $\\leq$ 10% [%]", color="C2")
ax2.set_ylabel("Capacity loss [%]", color="C3"); ax.grid(alpha=.3)
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, fontsize=6, loc="center right")
fig.savefig(f"{FIG}/an_tradeoff.pdf"); plt.close(fig)
print("figures ok")
