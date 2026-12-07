"""Parses the SAGE / planning EdgeCloudSim campaign (logs log_<tag>_<scenario>_<policy>_<ite>.txt)."""
import re, glob, os, json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNS = os.environ.get("RUNS", "runs_sage")
FIG = os.environ.get("FIG", "fig_sage"); os.makedirs(FIG, exist_ok=True)
num = r"([-\d.]+)"
rows = []
for f in sorted(glob.glob(f"{RUNS}/log_*.txt")):
    tag = os.path.basename(f).split("_")[1]
    txt = open(f).read()
    sec = {}
    for m in re.finditer(r"SECSTAT policy=(\S+) devices=(\d+) health=(\d+) healthEdge=(\d+) exposed=(\d+) anProtected=(\d+)", txt):
        sec[(m.group(1), int(m.group(2)))] = [int(m.group(i)) for i in range(3, 7)]
    for blk in txt.split("Scenario started at")[1:]:
        m = re.search(r"Scenario: (\S+) - Policy: (\S+) - #iteration: (\d+)", blk)
        n = re.search(r"#devices: (\d+)", blk)
        if not m or "percentage of failed tasks" not in blk:
            continue
        r = dict(tag=tag, pol=m.group(2), ite=int(m.group(3)), dev=int(n.group(1)))
        r["fail_pct"] = float(re.search(r"percentage of failed tasks: " + num, blk).group(1))
        t = re.search(r"# of tasks \(Edge/Cloud/Mobile\): (\d+)\((\d+)/(\d+)/(\d+)\)", blk)
        r["tasks"] = int(t.group(1)); r["cloud_pct"] = 100*int(t.group(3))/r["tasks"]
        nw = re.search(r"Network\(WLAN/MAN/WAN/GSM\): (\d+)/(\d+)/(\d+)\((\d+)/(\d+)/(\d+)/(\d+)\)", blk)
        r["radio_pct"] = 100*int(nw.group(4))/r["tasks"]; r["wan_fail"] = int(nw.group(6))
        r["service"] = float(re.search(r"average service time: " + num, blk).group(1))
        s = sec.get((r["pol"], r["dev"]))
        if s:
            r.update(health=s[0], health_edge=s[1], exposed=s[2], an=s[3],
                     exposed_pct=100*s[2]/max(s[0], 1), an_pct=100*s[3]/max(s[0], 1))
        rows.append(r)
json.dump(rows, open(os.path.join(FIG, "sage_results.json"), "w"), indent=1)

POL = ["HYBRID_BASED", "NETWORK_BASED", "PHY_AWARE", "SAGE"]
out = []
for tag in ["base2", "opt"]:
    for d in [1200, 1600, 2000]:
        for p in POL:
            rs = [r for r in rows if r["tag"] == tag and r["pol"] == p and r["dev"] == d]
            if not rs: continue
            g = lambda k: np.mean([r[k] for r in rs if k in r]) if any(k in r for r in rs) else float("nan")
            line = dict(tag=tag, dev=d, pol=p, n=len(rs), fail=g("fail_pct"), fail_sd=float(np.std([r["fail_pct"] for r in rs])),
                        radio=g("radio_pct"), service=g("service"), exposed=g("exposed_pct"), an=g("an_pct"), cloud=g("cloud_pct"))
            out.append(line)
            print(f"{tag:5s} {d} {p:14s} n={len(rs)} fail={line['fail']:.2f}+-{line['fail_sd']:.2f} radio={line['radio']:.2f} "
                  f"serv={line['service']:.2f} exposed={line['exposed']:.2f}% an={line['an']:.2f}% cloud={line['cloud']:.1f}")
json.dump(out, open(os.path.join(FIG, "sage_table.json"), "w"), indent=1)

# figure: failed tasks and exposed health tasks (optimised plan)
fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.4))
sty = {"HYBRID_BASED": ("C7", "o", "--"), "NETWORK_BASED": ("C1", "s", "-."), "PHY_AWARE": ("C0", "D", "-"), "SAGE": ("C3", "^", "-")}
for p in POL:
    L = [l for l in out if l["tag"] == "opt" and l["pol"] == p]
    if not L: continue
    c, mk, ls = sty[p]
    axs[0].errorbar([l["dev"] for l in L], [l["fail"] for l in L], yerr=[l["fail_sd"] for l in L], color=c, marker=mk, ls=ls, ms=4, capsize=2, label=p)
    axs[1].plot([l["dev"] for l in L], [l["exposed"] for l in L], color=c, marker=mk, ls=ls, ms=4, label=p)
axs[0].set_ylabel("Failed tasks [%]"); axs[1].set_ylabel("Exposed health tasks [%]")
for a in axs: a.set_xlabel("Number of mobile devices"); a.grid(alpha=.3)
axs[0].legend(fontsize=6)
fig.tight_layout(); fig.savefig(f"{FIG}/sage_ecs.pdf"); fig.savefig(f"{FIG}/sage_ecs.png", dpi=220); plt.close(fig)
print("ok")
