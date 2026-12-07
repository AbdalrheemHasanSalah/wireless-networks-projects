"""
Digital-twin extensions on the An-Najah New Campus (3.5 GHz):

 (1) Twin-driven frequency planning
     The per-AP path gains from Sionna RT are kept, and the channel (1 of 3) of each of the
     14 small cells is optimised by simulated annealing to minimise the share of user
     positions in radio outage (fixed AP association as in EdgeCloudSim). The best plan is
     written as a new rate table (rate_table_najah_opt_3p5GHz.csv) for EdgeCloudSim.

 (2) Physical-layer security (WISLAB direction)
     A passive eavesdropper (Eve) stands at a random outdoor campus position. The downlink
     secrecy capacity of a user is  C_s = [log2(1+SINR_B) - log2(1+SINR_E)]^+  (both from the
     ray-traced maps). We report the secrecy outage probability P(C_s < R_s) and the effect of
     artificial noise (AN): a share phi of the AP power is spent on noise in the null space of
     the legitimate channel (multi-antenna AP), so Bob is unaffected while Eve's SINR drops.

Run from the folder that holds sionna_radio.py and najah_scene/:
    python twin_planning_security.py
"""
import os, json, time
import numpy as np
os.environ.setdefault("SCENE", "najah")
import sionna_radio as sr                       # reuses scene, AP placement, Sionna SYS link adaptation
from sionna.rt import PlanarArray, Transmitter, RadioMapSolver

OUT = os.environ.get("OUT", "out_twin")
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(11)
P = sr.BANDS["3p5GHz"]
REF_RATE = float(os.environ.get("REF_RATE", "531248044.97"))
NAP = sr.NUM_AP


# ------------------------------------------------------------------ ray tracing (once)
def ray_trace():
    f = f"{OUT}/pathgain_najah_3p5GHz.npz"
    if os.path.exists(f):
        return dict(np.load(f))
    aps = sr.ap_positions()
    scene = sr._load()
    scene.frequency = P["fc"]; scene.bandwidth = P["bw"]
    scene.tx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    scene.rx_array = scene.tx_array
    for i, xyz in enumerate(aps):
        scene.add(Transmitter(f"ap{i}", position=xyz.tolist(), power_dbm=P["ap_dbm"]))
    t = time.time()
    rm = RadioMapSolver()(scene, max_depth=5, cell_size=[sr.CELL, sr.CELL],
                          samples_per_tx=(10**6 if os.environ.get("QUICK") else 10**7),
                          center=[0., 0., sr.UE_HEIGHT], orientation=[0., 0., 0.],
                          size=sr.CFG["size"], diffraction=True)
    pg = np.array(rm.path_gain.numpy()); centers = np.array(rm.cell_centers.numpy())
    valid = (pg.max(0) > 0) & sr.OUTDOOR & sr.area_mask(centers)
    print(f"ray tracing {time.time()-t:.0f}s")
    np.savez_compressed(f, pg=pg, centers=centers, valid=valid, aps=aps)
    return dict(pg=pg, centers=centers, valid=valid, aps=aps)


D = ray_trace()
pg, centers, valid, aps = D["pg"], D["centers"], D["valid"].astype(bool), D["aps"]
pg_db = 10*np.log10(np.maximum(pg, 1e-30))
lin = 10**((P["ap_dbm"] + pg_db)/10)                      # [ap,H,W] received power, mW
Nue = 10**((-174 + 10*np.log10(P["bw"]) + P["nf_ue"])/10)
Nap_dbm = -174 + 10*np.log10(P["bw"]) + P["nf_ap"]

# user drops: same rule as the EdgeCloudSim rate tables (outdoor, <= 55 m from own AP)
users = []
for a in range(NAP):
    d = np.linalg.norm(centers[..., :2] - aps[a, :2], axis=-1)
    idx = np.argwhere(valid & (d <= sr.MAX_CELL_RADIUS))
    pick = idx[rng.choice(len(idx), sr.SAMPLES_PER_AP, replace=len(idx) < sr.SAMPLES_PER_AP)]
    users += [(a, h, w) for h, w in pick]
U = np.array(users)                                       # [n,3] ap,h,w
Lu = lin[:, U[:, 1], U[:, 2]]                             # [ap, n]
S = Lu[U[:, 0], np.arange(len(U))]
sinr_ul = P["ue_dbm"] + pg_db[U[:, 0], U[:, 1], U[:, 2]] - Nap_dbm - sr.UL_IOT_DB


def dl_sinr(chan):
    same = chan[:, None] == chan[U[:, 0]][None, :]
    I = (Lu*same).sum(0) - S
    return 10*np.log10(S/(I + Nue))


def outage_share(chan):
    return float(np.mean((dl_sinr(chan) < sr.SINR_MIN_DB) | (sinr_ul < sr.SINR_MIN_DB)))


# ------------------------------------------------------------------ (1) frequency planning
base = np.arange(NAP) % sr.REUSE
best, best_val = base.copy(), outage_share(base)
cur, cur_val = base.copy(), best_val
T0, hist = 0.02, []
for it in range(6000):
    T = T0*(1 - it/6000) + 1e-5
    cand = cur.copy(); k = rng.integers(NAP); cand[k] = (cand[k] + rng.integers(1, sr.REUSE)) % sr.REUSE
    v = outage_share(cand)
    if v < cur_val or rng.random() < np.exp((cur_val - v)/T):
        cur, cur_val = cand, v
        if v < best_val:
            best, best_val = cand.copy(), v
    hist.append(best_val)
print("channel plan  base:", base.tolist(), f"outage {100*outage_share(base):.2f}%")
print("channel plan  opt :", best.tolist(), f"outage {100*best_val:.2f}%")


PHI_AN = float(os.environ.get("PHI_AN", "0.3"))     # AN power share used on demand
RS_REQ = float(os.environ.get("RS_REQ", "1.0"))     # required secrecy rate [bit/s/Hz]
eve_pix = np.argwhere(valid)
E = eve_pix[rng.choice(len(eve_pix), 400, replace=False)]   # 400 random Eve positions
Le = lin[:, E[:, 0], E[:, 1]]                                # [ap, n_eve]


def sop(chan, phi, Rs):
    """secrecy-outage probability of every user (average over Eve positions) and Bob's SINR"""
    a = U[:, 0]
    sdl = dl_sinr(chan)
    Se = Le[a]                                                # Bob's AP received at Eve
    same = (chan[:, None] == chan[a][None, :])
    Ie = np.einsum("ae,au->ue", Le, same) - Se                # co-channel interference at Eve
    sinr_e = (1 - phi)*Se/(phi*Se + Ie + Nue)                 # AN hits Eve ...
    sinr_b = (1 - phi)*10**(sdl/10)                           # ... but is nulled at Bob
    cs = np.maximum(np.log2(1 + sinr_b)[:, None] - np.log2(1 + sinr_e), 0)
    return (cs < Rs).mean(1), sinr_b


def secrecy_cols(chan):
    s0, _ = sop(chan, 0.0, RS_REQ)
    s1, sb = sop(chan, PHI_AN, RS_REQ)
    _, _, _, se_an, out_an = sr.link_adaptation(10*np.log10(np.maximum(sb, 1e-12)), 1)
    f_an = np.where(out_an, 0, se_an*P["bw"]/REF_RATE)
    return np.column_stack([s0, s1, f_an])



def write_table(chan, name):
    sec = secrecy_cols(chan)
    sdl = dl_sinr(chan)
    mcs_dl, bler_dl, _, sedl, out_dl = sr.link_adaptation(sdl, 1)
    mcs_ul, bler_ul, _, seul, out_ul = sr.link_adaptation(sinr_ul, 0)
    out = out_dl | out_ul
    fdl = np.where(out, 0, sedl*P["bw"]/REF_RATE); ful = np.where(out, 0, seul*P["bw"]/REF_RATE)
    c = centers[U[:, 1], U[:, 2]]
    dist = np.linalg.norm(c[:, :2] - aps[U[:, 0], :2], axis=1)
    hdr = ("ap_id,x,y,dist_m,sinr_dl_db,sinr_ul_db,mcs_dl,mcs_ul,bler_dl,bler_ul,se_dl,se_ul,rate_factor_dl,"
           "rate_factor_ul,outage,sop,sop_an,rate_factor_dl_an")
    tab = np.column_stack([U[:, 0], c[:, 0], c[:, 1], dist, sdl, sinr_ul, mcs_dl, mcs_ul, bler_dl, bler_ul,
                           sedl, seul, fdl, ful, out.astype(int), sec])
    fmt = ["%d", "%.1f", "%.1f", "%.1f", "%.2f", "%.2f", "%d", "%d", "%.4f", "%.4f", "%.4f", "%.4f", "%.4f", "%.4f", "%d",
           "%.4f", "%.4f", "%.4f"]
    np.savetxt(f"{OUT}/rate_table_{name}_3p5GHz.csv", tab, delimiter=",", header=hdr, comments="", fmt=fmt)
    ok = ~out
    return dict(outage_pct=float(100*out.mean()), median_sinr_dl=float(np.median(sdl)),
                mean_rate_dl_mbps=float(np.mean(sedl)*P["bw"]/1e6),
                secure_pct=float(100*np.mean(sec[ok, 0] <= 0.1)),
                secure_with_an_pct=float(100*np.mean(np.minimum(sec[ok, 0], sec[ok, 1]) <= 0.1)),
                mean_sop=float(np.mean(sec[ok, 0])), mean_sop_an=float(np.mean(sec[ok, 1])))


summ = {"base": write_table(base, "najah_base"), "opt": write_table(best, "najah_opt"),
        "plan_base": base.tolist(), "plan_opt": best.tolist(), "phi_an": PHI_AN, "rs_req": RS_REQ}

# full-map SINR with each plan (for the figure)
def map_sinr(chan):
    serv = np.full(valid.shape, -1)
    d = np.linalg.norm(centers[None, ..., :2] - aps[:, None, None, :2], axis=-1)
    own = d.argmin(0)                                   # nearest AP = EdgeCloudSim location
    Sx = np.take_along_axis(lin, own[None], 0)[0]
    same = chan[:, None, None] == chan[own][None]
    I = (lin*same).sum(0) - Sx
    s = 10*np.log10(Sx/(I + Nue)); s[~valid] = np.nan
    return s
np.savez_compressed(f"{OUT}/plan_maps.npz", base=map_sinr(base), opt=map_sinr(best), centers=centers,
                    aps=aps, plan_base=base, plan_opt=best, hist=np.array(hist))

# ------------------------------------------------------------------ (2) physical-layer security sweep
chan = best
sdl_b = dl_sinr(chan)
sec = {}
for phi in [0.0, 0.1, 0.2, 0.3, 0.5]:
    for Rs in [0.5, 1.0, 2.0]:
        so, sb = sop(chan, phi, Rs)
        sec[f"{phi}_{Rs}"] = dict(phi=phi, Rs=Rs, mean_sop=float(so.mean()), share_secure=float(np.mean(so <= 0.1)),
                                  bob_capacity_loss_pct=float(100*(1 - np.mean(np.log2(1 + sb))/np.mean(np.log2(1 + 10**(sdl_b/10))))))
so0, _ = sop(chan, 0.0, RS_REQ); so3, _ = sop(chan, PHI_AN, RS_REQ)
np.savez_compressed(f"{OUT}/secrecy.npz", xy=centers[U[:, 1], U[:, 2]][:, :2], sop0=so0, sop3=so3, aps=aps,
                    eve=centers[E[:, 0], E[:, 1]][:, :2])
summ["secrecy"] = sec
json.dump(summ, open(f"{OUT}/twin_summary.json", "w"), indent=1)
print(json.dumps({k: v for k, v in summ.items() if k != "secrecy"}, indent=1))
for k, v in sec.items():
    print(k, {kk: round(vv, 3) for kk, vv in v.items()})
