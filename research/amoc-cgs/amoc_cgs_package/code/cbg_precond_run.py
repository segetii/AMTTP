"""Standalone preconditioned-gMAM CBG branch prediction with incremental
checkpointing (resumable if the process is reaped). Loads the cached metric
pipeline instead of rebuilding it."""
import numpy as np, pickle, os
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.metrics import accuracy_score
from gmam_solver import gmam_action_precond_richardson

C = pickle.load(open("/home/claude/cbg_cache.pkl", "rb"))
G_roll, mu_roll, std_roll = C["G_roll"], C["mu_roll"], C["std_roll"]
Xt, moc_index, t0, T, d, WINDOW = C["Xt"], C["moc_index"], C["t0"], C["T"], C["d"], C["WINDOW"]
dates = C["dates"]

STRIDE = 30
eval_ts = list(range(t0 + WINDOW, T - 730 * 2, STRIDE))
HZ_BRANCH = 365 * 2

def build_Fbase(t):
    w = np.array([(Xt[s] - mu_roll[s]) / std_roll[s] for s in range(max(t0, t - WINDOW), t)])
    Cc = np.corrcoef(w.T); A = np.abs(Cc) - np.eye(d)
    L = np.diag(A.sum(1)) - A
    a = 1.0 / (np.median(np.linalg.norm(w, axis=1)) + 1e-9)
    return a, L

# realized branches (same construction as main script)
real_future, valid = [], []
for t in [dates_i for dates_i in [rt for rt in eval_ts]]:
    tf = t + HZ_BRANCH
    if tf < T:
        real_future.append((Xt[tf] - mu_roll[tf]) / std_roll[tf]); valid.append(True)
    else:
        real_future.append(np.full(d, np.nan)); valid.append(False)
real_future = np.array(real_future); valid = np.array(valid)
rf = real_future[valid]; rf_z = (rf - rf.mean(0)) / (rf.std(0) + 1e-9)
link = linkage(rf_z, method="ward")
K_STAR = 2
realized_branch = fcluster(link, K_STAR, criterion="maxclust")
basin_centroids_raw = np.array([rf[realized_branch == k].mean(0) for k in range(1, K_STAR + 1)])

CKPT = "/home/claude/cbg_precond_ckpt.pkl"
if os.path.exists(CKPT):
    done = pickle.load(open(CKPT, "rb"))
else:
    done = {}

vt = [eval_ts[i] for i in range(len(eval_ts)) if valid[i]]
for n, t in enumerate(vt):
    if t in done:
        continue
    G = G_roll[t]; a_fb, L_fb = build_Fbase(t)
    Z0 = (Xt[t] - mu_roll[t]) / std_roll[t]
    Jc = -a_fb * np.eye(d) - L_fb - 2.0 * G
    def drift(Z, G=G, a_fb=a_fb, L_fb=L_fb): return (-a_fb * Z - L_fb @ Z) - 2.0 * G @ Z
    def jac(Z, Jc=Jc): return Jc
    Ak = np.zeros(K_STAR); dk = np.zeros(K_STAR)
    for k in range(K_STAR):
        Ak[k], dk[k] = gmam_action_precond_richardson(Z0, basin_centroids_raw[k], drift, jac,
                                                      N=24, n_iter=150)
    done[t] = (int(np.argmin(Ak)) + 1, float(np.sort(Ak)[1] - np.sort(Ak)[0]), float(dk.max()))
    if n % 20 == 0:
        pickle.dump(done, open(CKPT, "wb"))
        print(f"  {n}/{len(vt)} done", flush=True)
pickle.dump(done, open(CKPT, "wb"))

# assemble + score
pb = np.array([done[t][0] for t in vt])
am = np.array([done[t][1] for t in vt])
dl = np.array([done[t][2] for t in vt])
rb = realized_branch
acc = accuracy_score(rb, pb); base = max(np.bincount(rb)[1:]) / len(rb)
print(f"\n=== PRECONDITIONED CBG branch prediction (n={len(vt)}) ===")
print(f"Branch-match accuracy = {acc:.3f}  (baseline {base:.3f})")
print(f"Solver error delta: median={np.median(dl):.4f}, 95pct={np.percentile(dl,95):.4f}  (CBG ref ~0.043)")
cert = am > 2.0 * dl
print(f"\n=== Theorem A certification (converged solver) ===")
print(f"Certified {cert.mean()*100:.1f}% of points")
if cert.any():
    print(f"  accuracy-when-certified = {accuracy_score(rb[cert], pb[cert]):.3f}  (n={cert.sum()})")
if (~cert).any():
    print(f"  accuracy-when-abstained = {accuracy_score(rb[~cert], pb[~cert]):.3f}  (n={(~cert).sum()})")
if cert.any() and (~cert).any():
    print(f"  certificate lift = {accuracy_score(rb[cert],pb[cert]) - accuracy_score(rb[~cert],pb[~cert]):+.3f}")
