"""
Three-phase precursor P(t) -- the theoretically-correct early-warning signal
from "The Trigonometry of Collapse" (Chapter 8, Theorem 8.2; angular form
sec 16.3), built on the validated Fisher-Ricci metric pipeline.

Per the spec, P(t) is the CONJUNCTION of three phases, in temporal order:

  Phase 1:  Edot > 0                    (energy rising)
            = (1-gamma)[ MFLS*||Fbase||*cos(theta) - MFLS^2 ]  > 0
            longest lead, MOST false positives (this is what E alone captures)

  Phase 2:  Rdot > 0                    (Kuramoto synchronisation building)
            R(t) = | (1/N) sum_i exp(i*phi_i) |  , phi from phase extraction

  Phase 3:  thetaddot > 0               (angular decoherence accelerating)
            theta_{t+1} - 2 theta_t + theta_{t-1} > 0
            shortest lead, FEWEST false positives

Theorem 8.2: P(t)  =>  d/dt SafetyRatio(t) < 0.
Honest-scope (sec 16.4): three-phase precursor is PROVED; thetaddot as a
usable signal is TESTABLE -- this script is that test.

The proved leading indicator (Derivations sec 4.6) is MFLS = ||g_X|| itself:
with Fbase=0, Edot = -(1-gamma) MFLS^2, so an MFLS spike precedes an E drop.
We report MFLS alongside the three phases.

Everything is strictly walk-forward: G(t), mu(t), std(t) use only trailing
data (verified), phases use only t-1, t, t+1... wait -- theta_{t+1} would be
lookahead. Per sec 16.3 the discrete thetaddot uses a CENTERED difference;
for a causal detector we use the BACKWARD second difference
theta_t - 2 theta_{t-1} + theta_{t-2}, which uses only past/present. Noted
explicitly as the causal variant of the spec's formula.
"""
import numpy as np, pandas as pd

# Build the validated metric pipeline (G_roll, mu_roll, std_roll, etc.)
exec(open("/home/claude/amoc_rolling_ricci.py").read().split('E_online = np.full')[0])

# Fbase per canonical spec sec 2: Fbase = -alpha*Xtilde - L*X (centred drift +
# Laplacian coupling). For the diagnostic phases we need cos(theta_t) =
# <gX, Fbase>/(||gX|| ||Fbase||). alpha and L are calibration constants; we
# estimate a data-driven Laplacian L from the calibration-window channel
# covariance (graph Laplacian of the |correlation| graph) and alpha from the
# mean reversion scale. This is used ONLY to form the alignment angle for
# Phase 1/Phase 3, exactly as the spec's angular precursor requires.
calib_slice = np.array([(Xt[t] - mu_roll[t]) / std_roll[t]
                        for t in range(t0, min(t0 + WINDOW, T))])
C_corr = np.corrcoef(calib_slice.T)
A_adj = np.abs(C_corr) - np.eye(C_corr.shape[0])
L_graph = np.diag(A_adj.sum(axis=1)) - A_adj          # graph Laplacian
alpha_fb = 1.0 / np.median(np.linalg.norm(calib_slice, axis=1) + 1e-9)


def phase_extract(Zc):
    """Kuramoto phase per channel: phi_i = angle of analytic-signal proxy.
    For a static snapshot we use the sign/magnitude embedding phi_i =
    atan2(Z_i, Z_running) is not available; instead use the Hilbert-free
    proxy phi_i = angle( Z_i + i * (Z_i - Zbar) ), which maps each channel's
    deviation and its centred part to a phase -- standard for phase coherence
    on multi-channel state (Trigonometry sec 7.1)."""
    zbar = Zc.mean()
    return np.arctan2(Zc - zbar, Zc + 1e-12)


T_all = T
E_arr = np.full(T_all, np.nan)
MFLS_arr = np.full(T_all, np.nan)
cos_theta_arr = np.full(T_all, np.nan)
theta_arr = np.full(T_all, np.nan)
R_arr = np.full(T_all, np.nan)
gamma_arr = np.full(T_all, np.nan)
B_arr = np.full(T_all, np.nan)          # worst-case adversarial driver
rho_eff_arr = np.full(T_all, np.nan)    # effective decay rate -Edot/E

# theta = median calm-period energy (Derivations 5.5), computed on calibration
theta_cal = []
for t in range(t0, min(t0 + WINDOW, T)):
    Zc = (Xt[t] - mu_roll[t]) / std_roll[t]
    theta_cal.append(float(Zc @ G_roll[t] @ Zc))
THETA_GAIN = float(np.median(theta_cal))
# M_adv (adversary budget): calm-period 95th-pct gradient norm scale
madv_cal = []
for t in range(t0, min(t0 + WINDOW, T)):
    Zc = (Xt[t] - mu_roll[t]) / std_roll[t]
    madv_cal.append(float(np.linalg.norm(2.0 * G_roll[t] @ Zc)))
M_ADV = float(np.percentile(madv_cal, 95))
print(f"theta (median calm E) = {THETA_GAIN:.4f}   M_adv (95pct calm MFLS) = {M_ADV:.4f}")

for t in range(t0, T_all):
    mu, G, std = mu_roll[t], G_roll[t], std_roll[t]
    Z = (Xt[t] - mu) / std
    GZ = G @ Z
    E = float(Z @ GZ)
    gX = 2.0 * GZ                         # canonical gradient (J=I)
    MFLS = float(np.linalg.norm(gX))      # proved leading indicator
    Fbase = -alpha_fb * Z - L_graph @ Z   # centred drift + Laplacian (spec sec2)
    nF = float(np.linalg.norm(Fbase))
    ct = float(np.dot(gX, Fbase) / (MFLS * nF)) if MFLS > 1e-12 and nF > 1e-12 else 0.0
    phi = phase_extract(Z)
    R = float(np.abs(np.mean(np.exp(1j * phi))))

    # --- adaptive damping gamma = E/(E+theta) (Derivations 5.2) ---
    gamma = E / (E + THETA_GAIN)
    # --- worst-case adversarial driver B (saddle-point game, Derivations 5.2) ---
    #     B = <gX,Fbase> + M_adv*||gX|| - ||gX||^2 ;  B>0 => even optimal
    #     braking cannot prevent energy rise (true alarm condition)
    B = float(np.dot(gX, Fbase)) + M_ADV * MFLS - MFLS ** 2
    # --- effective decay rate rho_eff = -Edot/E = (1-gamma)(||gX||^2 - <gX,Fbase>)/E ---
    Edot = (1.0 - gamma) * (np.dot(gX, Fbase) - MFLS ** 2)
    rho_eff = -Edot / E if E > 1e-12 else np.nan

    E_arr[t] = E; MFLS_arr[t] = MFLS
    cos_theta_arr[t] = np.clip(ct, -1.0, 1.0)
    theta_arr[t] = np.arccos(np.clip(ct, -1.0, 1.0))
    R_arr[t] = R; gamma_arr[t] = gamma
    B_arr[t] = B; rho_eff_arr[t] = rho_eff

# ---- Phase conditions (causal finite differences) ----
def deriv_pos(x):
    d = np.full_like(x, np.nan)
    d[1:] = x[1:] - x[:-1]
    return d > 0

# smooth phase signals slightly over a few steps for derivative stability
# (a short causal window on the PHASE quantities only, not on the state data)
def causal_smooth(x, w=15):
    out = np.full_like(x, np.nan)
    for i in range(len(x)):
        lo = max(0, i - w + 1)
        seg = x[lo:i+1]
        seg = seg[~np.isnan(seg)]
        if len(seg) > 0:
            out[i] = seg.mean()
    return out

E_s = causal_smooth(E_arr)
R_s = causal_smooth(R_arr)
theta_s = causal_smooth(theta_arr)

phase1 = deriv_pos(E_s)                                    # Edot > 0
phase2 = deriv_pos(R_s)                                    # Rdot > 0
# Phase 3: backward second difference of theta > 0 (causal thetaddot)
theta_ddot = np.full(T_all, np.nan)
theta_ddot[2:] = theta_s[2:] - 2.0 * theta_s[1:-1] + theta_s[:-2]
phase3 = theta_ddot > 0

P = phase1 & phase2 & phase3

res = pd.DataFrame({
    "date": dates, "E": E_arr, "MFLS": MFLS_arr,
    "cos_theta": cos_theta_arr, "R": R_arr, "gamma": gamma_arr,
    "B": B_arr, "rho_eff": rho_eff_arr,
    "phase1_Edot": phase1, "phase2_Rdot": phase2, "phase3_thetaddot": phase3,
    "P": P, "moc_index": moc_index,
}).set_index("date")
res.to_csv("/home/claude/amoc_precursor_Pt_results.csv")

print(f"\n=== Three-phase precursor P(t) on AMOC ===")
print(f"Steps evaluated: {int((~np.isnan(E_arr)).sum())}")
print(f"Phase 1 (Edot>0) active:        {np.nanmean(phase1[t0:])*100:.1f}% of steps")
print(f"Phase 2 (Rdot>0) active:        {np.nanmean(phase2[t0:])*100:.1f}% of steps")
print(f"Phase 3 (thetaddot>0) active:   {np.nanmean(phase3[t0:])*100:.1f}% of steps")
print(f"Full precursor P(t) active:     {np.nanmean(P[t0:])*100:.1f}% of steps")

# --- selectivity test: P(t) vs Phase-1-only, around the real 2009-2010 crisis
def rate(mask, lo, hi):
    w = res.loc[lo:hi]
    return float(w[mask].mean()) if len(w) else float('nan')

print("\n=== Selectivity: fire-rate in crisis vs calm windows ===")
for label, lo, hi in [
    ("2009-2010 CRISIS", "2009-08-01", "2010-04-30"),
    ("2012 calm       ", "2012-01-01", "2012-12-31"),
    ("2016 calm       ", "2016-01-01", "2016-12-31"),
    ("2019 calm       ", "2019-01-01", "2019-12-31"),
]:
    print(f"{label}:  Phase1-only={rate('phase1_Edot',lo,hi)*100:5.1f}%   full P(t)={rate('P',lo,hi)*100:5.1f}%")

print("\n=== MFLS (proved leading indicator) vs E, crisis window ===")
cw = res.loc["2009-08-01":"2010-04-30"]
print(f"MFLS peak date: {cw.MFLS.idxmax().date()}  |  E peak date: {cw.E.idxmax().date()}")
print(f"MOC trough date in window: {cw.moc_index.idxmin().date()} (MOC={cw.moc_index.min():.2f})")

print("\n=== ADAPTIVE-FRICTION diagnostics (B and rho_eff) ===")
print("B>0 = even optimal braking cannot prevent energy rise (true alarm).")
print(f"B>0 active overall: {np.nanmean((res.B>0).values)*100:.1f}% of steps")
for label, lo, hi in [
    ("2009-2010 CRISIS", "2009-08-01", "2010-04-30"),
    ("2012 calm       ", "2012-01-01", "2012-12-31"),
    ("2016 calm       ", "2016-01-01", "2016-12-31"),
    ("2019 calm       ", "2019-01-01", "2019-12-31"),
]:
    w = res.loc[lo:hi]
    b_rate = float((w.B > 0).mean()) * 100
    rho_min = float(w.rho_eff.min())
    rho_mean = float(w.rho_eff.mean())
    print(f"{label}:  B>0={b_rate:5.1f}%   rho_eff min={rho_min:7.3f} mean={rho_mean:6.3f}")

print("\nrho_eff = -Edot/E : the system's instantaneous self-correction rate.")
print("A COLLAPSE toward 0 (or negative) = system losing restoring ability.")
print("Lowest-rho_eff dates across full series (candidate precursor moments):")
low_rho = res.dropna(subset=["rho_eff"]).nsmallest(8, "rho_eff")[["rho_eff", "B", "MFLS", "moc_index"]]
print(low_rho.to_string())

# =====================================================================
#  PREDICTIVE TEST: do MFLS / rho_eff / B fire BEFORE low-MOC events?
#  Walk-forward, causal. An "event" = MOC crossing below its 5th-pctile.
#  A "signal" fires when the indicator crosses its own alarm threshold.
#  We measure, at horizons h, the hit-rate (events preceded by a signal in
#  [t-h, t]) and the false-alarm rate (signals not followed by an event in
#  [t, t+h]). Thresholds set ONLY on the calibration window (no leakage).
# =====================================================================
print("\n" + "=" * 60)
print("PREDICTIVE LEAD TEST (walk-forward, causal)")
print("=" * 60)

r = res.dropna(subset=["E", "MFLS", "rho_eff", "B", "moc_index"]).copy()
n = len(r)
cal_n = int((r.index < dates.iloc[t0 + WINDOW]).sum())  # calibration portion
cal_n = max(cal_n, 500)

moc_v = r["moc_index"].values
MOC_EVENT_THRESH = np.percentile(moc_v[:cal_n], 5)  # calm-defined "weak MOC"

def event_onsets(moc, thr, refractory):
    on = []
    last = -refractory - 1
    for i in range(1, len(moc)):
        if moc[i] < thr and moc[i-1] >= thr and (i - last) > refractory:
            on.append(i); last = i
    return on

REFRAC = 180  # ~90 days: distinct events
events = event_onsets(moc_v, MOC_EVENT_THRESH, REFRAC)
print(f"MOC event threshold (5th pctile calm): {MOC_EVENT_THRESH:.2f} Sv")
print(f"{len(events)} distinct low-MOC onset events over the series")

def signal_onsets(sig, thr, refractory, direction="above"):
    on = []
    last = -refractory - 1
    for i in range(1, len(sig)):
        if direction == "above":
            cr = sig[i] > thr and sig[i-1] <= thr
        else:
            cr = sig[i] < thr and sig[i-1] >= thr
        if cr and (i - last) > refractory:
            on.append(i); last = i
    return on

def evaluate(sig_vals, thr, direction, horizon_steps):
    alarms = signal_onsets(sig_vals, thr, REFRAC, direction)
    hits = 0
    leads = []
    for ev in events:
        pre = [a for a in alarms if 0 <= ev - a <= horizon_steps]
        if pre:
            hits += 1
            leads.append((ev - min(pre)) / 2.0)  # days
    fa = sum(1 for a in alarms if not any(0 <= ev - a <= horizon_steps for ev in events))
    hr = hits / len(events) if events else float('nan')
    far = fa / len(alarms) if alarms else float('nan')
    return len(alarms), hr, far, (np.mean(leads) if leads else float('nan'))

# thresholds from calibration window only
MFLS_THR = np.percentile(r["MFLS"].values[:cal_n], 90)
RHO_THR = np.percentile(r["rho_eff"].values[:cal_n], 10)   # LOW rho = alarm
B_THR = 0.0                                                # B>0 = alarm by theory

print(f"\nThresholds (calibration-only): MFLS>{MFLS_THR:.2f}, rho_eff<{RHO_THR:.3f}, B>0")
print(f"\n{'horizon':>8} {'indicator':>10} {'n_alarm':>8} {'hit_rate':>9} {'FA_rate':>8} {'lead(d)':>8}")
for hz_days in [30, 60, 90, 180]:
    hz = hz_days * 2
    for name, vals, thr, direction in [
        ("MFLS", r["MFLS"].values, MFLS_THR, "above"),
        ("rho_eff", r["rho_eff"].values, RHO_THR, "below"),
        ("B", r["B"].values, B_THR, "above"),
    ]:
        na, hr, far, lead = evaluate(vals, thr, direction, hz)
        print(f"{hz_days:>6}d {name:>10} {na:>8} {hr:>8.1%} {far:>8.1%} {lead:>8.1f}")

# Also: does MFLS lead the specific 2009-2010 event with real lead time?
print("\n=== MFLS lead on the 2009-2010 near-collapse specifically ===")
pre_crisis = r.loc["2009-06-01":"2009-12-21"]
mfls_base = np.percentile(r["MFLS"].values[:cal_n], 90)
first_cross = pre_crisis[pre_crisis["MFLS"] > mfls_base]
if len(first_cross):
    fc = first_cross.index[0]
    trough = r.loc["2009-08-01":"2010-04-30", "moc_index"].idxmin()
    lead_days = (trough - fc).days
    print(f"First MFLS alarm before trough: {fc.date()}  |  trough: {trough.date()}  |  LEAD = {lead_days} days")
else:
    print("MFLS did not cross the calm-threshold in the pre-crisis window")
