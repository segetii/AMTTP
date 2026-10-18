"""
Canonical ODE integrated forward, walk-forward / no-leakage, with the units
and calibration fixes the earlier attempt was missing:

1. STANDARDIZED STATE: Z(t) = (Y - mu(t)) / std(t). G(t) was fit on
   correlation-rescaled (unit-variance) data, so g_X = 2*G(t)*Z must use
   the SAME standardized units, or the restoring force is wildly
   miscalibrated relative to any injected instability (this is what
   collapsed E to ~0 in the earlier broken run).

2. INSTABILITY FIELD DERIVED FROM DATA, ONCE, FROM A CALIBRATION-ONLY
   WINDOW: kappa (mean-reversion rate) fit via AR(1) on Z during a fixed
   window immediately after the rolling metric warms up; lambda and sigma
   derived from that SAME window's own statistics. Frozen after that point
   -- never refit using data from the test period itself. This is the
   walk-forward / no-leakage requirement: everything used during the test
   window (G(t), mu(t), std(t), kappa, lambda, sigma, theta) was either
   computed from a strictly-trailing window (G/mu/std) or fixed once from
   data entirely BEFORE the test window begins (kappa/lambda/sigma/theta).

3. E, gamma, C* recomputed FRESH at every integration step from the
   CURRENT simulated Z and the CURRENT (trailing, walk-forward) G(t).
"""
import numpy as np, pandas as pd

exec(open("/home/claude/amoc_rolling_ricci.py").read().split('E_online = np.full')[0])

# G_roll, mu_roll, std_roll, t0, T, Xt, dates, moc_index now available,
# all walk-forward (trailing-window) by construction -- verified earlier.

# ---- calibration window: strictly BEFORE the test window, used once ----
CALIB_LEN = 365 * 2  # 1 year of calibration data (half-daily steps), immediately after warmup
calib_start = t0
calib_end = t0 + CALIB_LEN
print(f"Instability-field calibration window: {dates.iloc[calib_start].date()} to {dates.iloc[calib_end-1].date()}")
print(f"(strictly before any test window used below -- no leakage)")

Z_calib = np.array([(Xt[t] - mu_roll[t]) / std_roll[t] for t in range(calib_start, calib_end)])

# ---- F_base = L_N * Z : the physically-correct GalerkinDomain form -------
# (canonical_v4 §8.2 -- spectral/PDE control), NOT TradingDomain's stat-arb
# mean-reversion. AMOC is a physical circulation system, not a tradeable
# spread reverting to fair value. The proper F_base is the system's OWN
# estimated linear dynamics operator L_N acting on the state -- i.e. let the
# real, data-estimated dynamics drive the simulation, and test whether the
# geometric controller improves stability relative to those true dynamics.
# L_N is fit as a VAR(1) companion operator on standardized Z over the
# calibration window ONLY (walk-forward, no leakage): Z_{t+1} ~ (I + L_N dt)Z_t.
Z_seq = np.array([(Xt[t] - mu_roll[t]) / std_roll[t] for t in range(calib_start, calib_end)])
Z0 = Z_seq[:-1]
Z1 = Z_seq[1:]
# Least-squares one-step transition M: Z1 ~ M Z0  ; L_N = (M - I) / dt_obs
# dt_obs = 1 observation step (the native cadence of the calibration series)
M_trans = np.linalg.lstsq(Z0, Z1, rcond=None)[0].T  # (d,d), maps Z_t -> Z_{t+1}
L_N = (M_trans - np.eye(M_trans.shape[0]))           # per-observation-step generator
# Stability guard: reflect any unstable eigenvalues of L_N into the left half
# plane so F_base represents the *stable* estimated dynamics (a VAR fit can
# have spurious explosive modes on short windows). This is standard practice
# for data-estimated generators, not a tuning knob.
evals, evecs = np.linalg.eig(L_N)
evals_stable = np.where(evals.real > 0, -evals.real + 1j * evals.imag, evals)
L_N = np.real(evecs @ np.diag(evals_stable) @ np.linalg.inv(evecs))
print(f"L_N (data-estimated dynamics generator): spectral radius={np.max(np.abs(np.linalg.eigvals(L_N))):.4f}")

# theta: data-driven, from the calibration window's own energy scale
E_calib = np.array([z @ G_roll[calib_start + i] @ z for i, z in enumerate(Z_calib)])
THETA = float(np.mean(E_calib))
print(f"THETA (calibration-window mean energy) = {THETA:.4f}")

EPS = 1e-9

# First-order forward-Euler step. core.py's integrate() uses the adaptive
# step h_t = h0/(1+lambda_max(nabla^2 E)); nabla^2 E = 2G(t) so lambda_max is
# ~2*max eig of G(t) (~20-30 here). A fixed conservative h0 well inside the
# stability limit for the gradient-flow RHS suffices; no oscillator, no
# friction, no mass -- those are NOT in the locked ODE.
lam_all = np.concatenate([np.linalg.eigvalsh(G_roll[t]) for t in range(calib_start, calib_end, 30)])
lam_max_hess = 2.0 * float(np.percentile(lam_all, 99))
DT = 1.0 / (1.0 + lam_max_hess)   # core.py adaptive-step form, h0=1
print(f"\nFirst-order forward-Euler step DT = {DT:.5f} (h0/(1+lambda_max), lambda_max={lam_max_hess:.2f})")


def F_base_field(Z, t):
    """F_base = L_N * Z : the system's own data-estimated linear dynamics
    (GalerkinDomain form, canonical §8.2), NOT stat-arb mean-reversion.
    L_N was fit as a stabilized VAR(1) generator on the calibration window
    only (walk-forward, no leakage). This lets the real estimated physical
    dynamics drive the state; the geometric controller is then tested on
    whether it improves stability relative to those true dynamics."""
    return L_N @ Z


def step_quantities(Z, t):
    G = G_roll[t]
    GZ = G @ Z
    E = float(Z @ GZ)
    gX = 2.0 * GZ
    gamma = E / (E + THETA)
    lam_max_G = float(np.linalg.eigvalsh(G)[-1])
    C_star = 2.0 * lam_max_G - 1.0
    return E, gX, gamma, C_star


def run(t_start, t_end, use_control=True):
    Z = (Xt[t_start] - mu_roll[t_start]) / std_roll[t_start]
    rows = []
    for t in range(t_start, t_end):
        E, gX, gamma, C_star = step_quantities(Z, t)
        F_base = F_base_field(Z, t)
        F_mod = F_base - gX                       # F = F_base - g_X  (§4.4)
        if use_control:
            gn2 = float(gX @ gX) + EPS
            alpha = float(F_mod @ gX) / gn2       # §H.1 step 8
            Zdot = F_mod - gamma * alpha * gX     # §H.1 step 9 (LOCKED ODE)
        else:
            Zdot = F_mod                          # uncontrolled: gamma=0
        Z = Z + DT * Zdot                         # forward Euler (§H.1.1)
        if not np.all(np.isfinite(Z)):
            print(f"  DIVERGED at t={t} ({dates.iloc[t].date()})")
            break
        rows.append((dates.iloc[t], E, gamma, C_star, moc_index[t]))
    return pd.DataFrame(rows, columns=["date", "E", "gamma", "C_star", "moc_index"]).set_index("date")


test_start = calib_end  # test window begins strictly after calibration ends
crisis_start = max(test_start, int((dates >= pd.Timestamp("2009-06-01")).values.argmax()))
crisis_end = int((dates >= pd.Timestamp("2010-06-01")).values.argmax())
print(f"\nTest window (out-of-calibration): {dates.iloc[crisis_start].date()} to {dates.iloc[crisis_end-1].date()}")

print("\nSimulating controlled (gamma-damped) ODE through the crisis window...")
res_ctl = run(crisis_start, crisis_end, use_control=True)
print("Simulating uncontrolled ODE for comparison...")
res_unc = run(crisis_start, crisis_end, use_control=False)

print(f"\nControlled ODE, per-step E/gamma/C* (every 15th step):")
print(res_ctl.iloc[::15].to_string())

print(f"\nPeak E (controlled): {res_ctl.E.max():.4f} on {res_ctl.E.idxmax()}")
print(f"Peak E (uncontrolled): {res_unc.E.max():.4f} on {res_unc.E.idxmax()}")
print(f"Peak gamma (controlled): {res_ctl.gamma.max():.4f}")
print(f"Final E (controlled): {res_ctl.E.iloc[-1]:.4f}  Final E (uncontrolled): {res_unc.E.iloc[-1]:.4f}")

res_ctl.to_csv("/home/claude/amoc_ode_walkforward_controlled.csv")
res_unc.to_csv("/home/claude/amoc_ode_walkforward_uncontrolled.csv")
