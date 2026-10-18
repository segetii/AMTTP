"""Gated extra loop for CDCT (always-on restore kept).

    zdot = F_base - g_X - Gamma * alpha_+ * g_X

    g_X    = 2 G z
    alpha  = <F_base - g_X, g_X> / ||g_X||^2
    alpha_+ = max(alpha, 0)

Permission is alpha_+. Gamma is size only. Idle iff alpha <= 0, with no A8.
"""
from __future__ import annotations

import numpy as np

EPS = 1e-15


def g_X(z, G):
    return 2.0 * (G @ z)


def alpha_from_residual(F_base, g):
    """Plant residual alpha and passive energy rate Edot = <R, g>."""
    R = F_base - g
    g2 = float(g @ g)
    Edot = float(g @ R) if np.all(np.isfinite(R)) and np.all(np.isfinite(g)) else np.nan
    if g2 < EPS or not np.isfinite(Edot):
        return 0.0, Edot, g2, True
    return Edot / g2, Edot, g2, False


def extra_coeff(Gamma, alpha):
    """Coefficient of g_X in the extra term: Gamma * alpha_+."""
    return float(Gamma) * max(float(alpha), 0.0)


def target_rate_coeff(alpha_hat, eta, d_parallel=0.0):
    """Smallest q >= 0 guaranteeing Edot <= -eta*||g||^2.

    Assumes the true projected rate satisfies
        alpha_true <= alpha_hat + d_parallel.
    Here d_parallel is a one-sided upper bound on projected model error.
    """
    if eta < 0.0 or d_parallel < 0.0:
        raise ValueError("eta and d_parallel must be non-negative")
    return max(float(alpha_hat) + float(eta) + float(d_parallel), 0.0)


def threat_scaled_coeff(alpha_hat, k, d_parallel=0.0):
    """Continuous threat-scaled q with robust projected-error margin.

    q = (1+k) [alpha_hat + d_parallel]_+.
    If alpha_true <= alpha_hat+d_parallel and k >= 0, then Edot <= 0.
    Where the robust threat is positive, Edot <= -k*threat*||g||^2.
    """
    if k < 0.0 or d_parallel < 0.0:
        raise ValueError("k and d_parallel must be non-negative")
    return (1.0 + float(k)) * max(
        float(alpha_hat) + float(d_parallel), 0.0
    )


def apply_authority(q_required, q_max):
    """Apply an actuator ceiling and expose, rather than hide, infeasibility."""
    if q_required < 0.0 or q_max < 0.0:
        raise ValueError("q_required and q_max must be non-negative")
    q_applied = min(float(q_required), float(q_max))
    return q_applied, bool(q_required > q_max)


def certified_gradient_margin(alpha_hat, d_parallel, q_applied):
    """Certified eta in Edot <= -eta*||g||^2 under the error bound.

    A negative return means even non-increase cannot be certified.
    """
    if d_parallel < 0.0 or q_applied < 0.0:
        raise ValueError("d_parallel and q_applied must be non-negative")
    return float(q_applied) - float(alpha_hat) - float(d_parallel)


def authority_limited_target(alpha_hat, eta, d_parallel, q_max):
    """Target-rate law with applied gain, authority flag and certified rate."""
    q_required = target_rate_coeff(alpha_hat, eta, d_parallel)
    q_applied, authority_loss = apply_authority(q_required, q_max)
    eta_certified = certified_gradient_margin(
        alpha_hat, d_parallel, q_applied
    )
    return {
        "q_required": q_required,
        "q_applied": q_applied,
        "authority_loss": authority_loss,
        "eta_certified": eta_certified,
        "target_met_if_bound_holds": eta_certified >= eta,
        "nonincrease_if_bound_holds": eta_certified >= 0.0,
    }


def authority_limited_scaled(alpha_hat, k, d_parallel, q_max):
    """Threat-scaled law with applied gain and its certified gradient margin."""
    q_required = threat_scaled_coeff(alpha_hat, k, d_parallel)
    q_applied, authority_loss = apply_authority(q_required, q_max)
    eta_certified = certified_gradient_margin(
        alpha_hat, d_parallel, q_applied
    )
    return {
        "q_required": q_required,
        "q_applied": q_applied,
        "authority_loss": authority_loss,
        "eta_certified": eta_certified,
        "nonincrease_if_bound_holds": eta_certified >= 0.0,
    }


def hjb_gated_feedback(
    alpha_hat,
    d_parallel,
    value_grad_dot_g,
    kappa,
    gamma_max=1.0,
):
    """Rate-free HJB gain for the robust gated actuator -Gamma*r_+*g.

    Running intervention cost is kappa*Gamma^2. The Hamiltonian term is
        kappa*Gamma^2 - Gamma*r_+*(nabla V . g),
    so Gamma_u = r_+*(nabla V.g)/(2*kappa).
    """
    if d_parallel < 0.0 or kappa <= 0.0 or gamma_max < 0.0:
        raise ValueError(
            "d_parallel and gamma_max must be non-negative; kappa positive"
        )
    robust_threat = max(float(alpha_hat) + float(d_parallel), 0.0)
    gamma_u = (
        robust_threat * float(value_grad_dot_g) / (2.0 * float(kappa))
    )
    gamma = float(np.clip(gamma_u, 0.0, gamma_max))
    q_required = gamma * robust_threat
    return {
        "robust_threat": robust_threat,
        "gamma_u": gamma_u,
        "gamma": gamma,
        "q_required": q_required,
        "dormant": robust_threat == 0.0,
    }


def hjb_with_target_filter(
    alpha_hat,
    eta,
    d_parallel,
    value_grad_dot_g,
    kappa,
    q_max,
    gamma_max=1.0,
):
    """Compose HJB performance feedback with the target-rate safety filter."""
    hjb = hjb_gated_feedback(
        alpha_hat,
        d_parallel,
        value_grad_dot_g,
        kappa,
        gamma_max,
    )
    q_safety = target_rate_coeff(alpha_hat, eta, d_parallel)
    q_required = max(hjb["q_required"], q_safety)
    q_applied, authority_loss = apply_authority(q_required, q_max)
    eta_certified = certified_gradient_margin(
        alpha_hat, d_parallel, q_applied
    )
    return {
        **hjb,
        "q_hjb": hjb["q_required"],
        "q_safety": q_safety,
        "q_required": q_required,
        "q_applied": q_applied,
        "authority_loss": authority_loss,
        "eta_certified": eta_certified,
        "target_met_if_bound_holds": eta_certified >= eta,
        "safety_filter_active": q_safety > hjb["q_required"],
    }


def safety_bounded_hjb_feedback(
    alpha_hat,
    eta,
    d_parallel,
    value_grad_dot_g,
    kappa,
    q_max,
):
    """Bound first, optimize second.

    Dynamics use the direct extra coefficient q:
        xdot = F_hat - g - q*g.
    Safety requires q >= q_safe=[alpha_hat+d_parallel+eta]_+.
    When q_safe=0 the gate restricts the set to {0} (exact dormancy).
    Otherwise HJB minimizes over [q_safe, q_max].
    """
    if (
        eta < 0.0
        or d_parallel < 0.0
        or kappa <= 0.0
        or q_max < 0.0
    ):
        raise ValueError(
            "eta, d_parallel and q_max must be non-negative; kappa positive"
        )
    q_safe = target_rate_coeff(alpha_hat, eta, d_parallel)
    q_unconstrained = max(float(value_grad_dot_g) / (2.0 * kappa), 0.0)

    if q_safe == 0.0:
        q_applied = 0.0
        authority_loss = False
        feasible = True
    elif q_safe <= q_max:
        q_applied = float(np.clip(q_unconstrained, q_safe, q_max))
        authority_loss = False
        feasible = True
    else:
        # The constrained HJB set is empty. Apply maximum authority and expose it.
        q_applied = float(q_max)
        authority_loss = True
        feasible = False

    eta_certified = certified_gradient_margin(
        alpha_hat, d_parallel, q_applied
    )
    return {
        "q_safe": q_safe,
        "q_unconstrained": q_unconstrained,
        "q_applied": q_applied,
        "feasible": feasible,
        "authority_loss": authority_loss,
        "dormant": q_safe == 0.0,
        "lower_bound_active": bool(
            q_safe > 0.0 and q_unconstrained < q_safe
        ),
        "upper_bound_active": bool(
            q_safe > 0.0 and q_unconstrained > q_max
        ),
        "eta_certified": eta_certified,
        "target_met_if_bound_holds": eta_certified >= eta,
    }


def field_with_coeff(F_base, g, q):
    """Canonical field for a precomputed non-negative extra coefficient q."""
    if q < 0.0:
        raise ValueError("q must be non-negative")
    return F_base - g - float(q) * g


def field_target_rate(F_base_hat, g, eta, d_parallel=0.0):
    """Target-rate feedback field and its measured projected rate."""
    alpha_hat, _, _, _ = alpha_from_residual(F_base_hat, g)
    q = target_rate_coeff(alpha_hat, eta, d_parallel)
    return field_with_coeff(F_base_hat, g, q), alpha_hat, q


def field_threat_scaled(F_base_hat, g, k, d_parallel=0.0):
    """Threat-scaled feedback field and its measured projected rate."""
    alpha_hat, _, _, _ = alpha_from_residual(F_base_hat, g)
    q = threat_scaled_coeff(alpha_hat, k, d_parallel)
    return field_with_coeff(F_base_hat, g, q), alpha_hat, q


def field(F_base, g, Gamma, alpha=None):
    """Gated CDCT vector field. Always-on -g, extra only if alpha > 0."""
    if alpha is None:
        alpha, _, _, _ = alpha_from_residual(F_base, g)
    return F_base - g - extra_coeff(Gamma, alpha) * g, float(alpha)


def field_linear(z, L, G, Gamma):
    """Linear F_base = L z."""
    Fb = L @ z
    g = g_X(z, G)
    return field(Fb, g, Gamma)


def field_old_hjb(F_base, g, P, z, kappa, Gamma_max):
    """Paper-style HJB: Gamma_u = clip(alpha * nablaV^T g / (2 kappa), 0, Gmax).

    Extra term is still Gamma * alpha * g (signed alpha). A8 is nablaV^T g >= 0
    for V = z^T P z, nabla V = 2 P z.
    """
    alpha, _, _, sing = alpha_from_residual(F_base, g)
    nv_g = float((2.0 * (P @ z)) @ g)
    Gu = alpha * nv_g / (2.0 * kappa)
    Gamma = float(np.clip(Gu, 0.0, Gamma_max))
    return F_base - g - Gamma * alpha * g, alpha, Gamma, nv_g, sing


def euler_step(z, F_fn, dt):
    return z + dt * F_fn(z)
