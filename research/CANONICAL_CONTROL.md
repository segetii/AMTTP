# Canonical Dynamic Control Theory

### Extension VII — Control-Theoretic Inversion, its Diagnosis, its Rebuild, and its Gated Correction, in One Paper

One geometry. Two charts. Three CDCT versions are documented below in the
order they actually happened, each kept in full, ending in the single
physical law of Section 6. The training-chart family (Y\*) is specified
separately in Part VII. The two are not the same controller.

---

## Abstract

The Canonical geometric system has one restoring field, \(g_X=\nabla_X E\). A controller may only regulate the strength of intervention along that field; it may not invent a new direction. Three versions of that controller have existed:

1. **Version 1 — Control-Theoretic Inversion (Ext VII, "ControlInverse FIXED")**: \(\dot X=F_{\mathrm{base}}-u\langle F_{\mathrm{base}},g_X\rangle_+/\|g_X\|^2\,g_X\). No always-on restoring term. Full HJB, rate limit, and calibration of \(\beta,\kappa\).
2. **Version 2 — Canonical Dynamic Control Theory (the rebuild)**: diagnosed that Version 1 silently dropped the locked ODE's always-on \(-g_X\), rebuilt the controller as \(\dot X=F_{\mathrm{base}}-g_X-\Gamma\alpha g_X\), proved the Dormant Controller Theorem under a standing assumption A8, and built the Controlled Evolution Theory (future bundles, Control Flexibility Index).
3. **Version 3 — Gated residual (this work)**: found that Version 2's permission test, \(\nabla V^\top g_X\ge 0\) (A8), is not provable for every plant and produces false-on / missed-brake when it fails. Replaced permission with the residual's own sign, \(\alpha_+=\max(\alpha,0)\), removing A8 as a requirement for dormancy. Implemented and stress-tested against real (RAPID AMOC) and adversarial plants.

The final architecture extends Version 3 in four steps. Two closed-form laws
provide either a fixed target rate or threat-proportional descent. A
state-dependent conformal bound estimates projected model error. Safety
defines the admissible interval before HJB optimization. Finally, a protected
optimizer hook permits HJB, MPC, RL, or another scalar proposal method
without allowing it to weaken the Lyapunov bound. On 12,388 chronological
RAPID transitions, the selected 97% operating point had zero authority loss
and zero failures whenever its projected-error bound held; the
safety-bounded HJB attained 99.61% empirical target compliance.

On the training chart the spring is dropped. The plant is a
block-mean-normalised adaptive force \(F\), not raw SGD. The Y\* family
applies one directional damper
\(F_{\mathrm{eff}}=F-u\langle F,g_X\rangle_+/\|g_X\|^2\,g_X\), so the
orthogonal step is an invariant. Named gains (E, unified, robust,
adversarial, friction, ext7) are schedules on that actuator. Hadaptive
replaces a frozen \(\theta\) by a running dormant scale so the brake can
stand down. Always-on \(-g_X\) on this chart (`geo_cdct`) did not beat
the spring-free baseline and is withdrawn as a training default. Y\* is
not claimed as a default replacement for Adam.

Section 6 is the physical-well specification. Part VII is the training-chart
specification: one directional actuator, a scalar gain catalogue, a
block-local (vector) form, and Hadaptive as the dormancy fix. The two
charts share \(E\) and \(g_X\) and nothing else. Everything before
Section 6 is the record of how the physical law was reached, not a second
physical law.

---

## Part I — The Canonical Plant

Canonical energy: \(E(X)=S(X)^\top G S(X)\), \(G=G^\top\succ 0\). Restoring field:
\[
g_X = \nabla_X E = 2J^\top G S,\qquad J=\partial S/\partial X.
\]
In a linear chart \(z=X-\mu\): \(E=z^\top Gz\), \(g_X=2Gz\).

**Principle of Geometric Uniqueness.** Every control action acts through \(g_X\). No controller introduces an alternative restoring direction.

The **locked canonical ODE** (`canonical_system_v4`, the passive-plus-control system every version is meant to extend) is
\[
\dot X = F_{\mathrm{base}}(X) - g_X(X) - \gamma(X)\,\frac{\langle F_{\mathrm{base}}-g_X,\,g_X\rangle}{\|g_X\|^2}\,g_X(X).
\]
It has an explicit three-term reading: \(F_{\mathrm{base}}\) is the domain field; \(-g_X\) is the geometric correction forcing \(E\) to decrease, present **whether or not the controller acts**; the third term is adaptive damping. The document's own global-existence result (under \(\dot E\le 0\)) is built on \(-g_X\) doing real stabilising work with no controller at all.

---

## Part II — Version 1: Control-Theoretic Inversion (Ext VII, "ControlInverse FIXED")

Odeyemi Olusegun Israel, UK Patent Application No. 1026066039. Two flaws from an earlier draft were fixed here (non-circular \(\kappa\) calibration; \(\beta\) calibration), plus rate-constrained control and a policy-iteration algorithm were added.

### 2.1 Controlled dynamics as specified

\begin{equation}
\dot X = F_{\mathrm{base}}(X) - u\,\frac{\langle F_{\mathrm{base}},g_X\rangle_+}{\|g_X\|^2}\,g_X(X),
\qquad u(t)\in[0,1],\quad \lvert\dot u\rvert\le u_{\max}.
\end{equation}

There is **no always-on \(-g_X\)** in this equation. When \(u=0\), motion is \(F_{\mathrm{base}}\) alone.

Cost:
\[
J(u;X_0)=\int_0^\infty e^{-\beta t}\bigl[E(X(t))+\kappa u(t)^2\bigr]\,dt.
\]

### 2.2 Calibration of \(\beta\) (Fix 12)

\[
\beta=\frac{\rho}{2},\qquad \rho=\frac{2\kappa_0^2}{\theta+\bar E}
\]
(\(\rho\) is the Lyapunov decay rate from the v5/Ext1 descent theorem). With this choice \(V_0=E/\beta=2E/\rho\) has units of energy\(\times\)time, matching a Kramers escape-time form. At the calibrated point \(E=\theta\), \(V_0(\theta)=2\theta/\rho\) is the expected time to a critical threshold under the uncontrolled system. \(\beta<\rho/2\) makes the optimum always wait; \(\beta>\rho/2\) makes it myopically aggressive.

### 2.3 Calibration of \(\kappa\) (Fix 11)

\[
\rho=\frac{2\kappa_0^2}{\theta+\bar E},\qquad
c_\Sigma=\frac{2L_J^2\|G\|M_F^2}{\rho_{\min}}+\frac{2\lambda\|\mathcal P\|^2M_F^2\bar E}{\rho},
\]
\[
\kappa\ \le\ \frac{c_\Sigma}{\rho}
=\frac{L_J^2\|G\|M_F^2(\theta+\bar E)}{\rho_{\min}\kappa_0^2}
+\frac{\lambda\|\mathcal P\|^2M_F^2\bar E(\theta+\bar E)}{2\kappa_0^4}.
\]
All quantities on the right are pre-computed calibration constants (\(L_J\): Jacobian Lipschitz constant; \(\|G\|\): metric spectral norm; \(M_F\): force bound; \(\rho_{\min}=\lambda_{\min}(G)\); \(\lambda\): Ricci-flow warp rate; \(\kappa_0,\theta,\bar E\): leakage constant, temperature, energy bound). Worked crypto-trading example: \(c_\Sigma/\rho\approx 10^4\), far above the \(O(1)\)–\(O(100)\) range typical of transaction-cost readings of \(\kappa\).

### 2.4 Rate-constrained HJB

The first draft mixed a next actuator value with an actuator derivative.
The consistent continuous-time augmentation uses state \((X,u)\) and
rate \(w=\dot u\):
\[
\dot X=f(X,u),\qquad
\dot u=w,\qquad
w\in\mathcal W(u),
\]
\[
\mathcal W(u)=
\begin{cases}
[0,u_{\max}],&u=0,\\
[-u_{\max},u_{\max}],&0<u<1,\\
[-u_{\max},0],&u=1.
\end{cases}
\]
With discount \(\beta=\rho/2\), its HJB is
\[
\beta V(X,u)=E(X)+\kappa u^2+\nabla_XV^\top f(X,u)
+\min_{w\in\mathcal W(u)}V_u\,w.
\]
Thus the instantaneous rate is the tangent-cone bang--bang solution
\(w^*=\arg\min_{w\in\mathcal W(u)}V_u w\), not a clipped static
actuator formula.

Equivalently, a discrete controller may choose the next actuator value
\[
v\in\mathcal U_{\Delta t}(u)
=\{v\in[0,1]:|v-u|\le u_{\max}\Delta t\}
\]
through the Bellman step
\[
V(X,u)=\min_{v\in\mathcal U_{\Delta t}(u)}
\left\{\Delta t\,[E(X)+\kappa v^2]
+e^{-\beta\Delta t}
V\!\left(X+\Delta t\,f(X,v),v\right)\right\}.
\]
This generally requires a one-dimensional minimization. The earlier
projected stationary formula is withdrawn.

### 2.5 \(E\) as an approximate value function

For the historical **static-actuator** stress-regime HJB (no slew
state), under the descent condition at \(u\equiv1\) and
\(\kappa\le c_\Sigma/\rho\),
\[
V_0(X)=\frac{2}{\rho}\Bigl(E(X)+\frac{c_\Sigma}{\rho}\Bigr)
\]
is a viscosity supersolution of the HJB equation in the stress regime \(E\ge c_\Sigma/\rho\). (Proof: at \(u=1\), \(E+\kappa+\tfrac2\rho\dot E\le\kappa+\tfrac{2c_\Sigma}\rho-E\); comparing to \(\tfrac\rho2 V_0=E+c_\Sigma/\rho\) and using \(E\ge c_\Sigma/\rho\ge\kappa\) closes the inequality.)

Static policy iteration from \(V^{(0)}=V_0\) solves
\((\beta-\mathcal L_\pi)V^{(n)}=E+\kappa u_\pi^2\) for fixed \(u_\pi\)
and improves by clipping the stationary actuator to \([0,1]\). With a
slew constraint, this update is **not** valid: solve the augmented
\((X,u)\) PDE and improve \(w=\dot u\), or use the discrete Bellman step
in \S2.4.

### 2.6 What was later found wrong with Version 1

Under this equation, when \(\langle F_{\mathrm{base}},g_X\rangle=0\), the entire control term vanishes and the system moves by \(F_{\mathrm{base}}\) alone — no restoring force at all, contradicting the locked ODE's own global-existence proof, which needs \(-g_X\) active independent of any control decision. This is a structural divergence, not a calibration issue, diagnosed in Part III.

---

## Part III — Version 2: Canonical Dynamic Control Theory (the rebuild)

### 3.1 The divergence

Version 1 (\S 2.1) silently dropped the locked ODE's always-on \(-g_X\) term. Any calibration fix on top of \S 2.1 still inherits this: the activation condition depends only on whether \(F_{\mathrm{base}}\) alone points destabilising, not on whether the full system — including its own restoring geometry — is actually at risk. Version 1 is retired here, not patched.

### 3.2 Rebuild, first principles

Every object gets exactly one meaning: \(F_{\mathrm{base}}\) never redesigned; \(g_X\) never replaced; no new correction direction.

\[
\alpha(X)=\frac{\langle F_{\mathrm{base}}-g_X,\,g_X\rangle}{\|g_X\|^2+\varepsilon}.
\]
\(\alpha\) is purely geometric: state, metric, energy, nominal dynamics — no optimisation variable. \(\alpha<0\): residual already assists. \(\alpha\approx0\): the passive \(-g_X\) alone suffices. \(\alpha>0\): residual opposes restoring.

**Historical Theorem 2.1 (source numbering; uniqueness as first stated).**
Under Plant Invariance, Geometric Uniqueness, and Control Independence,
the source draft claimed that the only admissible first-order feedback
controller is
\[
\dot X = F_{\mathrm{base}} - g_X - \Gamma\alpha\, g_X.
\]
(This uniqueness claim is narrowed in \S3.6/P8 below — infinitely many gain fields on \(g_X\) are admissible; the equation above is a distinguished member, not the only one.)

### 3.3 Optimal control problem

\[
L(X,\Gamma)=E(X)+\kappa\Gamma^2,\qquad J(\Gamma)=\int_0^\infty e^{-\beta t}L\,dt,\qquad \Gamma^*=\arg\min_\Gamma J.
\]
Principle of Minimal Intervention: among controllers that preserve stable evolution, prefer minimum cumulative effort.

Discounted HJB:
\[
\beta V=\min_\Gamma\bigl[E+\kappa\Gamma^2+\nabla V^\top(F_{\mathrm{base}}-g_X-\Gamma\alpha g_X)\bigr].
\]
Strictly convex in \(\Gamma\) (\(\partial^2H/\partial\Gamma^2=2\kappa>0\)):
\[
\Gamma_u=\frac{\alpha\,\nabla V^\top g_X}{2\kappa},\qquad
\Gamma^*=\mathrm{clip}(\Gamma_u,\,0,\,\Gamma_{\max}).
\]
Four regions: I (\(\Gamma^*=0\), passive sufficient), II (\(0<\Gamma^*<\Gamma_{\max}\)), III (\(\Gamma^*=\Gamma_{\max}\), max authority), IV (\(\Gamma^*=\Gamma_{\max}\), \(\dot E>0\): authority loss).

**Structure.** \(F_{\mathrm{total}}=F_{\mathrm{base}}+F_g+F_c\), \(F_g=-g_X\) (permanent), \(F_c=-\Gamma\alpha g_X\) (adaptive, always a scalar multiple of \(g_X\): Directional Invariance). Effective gain \(K_{\mathrm{eff}}=1+\Gamma\alpha\).

### 3.4 The Dormant Controller Theorem

**Statement.** If \(\dot X=F_{\mathrm{base}}-g_X-u\,P_{g_X}(F_{\mathrm{base}}-g_X)\) and \(\dot E<0\) under \(F_{\mathrm{base}}-g_X\) alone, then \(u^*=0\).

The proof requires \(\nabla V^\top g_X\ge 0\) — **Assumption A8**. This is not automatic for arbitrary nonlinear \(F_{\mathrm{base}}\).

**A8, sensitivity form.** \(Y(t)=\partial\gamma_X(t,s)/\partial s|_{s=0}\) solves \(\dot Y=A(t)Y\), \(Y(0)=g_X(X_0)/\|g_X(X_0)\|\), \(A(t)\) the closed-loop Jacobian along the unperturbed trajectory.

**Theorem A8.1 (isotropic).** If \(A(t)=c(t)I\) along the trajectory, \(Y(t)\) stays exactly parallel to \(g_X(X_0)\), so \(\langle g_X(t),Y(t)\rangle\) never changes sign. Proved directly: \(\dot Y=c(t)IY\Rightarrow Y(t)=v\exp\int c\,dt\), \(v=Y(0)\).

**Anisotropic case.** No general proof. Two stress tests on a genuinely misaligned system (\(G=\mathrm{diag}(1,4)\), \(F_{\mathrm{base}}\) Euclidean-radial, \(\cos\theta=0.857\) misalignment) found zero violations: a converged grid HJB (\(\nabla V^\top g_X\ge0\) at every grid point) and a direct empirical sensitivity integration (500 steps, min value 8.25, no sign flip). Honest status at the time: proved in the isotropic case, unviolated on two stress tests, **open in general**. (Part V of this paper shows the general case is in fact false, and why the fix is a different permission variable rather than a stronger stress test.)

### 3.5 The adversarial radial test — historical comparator corrected

Let \(F_{\mathrm{base}}(X)=0.5X\|X\|\), \(g_X=2X\),
\(E=\|X\|^2\), and \(r=\|X\|\). The original radial calculation solved
the **spring-free Version 1** actuator, not the rebuilt Version 2 law.
For that retired comparator, radial symmetry gives
\[
V(r)=\frac{2(\kappa+r^2)}{\rho},\qquad
u(r)=1\quad\text{for}\quad
r\ge r_{\mathrm{sat}}=(\kappa\rho)^{1/3},
\]
and near the origin
\[
V(r)\to\frac2\rho r^2,\qquad
u(r)=\frac{r^3}{\kappa\rho}\to0,\qquad
\dot E=r^3-\frac{r^6}{\kappa\rho}\to0.
\]
With \(\rho=0.5,\kappa=0.3\), \(r_{\mathrm{sat}}=0.531\).
Full Version-1 authority cancels the radial climb and gives
\(\dot E=0\); it does not restore the state.

For the rebuilt spring-on law the residual is instead
\[
\alpha
=\frac{\langle F_{\mathrm{base}}-g_X,g_X\rangle}{\|g_X\|^2}
=\frac{r-4}{4},
\]
and
\[
\dot E=(r-4)(1-\Gamma)r^2.
\]
Therefore the rebuilt controller must be dormant for \(0<r<4\), where
the spring already gives strict descent. For \(r>4\), increasing
\(\Gamma\) attenuates the climb and \(\Gamma=1\) caps it at zero.
This corrected split is the reason Part VI distinguishes cancelling a
climb from restoring a well.

### 3.6 Classification, not uniqueness (P8)

\[
\mathcal G=\{-\phi(X)g_X:\phi\in C(M)\}.
\]
**Historical Theorem 6.4.1 (source numbering; classification).**
\(\mathcal G\) is exactly the class of first-order controllers that
preserve the restoring direction — no more, no less. The rebuilt
controller \(\phi=\Gamma\alpha\) is a distinguished member (historical
Corollary 6.4.1), not the only one. Geometric optimality of
\(\phi=\Gamma\alpha\) within \(\mathcal G\) was left as historical
**Conjecture 6.4.1**, not a theorem; Part VIII resolves and splits it.

**Why alignment is required.** \(\phi=\phi(E)\) cannot distinguish two states of equal energy where one is returning and the other is leaving; that needs a projection. \(\alpha=\langle R,g_X\rangle/\|g_X\|^2\) is the unique orthogonal projection of \(R=F_{\mathrm{base}}-g_X\) onto \(g_X\).

**Why a separate gain is required.** Alignment answers *whether*; gain answers *how much*. \(\phi=\Gamma\alpha\) is the simplest decomposition making need and strength independently adjustable — a design choice, not a forced theorem.

**Modularity.** Swapping the optimiser that computes \(\Gamma\) (HJB, MPC, RL, a scheduler) never changes \(g_X\), \(E\), or \(\alpha\). Geometry and optimisation are separable layers.

### 3.7 Controlled Evolution Theory

**Definition.** Trajectory \(\gamma=\{X(t;\Gamma):t\ge0\}\) under
\(\dot X=F_{\mathrm{base}}-g_X-\Gamma\alpha g_X\). Every admissible
\(\Gamma\) gives exactly one trajectory (historical source Theorem 7.1)
— no branching for fixed \(\Gamma\).

\[
U=\{\Gamma:0\le\Gamma\le\Gamma_{\max}\},\qquad
R(X_0)=\{X(T;\Gamma):\Gamma\in U\},\qquad F=M\setminus R \text{ (Forbidden Set)},
\]
\[
B(X_0)=\{\gamma(\Gamma):\Gamma\in U\}\text{ (Controlled Future Bundle)},\qquad
\Omega(X_0)=\partial B(X_0)\text{ (Control Envelope)}.
\]
**Control Flexibility Index:** \(\Phi=\mathrm{Vol}(B)\). Small \(\Phi\): rigid. Large \(\Phi\): flexible. If every \(\Gamma\) gives the same trajectory, \(B=\gamma\) and the system is control rigid.

Alternative futures are alternative admissible controls, not predictions — the bundle exists before any forecasting machinery. \(\Phi\) was left defined but not operational: no measure fixed, never computed on any system. (Part VIII, \S8.4 computes it on the plant this paper actually tests.)

### 3.8 Proof ledger (P1–P20), as closed at the time

Well-posedness required \(\Gamma\) locally Lipschitz, not merely continuous. Energy identity \(\dot E=g_X^\top F_{\mathrm{base}}-(1+\Gamma\alpha)\|g_X\|^2\) was confirmed by chain rule. Passive sufficiency (P3) and activation (P4) were closed **conditional on A8**. The source ledger marked saturation, authority loss, geometry preservation, plant invariance, effective-gain uniqueness, Bellman/HJB derivations, convexity, bounded gain, disturbance bounds and robust stability closed. This paper corrects two items in that historical ledger: \S2.4 separates rate from actuator value, and \S3.3 restores the discounted term. Trajectory existence, reachability and future-bundle existence were historical source Theorems 7.1, 7.3 and 7.4. P8 is replaced by the classification statement of \S3.6.

---

## Part IV — Historical calibration rules and final disposition

These were the Version-2 source rules. They are retained as history,
not silently carried into the final controller:

| Quantity | Historical rule | Final disposition |
|---|---|---|
| Metric \(G\) | Joint calibration-window covariance \(\Sigma_0\), shrinkage-estimated; \(G=\Sigma_0^{-1}\) | Retained after rank/conditioning checks. It is a precision metric (and equals Fisher information only for the corresponding Gaussian location model). |
| \(\rho\) | Closed form \(4\sigma^2\mu_G^2M_G^{-1}(1-\gamma_{\max})\) from the source descent theorem | For final HJB deployment, estimate passive decay modes on the calibration/model window and report the fitted value. |
| \(\kappa\) | Admissibility ceiling \(\Psi^*/M^2\); never fitted | A physical welfare/intervention cost is preferred. Without one, the final implementation uses the explicitly labelled empirical median-demand convention of \S6.2 and \S9.1. |
| Kernel parameters | Derived from the calibration data's own inter-agent scale | Retained when a kernel chart is used. |
| Composite weights | Drop near-zero-variance channels before inverse-variance weighting | Retained as a data-quality rule. |

The RAPID direct-actuator HJB validation therefore uses fitted
\(\rho=0.331417\ldots\) and empirical
\(\kappa_{\mathrm{direct}}=1.251114\ldots\); neither number is presented
as a universal theorem constant.

---

## Part V — Version 3: the gated residual (this work)

### 5.1 The problem with A8 as a permission switch

Section 3.4's Dormant Controller Theorem needs \(\nabla V^\top g_X\ge0\) to guarantee \(\alpha<0\Rightarrow\Gamma^*=0\). Checking this directly on the linear dormant plant \(\dot z=Az\), \(g=2Gz\), \(Y(0)=g/\|g\|\), \(Y(t)=e^{At}Y(0)\):

**Theorem C1 (necessary and sufficient).** A8 holds for every start and every \(t\ge0\) iff
\[
H(t):=\mathrm{sym}\bigl(e^{A^\top t}Ge^{At}G\bigr)\succeq0\quad\forall t\ge0.
\]

**When it holds.** \(G\propto I\) for any \(A\) (Theorem C2); \(A(t)=c(t)I\) (Theorem A8.1, above); \(G\) and \(A\) sharing an eigenframe, including the passive case \(A=-2G\) and the original toy \(G=\mathrm{diag}(1,4)\), \(A=-cI-2G\) (Theorem C4 — this is *why* the toy from \S3.4 never flipped: it commutes with \(G\), it is not a fully misaligned test).

**When it fails.** \(\mathbf{452/500}\) random Hurwitz \(A\) with anisotropic \(G\) flip. \(\mathbf{263/500}\) misaligned \(A=L-2G\) flip. \(G\)-self-adjoint \(A=G^{-1}S\) (\(S\prec0\)) can still flip — \(e^{At}\) is similar to a positive diagonal matrix, not Euclidean-SPD. **Theorem C7:** A8 holds for *every* real \(A\) iff \(G\propto I\). The general anisotropic rotation lemma left open by Version 2 is **false**, not merely open.

**Consequence.** Sizing the extra term with signed \(\alpha\) and gating it by \(\nabla V^\top g_X\) produces two failure modes whenever A8 fails for the \(V\) in use:
- **False-on**: \(\alpha<0\) (already healing) but a misaligned \(V\) gives \(\Gamma_u>0\).
- **Missed brake**: \(\alpha>0\) (climbing) but the clip pins \(\Gamma^*=0\).

Measured on a deliberately misaligned quadratic \(V=z^\top Pz\) (\(\lambda_{\min}(PG+GP)<0\)): **96 false-on** events on the RAPID AMOC linear plant while \(\alpha<0\); on a random mixed-sign Hurwitz plant, **10 false-on and 14 missed** out of 17 need-states.

### 5.2 The fix: gate on the residual's own sign

Keep the always-on spring. Replace the permission variable. Use
\[
\alpha_+=\max(\alpha,0)
\]
in place of signed \(\alpha\) as the gate (size stays whatever HJB or design law was chosen for \(\Gamma\)):
\begin{equation}
\dot z = F_{\mathrm{base}} - g_X - \Gamma\,\alpha_+\,g_X.
\end{equation}
Idle is now \(\alpha\le 0\), an algebraic fact about \(F_{\mathrm{base}}\) and \(g_X\) at the current state — no \(\nabla V\), no A8, no value function to get wrong.

\[
\dot E = \langle g_X,F_{\mathrm{base}}\rangle - \|g_X\|^2 - \Gamma\alpha_+\|g_X\|^2,\qquad
\dot E_{\mathrm{passive}}=\alpha\|g_X\|^2.
\]

**Dormant Controller Theorem, restated without A8.** If \(\dot E<0\) under the spring alone (\(\alpha<0\)), then \(\alpha_+=0\) identically, so the extra field is zero for every \(\Gamma\in[0,\Gamma_{\max}]\) and \(\Gamma^*=0\) trivially. No assumption on \(\nabla V\) is used.

The unsigned form \(\Gamma\alpha\) (Version 2, no ReLU) changes the field on idle states whenever \(\alpha<0\) with \(\Gamma\ne0\) — that is the bug being removed, and it is measured directly below.

### 5.3 Implementation

`research/amoc-cgs/gated_cdct.py`:
```
g_X(z, G)              = 2 G z
alpha_from_residual     = <F_base - g, g> / ||g||^2   (and Edot = <F_base-g, g>)
extra_coeff(Gamma, a)   = Gamma * max(a, 0)
field(F_base, g, Gamma) = F_base - g - extra_coeff(Gamma, alpha) * g
field_old_hjb(...)      = Version 2's signed-alpha, clip(alpha * dV.g / 2kappa) form, kept for comparison
```

### 5.4 Falsification suite

`research/amoc-cgs/gated_cdct_falsify.py` → `results/gated_cdct_falsify.json`. Tests that would have killed the gate: extra field \(\ne0\) on \(\alpha\le0\); false-on; missed brake; idle-prefix path split between two \(\Gamma\)s under Euler; no split when \(\alpha>0\) and \(\|\alpha g\|\) not tiny.

| Attack | Plant | Result |
|---|---|---|
| Extra field \(\ne0\) while \(\alpha\le0\) | RAPID (2187 states), mixed-sign random plant (103 idle states) | 0 fails |
| \(\mathrm{sign}(\alpha)\ne\mathrm{sign}(\dot E_{\mathrm{passive}})\) | Same | 0 fails (identity \(\dot E=\alpha\|g\|^2\) holds) |
| Gated false-on / missed-brake | Same | 0 / 0 |
| Euler idle-prefix path split | Same | max separation \(=0\) |
| No split when \(\alpha>0\) | Mixed-sign (17/17 split), expanding \(F=3z\) (40/40), superquad \(r=6\) | Splits every time |
| Superquad interior \(r<4\) (should idle) | \(\alpha_0=-0.875\) | separation \(=0\) |
| Unsigned \(\Gamma\alpha\) (Version 2 form, no ReLU) | RAPID | **Does** change the idle field, 2187/2187 states — confirms the bug |
| Old HJB + Lyapunov \(V\) (A8 holds for that \(V\)) | RAPID, mixed-sign | 0 false-on (clip already idles when \(\alpha<0\)) |
| Old HJB + misaligned \(V\) (A8 fails for that \(V\)) | RAPID | **96 false-on** while \(\alpha<0\) |
| Old HJB + misaligned \(V\) | Mixed-sign | **10 false-on, 14 missed** out of 17 need-states |

**RAPID never needs the extra term in the frozen exact plant.** The OLS
linear plant (3-agent, 730-step calibration, no local Jacobian, no shrinkage)
has \(A=L_N-2G\) Hurwitz with
\(\lambda_{\max}(GA+A^\top G)\approx-0.0268<0\), so
\(\alpha_+\equiv0\) on all 2187 exact-plant test states:
\(\Phi=0\) here is a plant fact. Sensitivity independently gives 0/13119
sign flips; Lyapunov \(\lambda_{\min}(PG+GP)=0.026>0\). The measured
\(G\)-self-adjointness defect is
\[
\frac{\|GA-A^\top G\|_F}{\|GA\|_F}=0.033.
\]
This is not the true commutator \([A,G]=AG-GA\), and it is not a certificate.
RAPID passes by the direct C1/Lyapunov checks.

**RK4 midpoint artefact, not a law failure.** On the mixed-sign plant, RK4 idle-prefix split 15/30 times (max separation \(\approx0.0077\)): a midpoint stage can sample a nearby state with \(\alpha>0\) even while the reference node is idle. Euler, which evaluates the field only at the current state, never splits. This is a discretisation artefact of RK4, not a violation of the continuous law.

---

## Part VI — The unified law

Superseding Versions 1–3:
\begin{equation}
\boxed{\dot X = F_{\mathrm{base}} - g_X - q\,g_X},
\qquad
\widehat a=
\frac{\langle\widehat F_{\mathrm{base}}-g_X,g_X\rangle}
{\|g_X\|^2},
\qquad 0\le q\le q_{\max}.
\end{equation}

- **Spring**, \(-g_X\): always on. Present with no controller at all, as the locked ODE required and Version 1 lost.
- **Permission**, the positive part of the robust projected residual:
  \([\widehat a+d_\parallel]_+\). This replaces A8 as the gate.
- **Required size**, \(q_{\rm safe}=[\widehat a+d_\parallel+\eta]_+\).
  It is calculated before any optimizer.
- **Optional size optimization**, HJB, MPC, RL, or another method proposes
  only a scalar inside the safe interval. It cannot change geometry or lower
  the required control.
- **Futures**: \(B(X_0)=\{\gamma(q):q\in\mathcal U_{\rm safe}\}\).
  When \(q_{\rm safe}=0\), the admissible set is \(\{0\}\), so the bundle is
  one trajectory until intervention is required.
- A8 (\S5.1, C1–C7) remains true as a statement about when a *given* \(V\) is safe to size with directly; it is no longer required for the controller to idle correctly.

For the true dynamics define
\[
\alpha=\frac{\langle F_{\mathrm{base}}-g_X,g_X\rangle}
{\|g_X\|^2}.
\]
**Theorem (minimum extra for energy descent).** Among extra coefficients \(\varphi\ge 0\),
\[
\dot E=(\alpha-\varphi)\|g_X\|^2\le 0
\quad\iff\quad
\varphi\ge\alpha_+.
\]
The unique minimal such extra is \(\varphi=\alpha_+\) (i.e. \(\Gamma=1\) on need, \(0\) on idle). Any smaller \(\varphi\) leaves climb when \(\alpha>0\). This is why the gate is \(\alpha_+\). It is a descent-minimality theorem, not a claim that \(\varphi=\Gamma\alpha_+\) uniquely minimises \(J\) over all of \(\mathcal G\) (that uniqueness is false: see Part VIII, item 2).

### 6.1 Two closed-form feedback variants

Let \(\widehat F\) be the calibrated dynamics, let
\[
b=\widehat F-g_X,\qquad
\widehat a=\frac{\langle b,g_X\rangle}{\|g_X\|^2},
\]
and write the true dynamics as \(F=\widehat F+e\). Only the component of
model error parallel to \(g_X\) can change energy. Assume the one-sided bound
\[
e_\parallel:=\frac{\langle e,g_X\rangle}{\|g_X\|^2}\le d_\parallel .
\]

**Variant A — target-rate feedback**
\[
\boxed{q_T=[\,\widehat a+\eta+d_\parallel\,]_+},\qquad
\boxed{\dot X=F-g_X-q_Tg_X},\qquad \eta\ge0.
\]
It is the smallest non-negative coefficient that guarantees
\[
\dot E\le-\eta\|g_X\|^2.
\]
Proof: \(\dot E/\|g_X\|^2=\widehat a+e_\parallel-q_T\). If
\(\widehat a+\eta+d_\parallel>0\), substitute \(q_T\); otherwise
\(\widehat a+d_\parallel\le-\eta\) and \(q_T=0\). Both cases give the bound.
If \(\|g_X\|^2\ge2\mu E\) (Polyak--Łojasiewicz condition), then
\(\dot E\le-2\mu\eta E\), hence exponential convergence.

Implication: this controller may act while the plant is already healing if
the observed descent is slower than \(\eta\), or if uncertainty still permits
a climb. That is target enforcement, not false-on. Setting \(\eta=0\) recovers
minimum non-increase.

**Variant B — threat-scaled feedback**
\[
\boxed{q_S=(1+k)[\,\widehat a+d_\parallel\,]_+},\qquad
\boxed{\dot X=F-g_X-q_Sg_X},\qquad k\ge0.
\]
Let \(y=\widehat a+d_\parallel\). If \(y\le0\), then \(q_S=0\) and
\(\dot E\le0\). If \(y>0\),
\[
\dot E\le-k\,y\,\|g_X\|^2<0\qquad(k>0).
\]
With \(d_\parallel=0\), it is exactly dormant whenever
\(\widehat a\le0\). Unlike Variant A, it does not impose a fixed recovery
rate: its descent strength tends to zero as the measured threat tends to
zero. A positive uncertainty margin may activate it precautionarily.

Both are closed-form feedback laws. Neither uses RL, policy search, A8,
or a value-function sign. Actuator feasibility is explicit. For Variant
A, \(q_T\) is the required minimum: if \(q_T>q_{\max}\), apply
\(q_{\max}\), report authority loss, and withdraw the target-rate
guarantee. For Variant B, \(q_S\) is the requested threat-scaled level
but only \(q_{\rm NI}=[\widehat a+d_\parallel]_+\) is required for
non-increase. Thus \(q_S>q_{\max}\ge q_{\rm NI}\) loses the requested
scaling but retains non-increase; \(q_{\max}<q_{\rm NI}\) is true
authority loss. A rate limit is assessed against the same branch-specific
required minimum.

### 6.2 HJB-controlled version

Safety is imposed **before** HJB optimization. Define
\[
\boxed{q_{\rm safe}
=[\,\widehat a+d_\parallel(X)+\eta\,]_+}.
\]
The state-dependent admissible set is
\[
\mathcal U_{\rm safe}(X)=
\begin{cases}
\{0\}, & q_{\rm safe}=0,\\
[q_{\rm safe},q_{\max}], & 0<q_{\rm safe}\le q_{\max},\\
\varnothing, & q_{\rm safe}>q_{\max}.
\end{cases}
\]
The first line enforces exact dormancy. The second bounds HJB below by the
Lyapunov requirement and above by physical authority. The third is explicit
authority loss: no controller inside the actuator limit can meet the target.

Use direct actuator \(-qg_X\) and intervention cost \(\kappa q^2\). The
control-dependent Hamiltonian is
\[
\mathcal H_q=\kappa q^2-q\,\nabla V^\top g_X,
\qquad
q_u=\left[\frac{\nabla V^\top g_X}{2\kappa}\right]_+.
\]
The **safety-bounded HJB controller** is therefore
\[
\boxed{
q_H^*=
\begin{cases}
0, & q_{\rm safe}=0,\\
\mathrm{clip}(q_u,q_{\rm safe},q_{\max}),
& 0<q_{\rm safe}\le q_{\max},\\
q_{\max}\ \text{and authority-loss flag},
& q_{\rm safe}>q_{\max}.
\end{cases}}
\]
For \(V=(2/\rho)E\), \(q_u=\|g_X\|^2/(\kappa\rho)\). The controller is
closed form and uses no RL. It minimizes the quadratic Hamiltonian only
inside the already-safe feasible set, so cost optimization cannot trade away
the Lyapunov constraint.

\(\rho\) comes from the fitted passive decay modes. \(\kappa\) remains an
intervention price, not a uniquely identifiable plant constant. Until a
physical welfare cost is supplied, the data convention is to choose
\(\kappa\) so the median calibration state with \(q_{\rm safe}>0\) has
\(q_u=q_{\rm safe}\). States below that median sit on the safety lower bound;
states above it may receive additional cost-optimal control up to
\(q_{\max}\).

The earlier fractional actuator \(q=\Gamma r\), \(\Gamma_{\max}=1\), is kept
only as a diagnosed comparator. It obeys \(q\le r<r+\eta=q_{\rm safe}\) on
need states, so it cannot guarantee strict descent. It is not the final HJB
controller.

### 6.3 Optimizer hook (HJB, MPC, RL, and related methods)

The hook is **after** geometry, uncertainty, and safety have constructed the
admissible control set, and **before** the scalar control is applied:
\[
X
\longrightarrow (E,g_X,\widehat a,d_\parallel)
\longrightarrow q_{\rm safe}
\longrightarrow \mathcal U_{\rm safe}(X)
\longrightarrow \boxed{\text{optimizer proposal}}
\longrightarrow q^*
\longrightarrow \dot X .
\]
The optimizer is not allowed to modify \(F_{\rm base}\), \(E\), \(g_X\),
\(\widehat a\), \(d_\parallel\), \(q_{\rm safe}\), or \(q_{\max}\). It only
proposes a scalar \(\widetilde q\). The common interface is
\[
\widetilde q=\pi(o),\qquad
o=(X,E,\widehat a,d_\parallel,q_{\rm safe},q_{t-1},w),
\]
where \(w\) denotes optional domain observations. Final control is
\[
\boxed{q^*=\Pi_{\mathcal U_{\rm safe}(X)}(\widetilde q)}.
\]
For the interval case this projection is simply
\[
q^*=\mathrm{clip}(\widetilde q,q_{\rm safe},q_{\max}).
\]
When \(q_{\rm safe}=0\), \(\mathcal U_{\rm safe}=\{0\}\), so every proposal
maps to zero and exact dormancy is preserved. When
\(q_{\rm safe}>q_{\max}\), the set is empty: apply \(q_{\max}\), report
authority loss, and do not attribute a safety guarantee to the optimizer.

**Safety-preserving substitution theorem.** Suppose
\(e_\parallel\le d_\parallel(X)\) and
\(\mathcal U_{\rm safe}(X)\ne\varnothing\). Then for every proposal map
\(\pi\), deterministic or stochastic,
\[
q^*=\Pi_{\mathcal U_{\rm safe}}(\pi(o))
\quad\Longrightarrow\quad
\dot E\le-\eta\|g_X\|^2.
\]
Proof: projection gives \(q^*\ge q_{\rm safe}\); the proof of Variant A
then applies. No property of \(\pi\) is used. Thus optimizer substitution
cannot invalidate the certificate; only an invalid uncertainty bound, an
empty authority set, or an implementation error can.

The same hook accepts:

| Proposal method | Proposal \(\widetilde q\) |
|---|---|
| Closed-form minimum | \(q_{\rm safe}\) |
| HJB | \([\nabla V^\top g_X/(2\kappa)]_+\) |
| MPC | First action of the finite-horizon optimum |
| RL / actor--critic | Scalar actor output |
| Adaptive dynamic programming | Current value-gradient policy |
| PID / gain scheduler | Rule-based scalar feedback |
| Human or regulatory policy | Prescribed intervention level |

For a bounded RL action \(a_\pi\in[0,1]\), projection can be avoided by
parameterizing the safe action directly:
\[
\boxed{
q_\pi=
\begin{cases}
0,&q_{\rm safe}=0,\\
q_{\rm safe}+a_\pi(q_{\max}-q_{\rm safe}),
&0<q_{\rm safe}\le q_{\max}.
\end{cases}}
\]
Exploration noise is applied to \(a_\pi\) **before** this map. Consequently
even exploratory actions stay inside the feasible interval. A suitable
performance objective is
\[
\ell_t=E(X_{t+1})+\kappa q_t^2+\ell_{\rm task}(X_{t+1});
\]
it chooses efficiency within the safe set and supplies no safety claim.

With a physical rate limit, use
\[
\mathcal R_t=
[\max(0,q_{t-1}-r_{\max}\Delta t),\
 \min(q_{\max},q_{t-1}+r_{\max}\Delta t)],
\]
\[
\mathcal U_{\rm deploy}(X_t)=\mathcal U_{\rm safe}(X_t)
\cap\mathcal R_t.
\]
If this set is nonempty, the optimizer projects into it. If it is empty,
projection is undefined; the actual emergency command is
\[
\boxed{q_t^{\rm emergency}
=\mathrm{clip}(q_{\rm safe},\inf\mathcal R_t,\sup\mathcal R_t)}.
\]
When \(q_{\rm safe}>\sup\mathcal R_t\), this applies the greatest
reachable safety-directed control and reports **rate-authority loss**;
the target-rate certificate is unavailable for that transition. When
\(q_{\rm safe}=0<\inf\mathcal R_t\), it applies the smallest reachable
control and reports **release lag**; exact dormancy is unavailable until
the actuator reaches zero. Because this command lies outside the defined
safe/dormant feasible set, do not claim the combined certificate for
that transition (a separate energy-inequality check may still pass).
If \(q_{\rm safe}>q_{\max}\), apply \(q_{\max}\) and report ordinary
authority loss before the rate check.

Every deployment must log
\[
(\widetilde q,q^*,q_t^{\rm emergency},q_{\rm safe},q_{\max},
d_\parallel,\text{coverage},\text{authority loss},
\text{rate-authority loss},\text{release lag}).
\]
This distinguishes optimizer behaviour from safety-layer intervention and
prevents an RL, MPC, or HJB result from being credited with guarantees
actually supplied by the bound.

**Two charts of the same geometry.** If \(F_{\mathrm{base}}\) is a task to keep (an optimiser step) rather than a physical drift to kill, drop the spring. That chart, and the Y\* gain catalogue on it, is specified in Part VII. It is the correct chart for training and the wrong one for a physical well, because "controller off" then means no damping at all rather than "spring holds."

**Second-order reading** (markets, AMTTP):
\(M\ddot X=-\nabla\Phi(X)-\gamma(t)\dot X+\xi(t)\),
\(\|\xi\|\le B\). Spring \(-\nabla\Phi\); damper
\(-\gamma\dot X\); adversary \(\xi\). With zero damping, finite well
depth and a suitable persistent adversarial forcing (or nonzero kinetic
input), some \(B>0\) permits finite-time escape; bounded forcing does
**not** force escape from every potential and initial state. Where
\(\|\dot X\|>0\),
\(\gamma\ge\gamma^*=B/\|\dot X\|+\delta\) gives
\(\dot V\le-\delta\|\dot X\|^2\) under the stated energy model. Oracle
attacks replace \(B\) by \(B+C\) if
\(\|\nabla\delta\Phi\|\le C\). This is the same spring/damper split as
the unified law, written on velocity instead of on \(g_X\) directly.

---

## Part VII — The Y\* family (training chart)

This part is the second specification, written to the same standard as
Section 6. It shares \(E\) and \(g_X=\nabla E\) with the physical law. It
does **not** share the spring, the residual \(\alpha\), the conformal
margin \(d_\parallel\), or the safety set \(\mathcal U_{\mathrm{safe}}\).
Mixing the two laws is a chart error.

**Canonical core implementation:**
`run_ystar_family_colab.py` \(\to\) `run_ystar_vector_colab.py` \(\to\)
`run_ystar_vector_handover_colab.py`. The spring-on comparator is
`run_ystar_geometry_cdct_colab.py`; registered descendants are specified
in \S7.9.

Two forks exist and are **not** this specification:
`ystar_family.py` (SGD plant, energy growth gate, a different ext7
formula), plus `ystar_rcfix.py` and `_ystar_pkg_new/` (global
\((1-\gamma)\) gate; retired).
Pub-bench names `hadaptive` and `hrobust` wire to
`YStarVectorHandover`. Composites (`production`, `implicit`,
`secant_production`) wrap Hadaptive; they are not extra gain laws.

### 7.1 Which chart to use

| Setting | Chart | Reason |
|---|---|---|
| Training (Y\* optimiser) | Drop the spring; alignment-gated brake | The useful step is the preconditioned force \(F\) of \S7.2. A permanent \(-g_X\) brakes that step. Measured: `geo_cdct` did not beat the spring-free baseline. |
| Physical / canonical well (AMOC, climate mean) | Full unified law, spring on (Part VI) | Controller off must still mean the well holds. Control-only with \(u=1\) on the superquadratic test (\S3.5) freezes the radius — cancelling climb is not restoring. |
| Markets / AMTTP | Second-order chart, \(\gamma\ge\gamma^*\) | Same spring/damper split; \(\gamma\) discretises to approve/review/escrow/block. |

### 7.2 Plant, geometry, residual

The training plant is **not** raw SGD. Let \(g=\nabla L\). The canonical
force is an Adam-like preconditioned momentum, active-mean-normalised per
parameter block:
\[
\hat m_t=\frac{m_t}{1-\beta_1^t},\qquad
\hat v_t=\frac{v_t}{1-\beta_2^t},\qquad
M_i=\frac{1}{\sqrt{\hat v_i}+\varepsilon},
\]
\[
\bar M_b=
\frac{\sum_{i\in b}M_i|\hat m_i|}
     {\sum_{i\in b}|\hat m_i|},
\qquad
M_i\leftarrow M_i/\bar M_b\quad(i\in b),
\qquad
F=-M\odot\hat m.
\]
If the block has zero momentum weight, \(\bar M_b\) falls back to the
arithmetic mean of \(M|_b\). Thus the relative coordinate conditioning
is retained while the active, momentum-weighted mean metric is one.
No Adam wrapper is used. There is no global \((1-u)\) on the step.

Energy and restoring direction are the Part I objects on a lagged chart
\(z=X-\mu_r\). The rolling state
\((\mu_r,\mathrm{var}_r)\) is initialized on the first write and updated
after every write, including calibration, but always **after** the
control decision for that write. A separate shrinkage-stabilised
calibration diagonal sets \(\theta,\bar E,\rho,\kappa\), and the unified
chart stiffness; it is not the post-calibration rolling energy metric.
\[
E=z^\top (z/\lambda),\qquad g_X=2z/\lambda,
\qquad
\lambda_i=\max\!\left((\mathrm{var}_r)_i,\,
10^{-3}\max_j(\mathrm{var}_r)_j+10^{-12}\right).
\]
The residual on this chart is the alignment of the **preconditioned**
step with the collapse direction,
\[
\beta=\frac{\langle F,g_X\rangle}{\|g_X\|^2},\qquad
\beta_+=\max(\beta,0).
\]
This is not the physical residual
\(\alpha=\langle F-g_X,g_X\rangle/\|g_X\|^2\). There is no always-on
\(-g_X\). Version 1 is recovered when the brake is a single scalar \(u\)
and \(F_{\mathrm{base}}=F\).

Calibration uses the first \(\min(5,\mathrm{cal\_steps})\) samples for
\(\mu_0\), a shrinkage-floored diagonal variance for the initial chart,
and
\[
\theta=\max(\operatorname{median}E,1),\qquad
\bar E=\max(Q_{0.95}(E),\theta).
\]
The canonical Colab chain has no later quantile refresh. These are
implementation scales, not plant identifications. The online energy
uses the lagged rolling chart \((\mu_r,\mathrm{var}_r)\), not the frozen
calibration chart.

Reference core defaults are `cal_steps=16`,
\((\beta_1,\beta_2)=(0.9,0.999)\), rolling
\(\rho_{\mathrm{roll}}=0.99\),
\(\beta_{\mathrm u}=0.08\), \(m=0.1\), \(\xi_0=1\),
\(u_{\max}=1\), and \(c_{\mathrm{safety}}=0.9\). Constructor fields
`warm_scale`, `warm_ramp`, `recal_start`, `recal_win`, `theta_u`,
`theta_q`, `rel_dead`, `rel_scale`, and `edot_rho` remain for lineage
compatibility but are inert in the canonical `step()` path.

### 7.3 The single actuator

Every named Y\* controller, scalar or vector, uses one intervention:
\begin{equation}
\boxed{
F_{\mathrm{eff}}
= F - u\,\frac{\langle F,g_X\rangle_+}{\|g_X\|^2}\,g_X,
\qquad 0\le u\le 1.
}
\end{equation}
(The unit-direction form \(F-b[\langle F,\hat g\rangle]_+\hat g\) is the
same map.) Motion away from collapse is untouched. Motion into collapse
is scaled by \(1-u\). There is no global \((1-u)F\) gate.

The parameter update is
\[
\delta = \ell_{\mathrm{eff}}\odot F_{\mathrm{eff}},
\]
where \(\ell_{\mathrm{eff}}\) is the (possibly C\*-capped) learning-rate
vector, not a second geometric gain.

**Theorem (orthogonal invariance).** For every finite \(u\) and
\(\|g_X\|>0\),
\[
P_\perp F_{\mathrm{eff}}=P_\perp F.
\]
Proof: \(F_{\mathrm{eff}}-F\) is a scalar multiple of \(g_X\). The codes
report this as `orthogonal_error` (machine epsilon on the family benches).

**Energy identity.** \(\langle g_X,F_{\mathrm{eff}}\rangle
=\langle g_X,F\rangle-u\langle F,g_X\rangle_+\).
If \(\langle F,g_X\rangle\le 0\), the extra field is zero. If
\(\langle F,g_X\rangle>0\), then
\(\langle g_X,F_{\mathrm{eff}}\rangle=(1-u)\langle g_X,F\rangle\).
This is a projection identity, not a well-holding certificate.

### 7.4 Permission and rate limit

Canonical permission is the **alignment gate**, not an energy-growth
gate: \(u=0\) whenever \(\langle F,g_X\rangle\le 0\). That is the
training-chart analogue of \(\alpha_+\). It is **not** A8.

The applied \(u\) is slew-limited,
\[
u\leftarrow\mathrm{clip}\bigl(u+\mathrm{clip}(u^\star-u,-u_{\max},u_{\max}),0,1\bigr),
\]
except `hstate7` and `hadaptive`, which clip instantly to \([0,1]\).
The reference default is \(u_{\max}=1\), so the scalar/vector limit is
also effectively instantaneous unless a smaller value is configured.

An energy-growth gate \(\psi(\dot E)\) exists only on the standalone
fork `ystar_family.py`. It is **not** part of the Colab chain and is
not used below.

### 7.5 Scalar gain catalogue

Let \(\theta>0\) be the calibrated energy scale and \(M=\|g_X\|\).
Targets below are \(u^\star\) before the slew limit of \S7.4. All
targets are zeroed unless \(\langle F,g_X\rangle>0\); ext7 additionally
requires a stressed idle trial.

**E (baseline)**
\[
u_E^\star=\frac{E}{E+\theta}.
\]
Saturating Lyapunov gain. \(u_E^\star\to 0\) as \(E\to 0\);
\(u_E^\star\to 1\) as \(E\to\infty\).

**Yunified**
\[
A_t=\frac{M}{\sqrt{E}},\qquad
\kappa_n=\tanh\Bigl(\beta_{\mathrm{u}}\frac{\lambda_{\max}}{A_t^2}\Bigr),
\qquad
E_u=E(1+\kappa_n),\qquad
u_U^\star=\frac{E_u}{E_u+\theta}.
\]
\(\lambda_{\max}=2\max_i(G_{ii})\) is the calibrated chart-curvature
scale, not the online C\* estimate. High chart curvature relative to the
energy-normalised force inflates \(E\) and therefore the gain. This is
gain scheduling, not a new direction.

**Yrobust**
\[
q=E+m M,\qquad
u_R^\star=\frac{q}{q+\theta}.
\]
One-sided pad from \(\|g_X\|\). The constant \(m\) is an implementation
margin, not a conformal \(d_\parallel(X)\).

**adversarial.** Same \(u_R^\star\), and the force used in the actuator is
replaced by \(F\leftarrow F+m\hat g\) before the projection. This is a
worst-case probe along the collapse direction, not a min-max theorem for
arbitrary \(e\).

**friction.** Compute unified \(u_U^\star\), then strengthen only the
brake coefficient
\[
u=\min\bigl(1,\,\xi_0(1+u_U^\star)u_U^\star\bigr).
\]
The orthogonal channel is still untouched.

**ext7 (canonical Colab).** This is **not** the bounded
\(c=\cos_+ E/\theta\) map of `ystar_family.py`. Canonical ext7 is an
HJB size, idle unless a no-control trial looks catastrophic:
\[
\cos_+=\frac{\langle F,g_X\rangle_+}{\|F\|\,\|g_X\|},\qquad
u^\star=\frac{V_{\mathrm{slope}}\cos_+}{2\kappa},
\qquad V_{\mathrm{slope}}=2/\rho.
\]
\(\rho\) and \(\kappa\) are the Ext VII calibration constants
\[
\rho=\frac{2\kappa_0^2}{\theta+\bar E},\qquad
c_\Sigma=\frac{2L_J^2\|G\|M_F^2}{\rho_{\min}},\qquad
\kappa=\mathrm{clip}\!\left(\frac{c_\Sigma}{\rho},10^{-6},1\right),
\]
where \(M_F\) is the maximum calibration force norm and
\(\rho_{\min}=\min_iG_{ii}\). The trial flags stress if the idle step is
non-finite, leaves \(|X_i|\le10^4\), has
\(\|\delta\|>\|X\|+1\), or sends \(E\) above
\(10\max(E,\theta)\). If the trial is quiet, \(u^\star=0\).
Scalar ext7 trials the C\*-capped idle write. Vector `vext7` deliberately
trials the **uncapped requested-LR** write blockwise, so C\* cannot hide
the stress that ext7 is meant to detect.

These are **schedules on one actuator**. They are not six theories, and
none of them is uniquely \(J\)-minimal over \(\mathcal G\).

### 7.6 Online scalar controller

At each step after calibration:

1. Form the adaptive force \(F\) of \S7.2 from \(\nabla L\).
2. Update/probe block curvature and form \(\ell_{\mathrm{eff}}\) by C\*
   before computing ext7's trial. The cap is
   \(\ell_b=\min(\ell,2c_{\mathrm{safety}}/\lambda_b)\) from a
   finite-difference probe of \(M_b^{1/2}H_{bb}M_b^{1/2}\).
3. Evaluate lagged geometry \((E,g_X)\). If
   \(\|g_X\|^2\le10^{-18}\) (per block on the vector chart), the
   projection routine returns \(F\) unchanged; C\* and logging still run.
4. Compute \(u^\star\) from \S7.5; apply the alignment gate and slew
   limit (\S7.4). For `friction`, replace \(u\) by
   \(\min(1,\xi_0(1+u)u)\) in the actuator only.
5. Apply \(F_{\mathrm{eff}}\) and \(\delta=\ell_{\mathrm{eff}}\odot F_{\mathrm{eff}}\).
6. Log \(u\), alignment, \(E\), orthogonal error, and whether C\* is
   still capping.
7. Then roll \((\mu_r,\mathrm{var}_r)\).

Until calibration finishes, do not score the trajectory as a Y\*
controlled path. On handover, that window is C\*-capped raw \(F\) with
\(u=0\).

### 7.7 Vector / block form

Let \(\{B\}\) be the parameter tensors. Each block has its own energy
\(E_b\), direction \(g_b\), and brake \(u_b\in[0,1]\):
\begin{equation}
\boxed{
F_{\mathrm{eff},b}
= F_b-u_b\,\frac{\langle F_b,g_b\rangle_+}{\|g_b\|^2}\,g_b.
}
\end{equation}
Modes: `vE`, `vunified`, `vrobust`, `vadversarial`, `vfriction`, `vext7`.
The orthogonal invariant holds **inside each block**. Cross-block
coupling is only through the shared task loss, not through a global
\((1-u)\) gate.

**C\* lifetime.** A blockwise curvature cap
\(\ell_b=\min(\ell,2c_{\mathrm{safety}}/\lambda_b)\) may reduce the
learning rate from a finite-difference probe of the unbraked plant.
On the **scalar and vector Colab** charts this cap stays on after
calibration. On the **handover** chart (`h*`, including Hadaptive)
C\* is **startup-only**: after calibration it neither probes nor caps,
and the directional controller is the plant. In the continuous core,
the first pass probes every missing block. Thereafter one block rotates
per write until step 50 and every tenth write by default; the cap uses a
smoothed estimate and high-water mark
\(\lambda_{\mathrm{hi}}\leftarrow
\max(0.98\lambda_{\mathrm{hi}},\lambda_{\mathrm{probe}})\).
Secant \(\|\Delta g\|/\|\Delta X\|\) is retired (it measured the brake).
Trial-step / future-loss alarms used by some `h*` modes are **not**
part of the trial-free pair `hstate7` and `hadaptive`.

Handover modes are `hE`, `hunified`, `hrobust`, `hadversarial`,
`hfriction`, `hext7`, `hstate7`, and `hadaptive`; they map to the
corresponding vector target after startup C\*.

Under the reference defaults, pub-bench `hrobust` and `hstate7` are
numerically the same map. `hrobust` still computes an unused trial
diagnostic; `hstate7` bypasses that work explicitly.

**hstate7.** Current robust collapse state
\(q_b=E_b+m\|g_b\|\) with
\(u_b=q_b/(q_b+\theta_b)\) on \(\langle F_b,g_b\rangle>0\), else \(0\).
No trial, no Hessian prediction. Alignment is not multiplied into \(u_b\)
a second time: the actuator already scales by \(\langle F_b,g_b\rangle_+\).

### 7.8 Hadaptive (the dormancy fix)

A frozen calibration \(\theta_b\) is an absolute level set taken while
parameters are nearly stationary. Ordinary travel then keeps every block
above \(\theta_b\), so \(u_b\) never returns to zero. That is a measured
dormancy defect, not a missing gain.

Hadaptive keeps the robust state \(q_b=E_b+m\|g_b\|\) and replaces the
frozen level by a running dormant scale:
\begin{equation}
\boxed{
\theta_{\mathrm{run},b}=\kappa_\theta\,\mathrm{scale}_b,
\qquad
r_b=\frac{q_b}{\theta_{\mathrm{run},b}},
\qquad
u_b=
\begin{cases}
\mathrm{clip}\bigl((r_b-1)/(r_b+1),0,1\bigr),
& \langle F_b,g_b\rangle>0,\\
0, & \text{otherwise.}
\end{cases}
}
\end{equation}
\(\mathrm{scale}_b\) is updated **only while the block is dormant**
(\(u_b=0\) and \(q_b\) finite), with separate up/down rates
\(\rho_\uparrow,\rho_\downarrow\) (defaults \(0.98,0.9\)). A live
excursion cannot raise the threshold that is supposed to catch it
(anti-windup).

**Proposition (Hadaptive idle).** If \(\langle F_b,g_b\rangle\le 0\),
then \(u_b=0\). If \(q_b\le\theta_{\mathrm{run},b}\), then \(r_b\le 1\)
and \(u_b=0\). No property of a value function is used.

This is the training-chart member that actually idles. It is the one to
enter in any bake-off that needs dormancy. Default \(\kappa_\theta=2\);
\(\kappa_\theta<1\) breaks the anti-windup (the threshold sits below the
dormant scale it is meant to track). It is **not** a Section 6
certificate: there is no \(\mathcal U_{\mathrm{safe}}\) and no
\(\dot E\le-\eta\|g_X\|^2\) claim for a physical well.

### 7.9 Registered descendants and curvature composites

These implementations retain the actuator in \S7.3 and, unless stated
otherwise, the Hadaptive target in \S7.8. They modify the adaptive plant
or the curvature guard; they are **not extra gain theories**.

**Geometry family.** Let \(q_b=E_b+m\|g_b\|\) and let
\(\mathrm{scale}_b\) update only while the block is dormant. A block
fires only under positive alignment and a threshold excursion,
\[
\mathrm{fire}_b=
1_{\{\langle F_b,g_b\rangle>0\}}\,
1_{\{q_b>\kappa_\theta\mathrm{scale}_b\}},
\qquad
u_b=\mathrm{fire}_b\,
\mathrm{clip}\!\left(\frac{r_b-1}{r_b+1},0,1\right),
\quad
r_b=\frac{q_b}{\kappa_\theta\mathrm{scale}_b},
\]
These variants use startup-only C\* and treat growth as a diagnostic,
not permission:

- `geo_base`: \(\kappa_\theta=3\), severe threshold
  \(\kappa_{\mathrm{norm}}=6\), and slow release of the calibration
  mean-normalisation exponent.
- `geo_snap`: the same excursion gate, but snaps that exponent
  to zero when calibration ends.
- `geo_hyst`: `geo_snap` with enter at \(3\,\mathrm{scale}_b\) and exit
  at \(2\,\mathrm{scale}_b\).
- `geo_guard`: `geo_snap`, but a severe excursion immediately restores
  full mean-normalisation and releases it slowly.

For clarity, the implemented equation is equivalently
\[
u_b=\begin{cases}
\mathrm{clip}((r_b-1)/(r_b+1),0,1),&
\langle F_b,g_b\rangle>0,\ q_b>\kappa_\theta\mathrm{scale}_b,\\
0,&\text{otherwise.}
\end{cases}
\]
`geo_base` is a main-table product name in the frozen registry; the
other three are appendix ablations. `geo_cdct` is the distinct
spring-on comparator, not a geometry-family product.

**Production.** Write \(\bar M_b\) for the active metric mean defined in
\S7.2 and \(\lambda_b\) for the current block curvature estimate:
\[
c_b=\frac{\ell\lambda_b}{2c_{\mathrm{safety}}},\qquad
z_b=\mathrm{clip}\!\left(
\frac{c_b-c_{\mathrm{start}}}{c_{\mathrm{full}}-c_{\mathrm{start}}},
0,1\right),\qquad
\alpha_b^\star=z_b^2(3-2z_b),
\]
\[
M_i\leftarrow M_i/\bar M_b^{\alpha_b}\quad(i\in b),\qquad
\ell_b=\min\!\left(\ell,\frac{2c_{\mathrm{safety}}}{\lambda_b}\right).
\]
The defaults are \(c_{\mathrm{start}}=0.50\),
\(c_{\mathrm{full}}=0.90\). Increasing \(\alpha_b\) applies in one step;
release toward \(\alpha_b^\star\) uses EMA factor \(0.95\).
\(\alpha_b=0\) is the raw Adam metric and \(\alpha_b=1\) is the
active-mean-normalised plant. The curvature estimate that formed the
current force guards that write; the resulting target updates the next
force. C\* remains continuous, with one rotating fresh block probe each
step after startup.

**Multi-secant production.** Accepted block secants use
\[
s_b=\Delta X_b,\quad y_b=\Delta\hat m_b,\quad
p_b=M_b^{-1/2}s_b,\quad \widetilde y_b=M_b^{1/2}y_b,
\]
\[
\lambda_{\mathrm{dir},b}
=\max\!\left(0,\frac{p_b^\top\widetilde y_b}{p_b^\top p_b}\right),\qquad
\nu_b=\frac{\|\widetilde y_b\|}{\|p_b\|}.
\]
With \(P=[p_i]\) and \(Q=[\widetilde y_i]\), four accepted,
coordinate-sketched pairs also estimate a broader top mode from
\[
\tfrac12(P^\top Q+Q^\top P)v
=\lambda(P^\top P+\varepsilon I)v.
\]
The directional estimate drives \(\alpha_b\) and the ordinary C\*
boundary. The maximum of the norm response and projected top mode is a
decaying emergency guard with a wider default margin
\(c_{\mathrm{emergency}}=2\). Secants are accepted only for positive
curvature and alignment at least \(0.02\); an exact same-batch probe
initializes every block and then rotates every 64 steps.

**Implicit (`implicit` in pub-bench).** After calibration this composite
sets \(\alpha_b=0\), builds a low-rank PSD transformed-curvature model
\[
A_b\approx U_bT_bU_b^\top,\qquad
A_b=M_b^{1/2}H_{bb}M_b^{1/2},
\]
from four accepted secants, and filters only the learned subspace. For
an eigenvalue \(\lambda\), the registered `implicit` uses the exact
linear integral
\[
\phi_1(\ell\lambda)
=\frac{1-e^{-\ell\lambda}}{\ell\lambda},
\]
while appendix method `implicit_euler` uses
\((1+\ell\lambda)^{-1}\). Flat represented modes and unmodelled
directions retain the raw adaptive gain. C\* remains only as an
emergency cap for residual curvature orthogonal to \(U_b\), and the
Hadaptive projection is applied after this filter.

`run_ystar_differential_implicit_colab.py` is an earlier, unregistered
rank-2 backward-Euler experiment using same-batch differentials every
fourth step. It is **not** the pub-bench method named `implicit`.
Neither implicit implementation has an archived full benchmark.

### 7.10 Supported claims, withdrawn claims, boundaries

**Proved from the equations**

- \(P_\perp F_{\mathrm{eff}}=P_\perp F\) for every finite \(u\).
- If \(\langle F,g_X\rangle\le 0\), the extra field is zero.
- If \(\langle F,g_X\rangle>0\), \(u=1\) cancels the projected climb;
  \(u<1\) leaves residual climb \((1-u)\langle g_X,F\rangle\).
- Hadaptive is idle whenever alignment is non-positive or
  \(q_b\le\theta_{\mathrm{run},b}\).

**Supported computationally (implementation invariants)**

- Scalar, vector, and handover codes keep `orthogonal_error` at
  floating-point noise on the family benches.
- Frozen-\(\theta\) vector modes can remain active after ordinary travel;
  Hadaptive was introduced to remove that defect.
- `geo_cdct` (always-on \(-g_X\) on this chart) did not beat the
  spring-free baseline. That is why the spring is off here and on in
  Section 6.
- A plant-raw ablation (`plant_raw`) matches an independent Adam
  implementation to four decimals on the synthetic MLP harness: the
  adaptive force of \S7.2 is the right plant.

**Computational performance (what may be said)**

The only **repo-backed** Y\* files are `pub_bench` smoke tests. Those
are wiring checks and are **not** benchmark results. The substantive
Adam / AdamW numbers below are transcript-only Colab observations on
one synthetic MLP regression (d=30, 256--256--1, 14 epochs, four
learning rates), not immutable result artifacts; they remain unverified
for publication until exported and rerun. The fixed failure rule was
non-finite loss/gradient or loss greater than ten times its initial
value.

On that task, at \(\ell\in\{0.2,0.5\}\), Adam and AdamW failed all
eight seeds while Hadaptive / hrobust completed six of eight (and all
three in the earlier 3-seed run). A six-of-eight result has Wilson 90%
interval approximately \([0.46,0.91]\): it is majority survival, not a
no-failure guarantee. At \(\ell=0.01\), Adam had the lower median test
loss (\(\approx0.19\) vs \(\approx0.49\) for Hadaptive). A 3-seed
ablation script/output observed in the transcript attributed most of
that gap to block mean-normalisation
(\(\sim96\%\)), not directional control (\(\sim4\%\)) or startup C\*
(\(0\%\)). Production (transcript only) completed 8/8 seeds at all
four LRs (Wilson 90% lower bound \(\approx0.75\)) and did **not** close
the low-lr quality gap.

The frozen publication protocol specifies eight seeds, six learning
rates, and five neural tasks (synthetic linear/MLP, Fashion-MNIST CNN,
CIFAR ResNet-18, AG News transformer), plus peer, ablation, and tabular
suites. Those full grids, and the `implicit` / `secant_production`
studies, are **not archived**.

**Disproved or withdrawn on this chart**

- Uniqueness of any one named gain (E, unified, robust, ext7, friction)
  as the \(J\)-minimiser over \(\mathcal G\).
- Always-on spring as a training default (`geo_cdct`).
- Continuous C\* after calibration as a handover claim (handover freezes
  C\*; scalar/vector Colab keep it; secant-under-brake overestimates
  \(\lambda\)).
- Transfer of Section 6 conformal / HJB certificates to Y\*.
- Replacement of Adam / AdamW as a default trainer.
- Early scalar-mode collapse (E / unified / ext7 numerically identical
  on some pre-adaptive-plant runs) as a present comparison.
- Smoke-test or BlowUpNet `nn_gradient_results.json` numbers as Y\*
  evidence.
- `run_ystar_differential_implicit_colab.py` as the method registered
  under the name `implicit`.

**Boundaries**

- Y\* protects a useful step. It does not hold a physical well.
- Hadaptive's dormant scale is discrete, lagged, and
  implementation-defined. It is not a continuum Beale–Kato–Majda
  controller and is not a conformal \(d_\parallel(X)\).
- The adaptive metric and C\* cap are steppers, not part of the
  geometric actuator.
- Geometry, production, secant, and implicit descendants change the
  plant/guard around Hadaptive; they do not strengthen its projection
  identity into a convergence or physical-safety certificate.
- An optimiser hook in \(\mathcal U_{\mathrm{safe}}\) may propose a Y\*
  scalar. It may not replace \(q_{\mathrm{safe}}\) or drop the spring on
  a physical plant.

---



## Part VIII — Disposition of the previous open items

Script: `research/amoc-cgs/resolve_open_problems.py` → `results/resolve_open_problems.json`.

### 8.1 The self-adjointness defect is not an A8 certificate

Define the measured defect
\[
D_G(A)=GA-A^\top G.
\]
The hoped-for implication
\(\|D_G(A)\|\le c\Rightarrow H(t)\succ0\) cannot hold for any \(c\ge0\).

\(G\)-self-adjoint plants \(A=G^{-1}S\) with \(S=S^\top\prec 0\)
have \(D_G(A)=0\) exactly. They still flip: **725 / 800** random draws
had \(\lambda_{\min}(H(t))<0\) at some tested \(t\). Zero is already not
enough.

On the CDCT class \(A=L-2G\) (Hurwitz), relative
\(G\)-self-adjointness defect also fails as a separator: flips occur down to
\(7.8\times10^{-4}\); non-flips occur up to \(1.90\). RAPID's \(0.033\)
sits inside both clouds. The test remains C1
\(H(t)\succeq0\), not a scalar defect threshold.

This result does **not** dispose of the true commutator
\([A,G]=AG-GA\). Exact \([A,G]=0\) is sufficient: in an eigenbasis of
\(G\), \(A\) preserves each eigenspace; on each repeated-eigenvalue block
\(G=\lambda I\), and the A8 form is
\(\lambda^2 e^{A^\top t}e^{At}\succ0\). A useful quantitative
small-\([A,G]\) bound would require conditioning, spectral separation and a
time horizon; no such bound is proved here.

### 8.2 Historical Conjecture 6.4.1 is settled — and split

**Kept, as a theorem:** \(\varphi=\alpha_+\) is the unique *minimal* extra that achieves \(\dot E\le 0\) (Part VI). Identity checked on 400 random linear states, 0 failures.

**Withdrawn, as uniqueness of a \(J\)-minimiser over \(\mathcal G\):** if the cost is \(\kappa\varphi^2\) with \(\varphi\ge 0\) free, HJB gives \(\varphi^*=\mathrm{clip}(\nabla V^\top g_X/(2\kappa),0,\varphi_{\max})\). On the anisotropic example \(G=\mathrm{diag}(1,4)\), \(z=(1,0.2)\), energy \(V=E\), \(\kappa=0.3\): \(\alpha_+=0\) (already idle) but \(\varphi^*=10\) (clip). The \(J\)-minimiser over free \(\mathcal G\) is not \(\alpha_+\). \(\Gamma\) sizes effort *after* the gate; it does not pick a different member of \(\mathcal G\).

### 8.3 Nonlinear A8 is not a controller obligation

Under Version 3, permission is \(\alpha_+\), which is defined for any \(F_{\mathrm{base}}\) (linear or not). The superquadratic plant is already the nonlinear test of the gate (Part V). Sensitivity A8 for a non-energy \(V\) on a nonlinear plant is a property of that \(V\), not of the law. Withdrawn as a standing proof obligation.

### 8.4 \(\Phi\) is operational

\(U=[0,\Gamma_{\max}]\) is one-dimensional, so \(B\) is a curve of trajectories. Lebesgue volume in state space is identically zero. The working measure is the **endpoint-curve length**
\[
\Phi(X_0,T)=\mathrm{length}\bigl(\Gamma\mapsto X(T;\Gamma)\bigr)
=\int_0^{\Gamma_{\max}}\bigl\|\partial_\Gamma X(T;\Gamma)\bigr\|\,d\Gamma,
\]
computed as the polygonal length of a \(\Gamma\)-grid, plus diameter of the endpoint set.

| Plant | \(\Phi_{\mathrm{length}}\) | \(\Phi_{\mathrm{diam}}\) |
|---|---|---|
| Linear G-dissipative | 0 | 0 |
| Superquad interior \(r=0.5\) | 0 | 0 |
| Expanding \(F=3z\) | 1.03 | 1.03 |
| Superquad exterior \(r=6\) | 19.4 | 19.4 |

Idle plants have \(\Phi=0\). Need plants have \(\Phi>0\). RAPID's linear OLS plant is the first row.

### 8.5 Walk-forward RAPID: extra never fires, out of sample

After the 365-day warmup, 18 non-overlapping 730-step years (~2005–2023). Each year: exact OLS plant (same protocol as Part V). Then two held-out tests: (i) year-0 plant scored on every later year; (ii) rolling plant \(i\) scored on year \(i+1\).

| Check | Result |
|---|---|
| Every year's plant G-dissipative (\(\lambda_{\max}(GA+A^\top G)<0\)) | **18 / 18** |
| In-sample \(\alpha_+>0\) | **0** across all years |
| Frozen year-0 plant, later years | **0** need states |
| Rolling held-out | **0** need states |

The testable activation claim on this plant is “extra stays off.” It survives 17 held-out years and a frozen-plant transfer. A *positive* activation claim (extra fires and helps) cannot be made on RAPID OLS: the well never needs extra. That is a plant fact, confirmed out of sample, not a missing experiment.

### 8.6 Validation of the two closed-form feedback variants

Implementation: `gated_cdct.py`. Validation:
`validate_closed_form_feedback.py` →
`results/closed_form_feedback_validation.json`.

**Algebraic stress test.** 100,000 random
\((\widehat a,e_\parallel,d_\parallel,\eta,k)\) draws constrained by
\(e_\parallel\le d_\parallel\):

| Check | Failures |
|---|---:|
| Variant A: \(\dot E\le-\eta\|g_X\|^2\) | 0 |
| Variant B: \(\dot E\le0\) | 0 |
| Variant B strict threat bound | 0 |
| Variant B exact dormancy when \(d_\parallel=0,\widehat a\le0\) | 0 |

Variant A acted during true healing in 26,094 draws. This is expected: it
enforces a requested rate and protects against uncertainty; it is not the
pure dormant variant.

**Exact synthetic plants.** Each law had 0 inequality failures on a stable
linear plant (500 states), expanding \(F=3z\) (500 states), and nonlinear
\(F=\tfrac12\|z\|z\) at interior/exterior radii (1,000 states). Both remained
off on every stable-linear state and on all 500 superquadratic interior
states; both acted on all expanding and all 500 exterior states.

**Chronologically held-out RAPID.** Fit \(\widehat F=Lz\) and \(G\) on 730
calibration steps; score 13,118 later transitions. The passive modal rates
were \((-1.051,-1.023,-1.008)\), so the data-derived target was
\(\eta=0.504\). Projected-error margins and results:

| Margin | Held-out coverage | A rate failures | B non-increase failures | Max \(q_T\) | Max \(q_S\) |
|---|---:|---:|---:|---:|---:|
| none | 48.57% | 558 | 107 | 0 | 0 |
| calibration 95% | 98.12% | 246 | 107 | 0.230 | 0 |
| calibration 99% | 99.66% | 44 | 34 | 0.902 | 0.498 |
| calibration maximum | 100% | 0 | 0 | 3.128 | 3.280 |

The theorem is validated exactly: failures occur only where the chosen
statistical margin is not a true bound. The practical result is less
comfortable. The only global calibration margin that covered every RAPID
held-out transition required \(q>3\) everywhere, so an actuator constrained
by \(q_{\max}=1\) would be in authority loss on every transition. Quantile
margins fit inside \(q_{\max}=1\), but give probabilistic rather than
deterministic protection.

Therefore neither law should be described as robustly deployable from a
single global RAPID error bound. That issue is resolved below by replacing
the global margin and co-designing confidence, target rate, and authority.

### 8.6.1 State-dependent conformal \(d_\parallel(X)\)

Implementation: `validate_conformal_feedback.py` →
`results/conformal_feedback_validation.json`.

The plant remains a closed-form OLS feedback system; no RL or policy model is
introduced. The chronological protocol is:

1. Fit \(G,\widehat F=Lz\), and the passive modal rates on year 1
   (729 transitions).
2. Split \(\|g_X\|\) into six calibration bins. In each bin, estimate a
   baseline scale \(s(X)\) as the 90th percentile of
   \(\lvert e_\parallel\rvert\). This makes uncertainty state dependent and
   gives more margin where the normalized projected residual is noisy.
3. On year 2 (730 transitions), compute one-sided normalized scores
   \(r_i=e_{\parallel,i}/s(X_i)\). For nominal coverage \(p\), use the
   finite-sample upper conformal quantile \(c_p\).
4. On every later transition, without looking ahead, use
   \[
   \boxed{d_\parallel(X)=c_p\,s(X)}.
   \]
5. Report coverage, inequality violations, and authority loss separately.

Split-conformal coverage is finite-sample exact under exchangeability.
RAPID is temporally dependent, so the claim here is the chronological
empirical coverage, not a distribution-free time-series guarantee. A rolling
past-only version was also tested: it tracked nominal coverage more closely
but generated more authority loss during local uncertainty spikes, so it was
not selected.

### 8.6.2 Authority-aware feedback

For either law calculate \(q_{\rm required}\), then
\[
q_{\rm applied}=\min(q_{\rm required},q_{\max}),\qquad
\eta_{\rm certified}
=q_{\rm applied}-\widehat a-d_\parallel(X).
\]
The controller reports, at every state:

- `authority_loss`: \(q_{\rm required}>q_{\max}\);
- `nonincrease_certified`: \(\eta_{\rm certified}\ge0\);
- `target_certified`: \(\eta_{\rm certified}\ge\eta\).

These are implemented by `authority_limited_target`,
`authority_limited_scaled`, and `certified_gradient_margin` in
`gated_cdct.py`. Clipping is never silently presented as a guarantee.

### 8.6.3 Joint selection of confidence and decay rate

Let \(\alpha_{\max}\) be the largest passive generalized modal rate and
\[
d_{\max}(p)=c_p\max_X s(X),\qquad
r_{\max}(p)=\alpha_{\max}+d_{\max}(p).
\]
For \(q_{\max}=1\), both laws are feasible over the calibrated state-scale
classes only if
\[
r_{\max}(p)\le1,\qquad
(1+k)[r_{\max}(p)]_+\le1.
\]
The target rate is then reduced only as much as physical authority requires:
\[
\boxed{\eta_{\rm feasible}
=\min\{\eta_{\rm natural},[q_{\max}-r_{\max}(p)]_+\}}.
\]

Searching the conformal coverage/authority frontier selected:
\[
\boxed{p=97\%,\quad
k=0.25,\quad
\eta_{\rm natural}=0.504,\quad
\eta_{\rm feasible}=0.2545.}
\]
Its calibrated worst-case requirements are
\[
q_T\le1.000,\qquad q_S\le0.9319.
\]
Thus both fit inside \(q_{\max}=1\); authority loss is no longer hidden or
accepted as inevitable.

### 8.6.4 Final held-out result

Test set: 12,388 chronological transitions after the model and conformal
years.

| Quantity | Result |
|---|---:|
| Nominal one-sided coverage | 97.00% |
| Empirical chronological coverage | 96.43% |
| Target-rate violations | 60 (0.48%) |
| Threat-scaled non-increase violations | 27 (0.22%) |
| Target-rate authority loss | **0** |
| Threat-scaled authority loss | **0** |
| Failures where error bound held and authority was available | **0** |

The previous \(q>3\) problem is removed by state-dependent scaling and
authority-aware target selection. The remaining violations are exactly the
statistical limitation of the selected conformal coverage: every observed
failure occurred where \(e_\parallel>d_\parallel(X)\). A finite dataset
cannot provide a deterministic future bound for an unbounded residual
distribution. The resolved deployment claim is therefore:

> At the selected 97% operating point, both feedback laws remain within
> \(q_{\max}=1\); conditional on the reported projected-error bound, their
> Lyapunov inequalities hold without exception. On the chronological RAPID
> test, empirical coverage was 96.43%, target-rate compliance 99.52%, and
> threat-scaled non-increase 99.78%.

If deterministic zero violation is required, the specification must supply
a physical hard disturbance bound or greater authority; it cannot be
inferred honestly from finite historical data.

### 8.7 HJB-controlled validation

Implementation: `safety_bounded_hjb_feedback` in `gated_cdct.py`.
Validation: `validate_hjb_feedback.py` →
`results/hjb_feedback_validation.json`.

The bound-first analytic minimiser was compared with a 2,001-point numerical
grid over its state-dependent feasible interval on 20,000 random problems:

| Algebraic check | Failures |
|---|---:|
| Constrained Hamiltonian minimizer | 0 |
| Exact dormancy | 0 |
| Target guarantee when the error bound held and \(q_{\rm safe}\le q_{\max}\) | 0 |

RAPID used the selected state-dependent 97% margin from \(\S8.6.3\),
\(\eta=0.2545\), \(q_{\max}=1\), fitted \(\rho=0.3314\), and direct-\(q\)
data-calibrated \(\kappa=1.2511\). On 12,388 held-out transitions:

| Safety-bounded HJB check | Result |
|---|---:|
| Dormant states (\(\mathcal U_{\rm safe}=\{0\}\)) | 9,965 |
| False-on on dormant states | **0** |
| HJB pinned to safety lower bound | 1,019 |
| HJB chose more than minimum safety | 1,404 |
| HJB clipped at physical upper bound | 1,383 |
| Empty feasible set / authority loss | **0** |
| Target-rate violations | 48 (0.39%) |
| Failures where error bound and feasibility held | **0** |
| Target-rate compliance | **99.61%** |
| Maximum applied \(q\) | 1.000 |

The remaining 48 violations are conformal coverage misses; none occurred
where the assumed projected-error bound held. The bound-first HJB improves
held-out target compliance from 99.52% for the minimum target-rate law to
99.61% by choosing additional control on 1,404 states, while retaining exact
dormancy and zero authority loss.

For diagnosis, the old fractional HJB was rerun on the same states. It had
63 non-increase violations, including 32 where its error bound held. The
bound-first formulation removes that structural failure: optimization is
never allowed below \(q_{\rm safe}\).

---

## Part IX — Consolidated final specification

### 9.1 Offline calibration

1. Choose the reference chart \(z=X-\mu\).
2. Estimate the joint metric \(G=\widehat\Sigma^{-1}\), after rank and
   conditioning checks.
3. Fit \(\widehat F\) on a model window; for the RAPID implementation,
   \(\widehat F(z)=Lz\).
4. On a separate scale window, estimate state-dependent projected-error
   scale \(s(X)\).
5. On a separate conformal window, select \(c_p\) and define
   \(d_\parallel(X)=c_p s(X)\).
6. Jointly choose \(p,\eta,k,q_{\max}\) so the calibrated robust-rate bound
   fits physical authority.
7. If HJB is used, estimate \(\rho\) from passive decay and calibrate
   \(\kappa\) from an actual intervention cost; absent that cost, use the
   stated median-demand convention and label it empirical.

No control result is valid if model fitting, uncertainty calibration and
testing use the same observations.

### 9.2 Online controller

At each state:
\[
E\leftarrow E(X),\qquad g_X\leftarrow\nabla E(X),
\]
\[
\widehat a\leftarrow
\frac{\langle\widehat F(X)-g_X,g_X\rangle}{\|g_X\|^2},
\qquad
d_\parallel\leftarrow c_p s(X),
\]

If \(\|g_X\|^2\le\varepsilon_g\), set \(q=0\) and classify the state as
inside the equilibrium tube. If \(E\) is not also small, report geometry
degeneracy rather than dividing. Otherwise choose **one** of the
following branches; do not pass Variant B through Variant A's target-rate
lower bound.

Let \(\mathcal R_t=[0,q_{\max}]\) when no slew limit exists; otherwise
use the reachable interval defined in \S6.3.

**A — minimum target-rate law**
\[
q_A=[\widehat a+d_\parallel+\eta]_+.
\]
If \(q_A>q_{\max}\), apply \(q_{\max}\), report authority loss and
withdraw the target-rate certificate. Otherwise apply
\(q_t=\mathrm{clip}(q_A,\inf\mathcal R_t,\sup\mathcal R_t)\).
If \(q_t<q_A\), report rate-authority loss and withdraw the target-rate
certificate. If \(q_t>q_A\), the target inequality remains conservative,
but exact minimum intervention is lost; when \(q_A=0\), record this as
release lag.

**B — threat-scaled law**
\[
q_{\rm NI}=[\widehat a+d_\parallel]_+,\qquad
q_B=(1+k)q_{\rm NI}.
\]
Apply
\(q_t=\mathrm{clip}(q_B,\inf\mathcal R_t,\sup\mathcal R_t)\).
The non-increase certificate remains available exactly when
\(q_t\ge q_{\rm NI}\) (and the error bound holds), even if the requested
threat scaling cannot be reached. If \(q_B>q_{\max}\), report requested
threat-scaling authority loss; if \(q_{\rm NI}>q_{\max}\), non-increase
authority is also lost. This branch does not promise the fixed \(\eta\)
rate. If \(q_B=0<q_t\), record release lag.

**C — safety-bounded HJB / MPC / RL / other proposal**
\[
q_{\rm safe}=[\widehat a+d_\parallel+\eta]_+,
\qquad
\mathcal U_{\rm safe}\ \text{from \S6.2}.
\]
If \(q_{\rm safe}>q_{\max}\), apply \(q_{\max}\), report authority loss,
and withdraw the certificate. Otherwise obtain a scalar proposal
\(\widetilde q\), form
\(\mathcal U_{\rm deploy}=\mathcal U_{\rm safe}\cap\mathcal R_t\), and:
\[
q_t=
\begin{cases}
\Pi_{\mathcal U_{\rm deploy}}(\widetilde q),
&\mathcal U_{\rm deploy}\ne\varnothing,\\
\mathrm{clip}(q_{\rm safe},\inf\mathcal R_t,\sup\mathcal R_t),
&\mathcal U_{\rm deploy}=\varnothing.
\end{cases}
\]
The second line is the defined emergency command from \S6.3, not a
projection. Report rate-authority loss or release lag and do not claim
the combined safe/dormant certificate on that transition.

All branches apply
\[
\boxed{\dot X=F_{\rm base}(X)-g_X(X)-q_tg_X(X)}.
\]
Log the selected branch, desired/proposed and applied controls,
\(q_{\rm NI}\) or \(q_{\rm safe}\), rate/authority bounds, uncertainty
coverage, certified rate, authority loss, rate-authority loss and
release lag.

### 9.3 Supported claims

**Proved from the equations**

- \(q=\alpha_+\) is the unique minimum coefficient for
  \(\dot E\le0\) when dynamics are known.
- Variant A guarantees
  \(\dot E\le-\eta\|g_X\|^2\) whenever
  \(e_\parallel\le d_\parallel\) and authority is feasible.
- Variant B guarantees non-increase under the same error bound.
- Safety-bounded HJB is the minimizer of its quadratic Hamiltonian over
  \(\mathcal U_{\rm safe}\).
- Projecting any optimizer proposal into a nonempty, rate-feasible safe
  set preserves the certificate; the defined emergency command carries
  no such automatic claim.

**Supported computationally**

- 100,000 randomized feedback inequalities: zero algebraic failures.
- 20,000 constrained-HJB problems: zero minimizer, dormancy or conditional
  guarantee failures.
- Exact stable, expanding and nonlinear synthetic plants: zero conditional
  failures.
- RAPID selected operating point: empirical uncertainty coverage 96.43%,
  zero authority loss.
- Minimum target-rate feedback: 99.52% empirical target compliance.
- Threat-scaled feedback: 99.78% empirical non-increase.
- Safety-bounded HJB: 99.61% empirical target compliance and zero failure
  whenever both uncertainty and authority assumptions held.
- Y\* scalar and vector codes preserve \(P_\perp F_{\mathrm{eff}}=P_\perp F\)
  to numerical noise; Hadaptive is the implemented dormancy fix on the
  training chart. No archived multi-task pub-bench is cited.

**Disproved or withdrawn**

- A8 for every anisotropic plant.
- \(G\)-self-adjointness or small
  \(\|GA-A^\top G\|\) as an A8 certificate.
- Uniqueness of \(\Gamma\alpha g_X\) over all geometry-preserving controls.
- The fractional HJB with \(\Gamma_{\max}=1\) as a strict safety controller.
- Deterministic future coverage inferred from finite historical residuals.
- Uniqueness of any one Y\* named gain over \(\mathcal G\).
- Always-on \(-g_X\) (`geo_cdct`) as a training default.

### 9.4 Boundaries of the present result

- RAPID validates dormancy and uncertainty handling; its frozen linear plant
  does not provide a real positive-activation event.
- A quantitative finite-horizon theorem based on the true commutator
  \([A,G]\), conditioning and spectral gaps is not supplied.
- Conformal coverage on temporally dependent data is empirical unless
  stronger time-series assumptions are introduced.
- \(\kappa\) cannot be identified from dynamics alone; a welfare or physical
  intervention cost is required for a non-conventional HJB calibration.
- No optimizer can repair an empty authority or rate-feasible set.
- The Y\* family (Part VII) is a training-chart specification. It does not
  inherit the Section 6 conformal or HJB certificates, and it is not a
  claim that any named gain beats Adam as a default optimiser.

These are scope boundaries, not hidden guarantees. The physical controller
is ready as a deterministic feedback specification; broader physical
claims require an external plant with genuine activation and a known
actuator/disturbance model. The training-chart family is ready as a
directional-friction specification with an orthogonal invariant and a
dormancy fix (Hadaptive).

### 9.5 Training-chart controller (Y\*)

**Offline**

1. Use the first `cal_steps` training writes as the calibration sequence
   for the lagged diagonal chart of \S7.2. The implementation performs
   shrinkage/flooring; an external pipeline rank/conditioning gate is
   additional, not an internal Colab check.
2. Set \(\theta=\max(\operatorname{median}E,1)\). Do **not** schedule a
   later quantile refresh on the Colab chain.
3. Choose the gain member: E, unified, robust, adversarial, friction,
   ext7, or, for dormancy, Hadaptive on the handover chart. If selecting
   a registered geometry, production, secant, or implicit descendant,
   also fix its plant/curvature policy from \S7.9 before scoring.
4. Do not score those calibration writes as controlled Y\* performance.

**Online (after calibration)**

1. Form the adaptive force \(F\) of \S7.2 from \(\nabla L\), including
   any registered plant filter in \S7.9.
2. Update the chosen curvature guard and form
   \(\ell_{\mathrm{eff}}\): continuous C\* on scalar/vector and
   production; directional/emergency guard on secant; residual-emergency
   only on implicit; startup-only on handover and geometry.
3. Evaluate lagged \((E,g_X)\). For any block with
   \(\|g_b\|^2\le10^{-18}\), the actuator returns \(F_b\) unchanged;
   curvature and logging still run.
4. Compute \(u^\star\) from \S7.5 (or block \(u_b\), \S7.7--7.9);
   apply the alignment gate and slew limit from \S7.4. No energy-growth
   gate. Set \(u_{\rm brake}=u\); for `friction`, use
   \(u_{\rm brake}=\min(1,\xi_0(1+u)u)\).
5. Apply
   \[
   \boxed{F_{\mathrm{eff}}=F-u_{\rm brake}\,
   \frac{\langle F,g_X\rangle_+}{\|g_X\|^2}\,g_X,}
   \]
   \(\delta=\ell_{\mathrm{eff}}\odot F_{\mathrm{eff}}\). Then roll the
   chart.
6. Log \(u\) or \(u_b\), alignment, \(E\), orthogonal error,
   Hadaptive dormant-block fraction (otherwise active-block fraction),
   and whether the selected curvature guard is capping.

Until calibration finishes, the implementation applies C\*-capped
adaptive \(F\) with \(u=0\); do not attribute those writes to Y\* control.
On a physical well, do not use this chart. Do not cite `pub_bench`
smoke files or BlowUpNet JSON as Y\* results.

---

## Appendix — Calibration gate and file index

**Data-quality gate**, run before any A8 or \(\alpha\) claim: effective sample size, required shrinkage, finiteness of the local curvature bound, rank check, calibration-window density. Applied from the start of a pipeline, not retrofitted after an anomaly.

| Path | Role |
|---|---|
| `research/amoc-cgs/gated_cdct.py` | Gated, target-rate, threat-scaled, authority-aware and bound-first HJB laws |
| `research/amoc-cgs/gated_cdct_falsify.py` | Falsification suite (\S5.4) |
| `research/amoc-cgs/results/gated_cdct_falsify.json` | Numbers in \S5.4 |
| `research/amoc-cgs/validate_cdct_exact_amoc.py` | Exact RAPID linear plant, C1/Lyapunov/self-adjointness-defect numbers |
| `research/amoc-cgs/results/cdct_exact_amoc.json` | Those numbers |
| `research/amoc-cgs/prove_a8_anisotropic.py` | C1–C7 flip counts (\S5.1) |
| `research/amoc-cgs/resolve_open_problems.py` | Part VIII closures |
| `research/amoc-cgs/results/resolve_open_problems.json` | Those numbers |
| `research/amoc-cgs/validate_closed_form_feedback.py` | Variant A/B validation |
| `research/amoc-cgs/results/closed_form_feedback_validation.json` | Variant A/B results |
| `research/amoc-cgs/validate_conformal_feedback.py` | State-dependent conformal margin and authority co-design |
| `research/amoc-cgs/results/conformal_feedback_validation.json` | Coverage, violations, authority, selected operating point |
| `research/amoc-cgs/validate_hjb_feedback.py` | Legacy comparator and bound-first HJB validation |
| `research/amoc-cgs/results/hjb_feedback_validation.json` | Constrained optimality, dormancy, feasibility and held-out results |
| `research/neural-stability/optimiser_ref/run_ystar_family_colab.py` | Canonical scalar Y\* (adaptive plant, HJB ext7; \S7.2--7.6) |
| `research/neural-stability/optimiser_ref/run_ystar_vector_colab.py` | Block-local vector family, continuous C\* (\S7.7) |
| `research/neural-stability/optimiser_ref/run_ystar_vector_handover_colab.py` | Startup-only C\* handover modes; distinct `hrobust`, trial-free `hstate7`, and Hadaptive (\S7.7--7.8) |
| `research/neural-stability/optimiser_ref/run_ystar_geometry_colab.py` | Registered geometry products and ablations (\S7.9) |
| `research/neural-stability/optimiser_ref/run_ystar_production_colab.py` | Hadaptive + \(\alpha\) dial + continuous C\* (\S7.9) |
| `research/neural-stability/optimiser_ref/run_ystar_implicit_colab.py` | Registered phi1 / implicit-Euler curvature filters (\S7.9; not archived) |
| `research/neural-stability/optimiser_ref/run_ystar_secant_production_colab.py` | Multi-secant production (\S7.9; not archived) |
| `research/neural-stability/optimiser_ref/run_ystar_differential_implicit_colab.py` | Earlier unregistered rank-2 backward-Euler experiment |
| `research/neural-stability/optimiser_ref/run_ystar_geometry_cdct_colab.py` | `geo_cdct` spring-on comparator (why the spring stays off) |
| `research/neural-stability/optimiser_ref/pub_bench/registry.py` | Frozen methods, tasks, seeds, learning rates, and budgets |
| `research/neural-stability/optimiser_ref/pub_bench/optimizers.py` | Publication-name-to-implementation wiring |
| `research/neural-stability/optimiser_ref/pub_bench/results/` | Smoke JSON only; no archived full publication grid |
| `research/neural-stability/optimiser_ref/probe_effectiveness_colab.py` | `plant_raw`, gain-dial, and control/normalisation ablation script; output not archived |
| `research/neural-stability/optimiser_ref/ystar_family.py` | Fork: SGD plant, energy growth gate, different ext7 — **not** Part VII |
| `research/neural-stability/optimiser_ref/ystar_rcfix.py` | Retired global \((1-\gamma)\) gate |
| `research/neural-stability/optimiser_ref/_ystar_pkg_new/` | Retired packaged global \((1-\gamma)\) gate |
| `research/adaptive-friction/docs/05_THEORETICAL_FRAMEWORK.md` | Second-order chart, \(\gamma^*\) proofs |
