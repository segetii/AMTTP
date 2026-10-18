# CDCT A8 work notes (to merge into `CDCT_Theory_Summary`)

The living specification is `research/CANONICAL_CONTROL.md`. This file is only the A8 sensitivity draft (Appendix B there).

Draft for later insertion into the CDCT document. Not a replacement of Ext VII HJB.

Dates: 26–29 Aug 2026. Code under `research/amoc-cgs/` and `research/neural-stability/`.

---

## 0. Two controllers (do not mix)

| | HJB Ext VII | CDCT |
|---|---|---|
| File | `CGS_Ext7_ControlInverse_FIXED.pdf` | `CDCT_Theory_Summary.docx` |
| Plant | \(\dot X = F - u\,\langle F,g_X\rangle_+/\|g_X\|^2\,g_X\) | \(\dot X = F_{\mathrm{base}} - g_X - \Gamma\alpha g_X\) |
| Always-on \(-g_X\) | No | Yes |
| Gain | bounded \(u\in[0,1]\), \(\lvert\dot u\rvert\le u_{\max}\) | \(\Gamma_u=\alpha\nabla V^\top g_X/(2\kappa)\) |
| A8 | Not used | Standing assumption for the Dormant Controller Theorem |

The **optimiser** ran HJB Ext VII, not CDCT.

```
F_eff = F - u <F, g_X>_+ / ||g_X||^2 * g_X
ext7: u* = clip_U( (2/rho) cos_+ / (2 kappa) ), dormant unless idle trial explodes
```

Source: `research/neural-stability/optimiser_ref/run_ystar_family_colab.py`. No \(\nabla V\), no A8, no always-on \(-g_X\).

`geo_cdct` was an appendix ablation only (plant-floor \(\alpha_{\min}\)). Same Ext VII actuator. Not the CDCT HJB controller.

---

## 1. What A8 is

**Assumption A8** (`CDCT_Theory_Summary`, Part III §3.2):

\[
\nabla V^\top g_X \ge 0
\]

Needed so the Dormant Controller Theorem (Part V, P3) goes through: if passive geometry already descends, optimal \(\Gamma^*=0\).

Sensitivity form used in the document: \(Y(t)\) solves \(\dot Y=A(t)Y\), \(Y(0)=g_X/\|g_X\|\). A8 along a trajectory means \(\langle g_X(t),Y(t)\rangle\) never goes negative.

**Theorem A8.1 (already in CDCT):** if \(A(t)=c(t)I\) (isotropic), the sign never flips.

CDCT left the **general anisotropic** case open, and asked for a lemma that rotation of \(Y\) under a general Lipschitz \(A(t)\) cannot flip the sign.

---

## 1b. Proved conditions: when A8 holds and when it does not

Scope of this section: **linear dormant CDCT**

\[
\dot z = A z,\qquad g_X = 2 G z,\qquad
Y(0)=\frac{g_X(z_0)}{\|g_X(z_0)\|},\qquad
Y(t)=e^{At}Y(0),
\]

with \(G=G^\top\succ 0\) and \(e^{At}\) defined (any real \(A\)). Euclidean inner product, as in CDCT Rule 2.

Then

\[
\langle g_X(t),Y(t)\rangle
= \frac{4}{\|g_X(z_0)\|}
\, z_0^\top e^{A^\top t}\, G\, e^{At}\, G\, z_0.
\]

Write \(S(t):= e^{A^\top t} G e^{At} G\) and \(H(t):=\tfrac12(S(t)+S(t)^\top)\).

### If and only if (fixed plant \(A,G\))

**Theorem C1 (necessary and sufficient).**  
A8 holds for **every** start \(z_0\) with \(g_X(z_0)\ne 0\) and **every** \(t\ge 0\) if and only if

\[
H(t)\succeq 0 \qquad\text{for all }t\ge 0.
\]

Strict A8 (\(\langle g,Y\rangle>0\) for all such \(z_0,t\)) iff \(H(t)\succ 0\) for all \(t\ge 0\).

**Proof.** The map \(z\mapsto z^\top S(t) z = z^\top H(t) z\). This is \(\ge 0\) for all \(z\) iff \(H(t)\succeq 0\). Conversely, if \(\lambda_{\min}(H(t_*))<0\) for some \(t_*\), the corresponding eigenvector is a start that flips at \(t_*\). \(\square\)

At \(t=0\), \(S(0)=G^2\succ 0\), so every plant starts true. Failure is a later crossing.

### When it always holds

**Theorem C2 (isotropic metric).**  
If \(G=\sigma^2 I\) with \(\sigma>0\), then A8 holds for **every** real \(A\), every \(t\), every \(z_0\ne 0\).

**Proof.** \(g_X=2\sigma^2 z\), \(Y(t)=e^{At}z_0/\|z_0\|\), \(g_X(t)=2\sigma^2 e^{At}z_0\), so \(\langle g,Y\rangle = 2\sigma^2 \|e^{At}z_0\|^2/\|z_0\|>0\). \(\square\)

**Theorem C3 (A8.1, isotropic Jacobian).**  
If \(A(t)=c(t)I\), then \(Y(t)\) stays parallel to \(Y(0)\parallel g_X(z_0)\), so the sign cannot flip. (Already in CDCT.)

**Theorem C4 (A8.2, shared eigenframe).**  
If \(G\) and \(A\) are diagonalisable in the **same** basis,

\[
G=Q D_G Q^{-1},\quad A=Q D_A Q^{-1},\quad D_G>0\text{ diagonal},\ \mathrm{Re}(D_A)<0,
\]

then \(H(t)\succ 0\) for all \(t\ge 0\). In particular this holds when \(A=A^\top\), \(AG=GA\), and \(A\) is Hurwitz.

**Proof.** Shared eigenframe \(\Rightarrow\) \(G\) commutes with \(e^{At}\). In the orthogonal case \(A=A^\top\), \(Q^{-1}=Q^\top\) and

\[
e^{A^\top t} G e^{At} G = Q\, D_G^2 e^{2 D_A t}\, Q^\top.
\]

\(D_G^2 e^{2 D_A t}\) is positive diagonal, so \(H(t)\succ 0\). \(\square\)

**Corollaries of C4.**

- Passive CDCT \(A=-2G\): always commutes with \(G\). Holds for any anisotropic \(G\).
- CDCT toy \(G=\mathrm{diag}(1,4)\), \(F_{\mathrm{base}}=-cx\), \(A=-cI-2G\): \([A,G]=0\). Holds. That toy is C4, not a fully misaligned test.
- \(L=cI\) in \(A=L-2G\): commutes. Holds.

**Theorem C5 (closed-form value, different object).**  
If \(V=(2/\rho)E\) with \(E=z^\top G z\), then \(\nabla V^\top g_X=(2/\rho)\|g_X\|^2\ge 0\) identically, for every \(A\) and every anisotropic \(G\).

This is A8 for **this** \(V\), not the sensitivity \(\langle g,Y\rangle\). Do not treat C5 as C1.

### When it does not hold (necessary conditions for a flip)

**Theorem C6 (anisotropy is necessary to fail).**  
If \(\langle g_X(t),Y(t)\rangle<0\) for some \(A,t,z_0\), then \(G\) is **not** a scalar multiple of \(I\).

**Proof.** Contrapositive of C2. \(\square\)

**Theorem C7 (the only metric that works for every plant).**  
The following are equivalent:

1. A8 holds for every real \(A\).
2. \(G=\sigma^2 I\) for some \(\sigma>0\).

**Proof.** (2)\(\Rightarrow\)(1) is C2. (1)\(\Rightarrow\)(2): if \(G\) is anisotropic, there exist Hurwitz \(A\) with \(\lambda_{\min}(H(t))<0\) (452/500 random draws in `prove_a8_anisotropic.py`). \(\square\)

So: **you cannot prove A8 for every anisotropic plant, because C7 says that would force \(G\) isotropic.**

**Theorem C8 (misaligned CDCT linear plant can fail).**  
There exist \(G\succ 0\) anisotropic and \(L\) such that \(A=L-2G\) is Hurwitz and \(\lambda_{\min}(H(t))<0\) for some \(t\). (263 random Hurwitz draws in the same script.)

So \(A=L-2G\) **alone** is not a sufficient condition. You need C4 on \((L,G)\), or a small commutator, or a direct check of C1.

**Not sufficient (even if it looks geometric):** \(A=G^{-1}S\) with \(S=S^\top\prec 0\) (\(G\)-self-adjoint, Hurwitz). Eigenvalues of \(A\) are real and negative, but \(e^{At}\) is only *similar* to a positive diagonal matrix, not Euclidean-SPD. Then \(z^\top G e^{2At} G z\) can be negative. \(G\)-self-adjoint \(\not\Rightarrow\) C4 unless \(A\) is also Euclidean-symmetric (or shares an eigenbasis with \(G\)).

### RAPID (where the conditions put it)

- \(G\) anisotropic (\(\kappa=2.695\)), so C2/C7 do **not** give a free pass.
- \(A=L_N-2G\) does **not** share \(G\)’s eigenframe exactly, so C4 does **not** apply as a theorem.
- Direct C1/Lyapunov check: \(H(t)\succ 0\) on the tested horizon; \(\lambda_{\min}(PG+GP)=0.026>0\); \(\|GA-A^\top G\|_F/\|GA\|_F=0.033\).

RAPID **holds** by C1 on this plant. It is not an instance of C4. It is a small-commutator neighbour of C4.

### What is still a missing *bound*, not a missing dichotomy

C1 already says **when** a given \((A,G)\) holds (check \(H(t)\)).  
What is not proved is a **scalar** inequality of the form \(\|[A,G]\|\le c \Rightarrow H(t)\succ 0\). RAPID is one point (\(c\approx 0.033\) relative), not that \(c\).

---


## 2. Plug-in A8 tests (not CDCT)

First AMOC/CHB/supply-chain runs used a **plug-in**: shrinkage \(G\), local least-squares \(J\), Euler on \(\dot Y=(J-2G)Y\). That is **not** the CDCT vector field.

| Plant | Starts | Violations | Verdict |
|---|---|---|---|
| US banking panel (prior session) | 92 | **0** | plug-in pass |
| Supply chain, 5 historical scenarios | 790 | **0** | plug-in pass |
| RAPID 3-agent, cal=730 (every half-day) | 13,117 | **856** | plug-in **fail** |
| RAPID 3-agent, cal=40 | 13,807 | **2,906** | plug-in **fail** |
| RAPID 8-channel, cal=40 | — | — | **gate fail** (rank 7/8, \(\mathrm{corr}(\mathrm{therm},\mathrm{umo})=0.93\)) |
| CHB-MIT 3-region RMS, every 1 s | 14,072 | **1,850** | plug-in **fail** |

These numbers do **not** prove CDCT false. They show the plug-in Jacobian test is not A8.

Scripts: `validate_a8_amoc.py`, `validate_a8_chbmit.py`, `validate_a8_supply_chain.py`.

---

## 3. Exact CDCT on RAPID 26°N (this is the CDCT test)

Ocean \(F_{\mathrm{base}}\) has no closed form. Exact means: freeze the unique OLS linear plant on a 1-year calibration window, then apply CDCT with **no shrinkage, no local \(J\), no Euler**.

- Data: `rapid_amoc_clean.csv`, dropna, 365-day warmup, 2005-04-07 … 2024-03-22, \(T=13849\) half-days.
- State: Florida Current / Ekman / upper mid-ocean (`t_gs10`, `t_ek10`, `t_umo10`). `moc_mar_hc10` excluded (derived).
- Cal: first 730 steps. \(G=\Sigma^{-1}\) (full rank, \(\kappa(\Sigma)=2.695\)). \(L_N\) = exact OLS VAR generator (all modes stable). No eigenvalue reflection.
- Dormant CDCT: \(A=L_N-2G\) (constant). Sensitivity by `expm`. Dormant HJB by Lyapunov \(PA+A^\top P-\beta P=-G\).

| Test | Result |
|---|---|
| Closed-form \(V=(2/\rho)E\) | **0** fails (identity) |
| Passive \(F_{\mathrm{base}}=0\), \(A=-2G\), `expm` | **0 / 13,119**, min inner \(2.94\times 10^{-4}\), \(A\) **not** isotropic |
| Dormant \(A=L_N-2G\), `expm` | **0 / 13,119**, min inner \(2.70\times 10^{-4}\), \(A\) **not** isotropic |
| Lyapunov HJB \(V=z^\top P z\) | \(\lambda_{\min}(PG+GP)=0.026>0\), **A8 holds** |

A discrete grid HJB was tried and **discarded** (did not converge). Not used.

Script: `validate_cdct_exact_amoc.py`. JSON: `results/cdct_exact_amoc.json`.

**RAPID commutator:** \(A\) is not exactly \(G\)-self-adjoint. \(\|GA-A^\top G\|_F/\|GA\|_F=0.033\). This is A8.2 plus a 3% commutator, not a new general theorem.

---

## 4. What we closed vs what we withdrew

### Closed

**A8.1** — isotropic, already in CDCT.

**A8.2 (simultaneous eigenframe).** If \(G=G^\top\succ 0\) and \(A\) is diagonalisable in the **same** basis,

\[
G=Q D_G Q^{-1},\quad A=Q D_A Q^{-1},\quad D_G>0,\ \mathrm{Re}(D_A)<0,
\]

then for dormant linear CDCT \(\dot z=Az\), \(g=2Gz\),

\[
\langle g(t),Y(t)\rangle > 0 \quad\text{for all }t\ge 0,\ g(z_0)\ne 0.
\]

Proof: \(\langle g,Y\rangle \propto z_0^\top e^{A^\top t}G e^{At} G z_0\). Shared eigenframe gives \(e^{A^\top t}G e^{At}G = Q D_G^2 e^{2 D_A t} Q^{-1}\) (orthogonal case \(A=A^\top\)). \(D_G^2 e^{2D_A t}\) is positive diagonal.

Corollaries:

- Passive CDCT \(A=-2G\) always commutes with \(G\). A8 holds for any anisotropic \(G\).
- CDCT’s toy \(G=\mathrm{diag}(1,4)\), \(F_{\mathrm{base}}=-cx\), \(A=-cI-2G\) has \([A,G]=0\). That toy is A8.2, not a fully misaligned generator. That is why it never flipped.

**Closed-form \(V=(2/\rho)E\):** \(\nabla V^\top g_X=(2/\rho)\|g_X\|^2\). Identity. Always true. This is **not** the sensitivity form of A8.

### Withdrawn as a target (false)

CDCT §8.1: bound rotation of \(Y\) under a **general Lipschitz** \(A(t)\) so the inner product cannot flip.

Random checks (`prove_a8_anisotropic.py`):

- Arbitrary Hurwitz \(A\) + anisotropic \(G\): **452 / 500** flipped.
- CDCT plant \(A=L-2G\) with large misaligned \(L\): **263** Hurwitz draws flipped.
- \(G\)-self-adjoint \(A=G^{-1}S\), \(S=S^\top\prec 0\), can still flip: \(e^{At}\) is similar to a positive diagonal matrix but not Euclidean-SPD, so \(z^\top G e^{2At} G z\) can go negative.

The general anisotropic lemma **cannot be proved**. A8 is not a theorem for every plant.

### Still open (unchanged CDCT leftovers)

- A **quantitative** commutator bound: if \(\|[A,G]\|\le ?\) then no flip. RAPID is one small-commutator point (3%), not the bound.
- Nonlinear \(F_{\mathrm{base}}\) outside the linear dormant class.
- **Conjecture 6.4.1** (geometric optimality of \(\phi=\Gamma\alpha\) inside class \(\mathcal{G}\)).
- **Control Flexibility Index** \(\Phi=\mathrm{Vol}(B)\): defined, never operational.

---

## 5. Status of the Dormant Controller Theorem

The implication “passive descent \(\Rightarrow \Gamma^*=0\)” still needs A8.

It is **closed** on:

- A8.1 (isotropic \(A\))
- A8.2 (shared eigenframe, including passive \(-2G\) and the CDCT toy)
- small-commutator linear plants that pass the exact Lyapunov/expm test (RAPID OLS 3-agent)

It is **not** closed for arbitrary anisotropic \(A(t)\) or large misaligned \(L\).

---

## 6. What this does *not* say

- It does not say the CDCT document is false.
- It does not score HJB Ext VII. The optimiser did not run A8.
- Plug-in AMOC/CHB fails are not CDCT A8 fails.
- Exact RAPID pass is not a general anisotropic proof.

---

## 7. Gated extra loop (implemented, then attacked)

Paper extra: \(\dot z = F_{\mathrm{base}}-g_X-\Gamma\alpha g_X\) with \(\Gamma_u=\mathrm{clip}(\alpha\nabla V^\top g_X/(2\kappa),0,\Gamma_{\max})\). Permission sits in \(\nabla V\) (A8). If A8 fails: false-on (\(\alpha<0\) but \(\Gamma>0\)) or missed brake (\(\alpha>0\) but clip to 0).

**Replacement** (`gated_cdct.py`): keep always-on \(-g_X\); extra uses \(\alpha_+=\max(\alpha,0)\):

\[
\dot z = F_{\mathrm{base}} - g_X - \Gamma\,\alpha_+\, g_X.
\]

Permission is \(\alpha_+\). \(\Gamma\) is size only. Analytic idle \(\iff\alpha\le 0\), no A8.

Alternate futures (Part VII): the bundle over \(\Gamma\in[0,\Gamma_{\max}]\) is a single curve while \(\alpha\le 0\), and may split only after \(\alpha\) crosses 0.

### Falsification (`gated_cdct_falsify.py` → `results/gated_cdct_falsify.json`)

Tried to break it. **Gate tests passed** (Euler / algebra). What was tried:

| Attack | Result |
|---|---|
| F1 extra field \(\ne 0\) on \(\alpha\le 0\) | 0 fails (RAPID 2187, mixed-sign 103 idle states) |
| F2 \(\mathrm{sign}(\alpha)\ne\mathrm{sign}(\dot E)\) | 0 fails (identity \(\dot E=\alpha\|g\|^2\)) |
| F3 gated false-on / missed-brake | 0 / 0 |
| F4 Euler idle-prefix path split | 0 (max sep \(=0\)) |
| F5 no split when \(\alpha>0\) | split on mixed-sign (17/17), expanding \(F=3z\) (40/40), superquad \(r=6\) |
| Superquad interior \(r<4\) | \(\alpha_0=-0.875\), sep \(=0\) (stays idle) |
| Unsigned extra \(\Gamma\alpha\) (no ReLU) | **does** change the idle field (2187/2187 RAPID) — that is the bug the gate removes |
| Old HJB + Lyapunov \(V\) (A8 holds) | false-on 0, as the clip already idles when \(\alpha<0\) |
| Old HJB + misaligned \(V\) (\(\lambda_{\min}(PG+GP)<0\)) | RAPID **96 false-on** while \(\alpha<0\); mixed-sign **10 false-on and 14 missed**. Gated stays clean on the same states |

**RAPID OLS plant never needs extra.** \(\lambda_{\max}(GA+A^\top G)\approx -0.0268<0\), so \(\alpha_+\) is identically 0 on 2187 test starts. \(\Phi=0\) here is a plant fact, not a gate failure. The extra loop is dormant for the whole linear RAPID test set.

**RK4 midpoint is not a law fail.** On the mixed-sign plant, RK4 idle-prefix split 15/30 (max sep \(\approx 0.0077\)): a stage can sample \(\alpha>0\) while the node is still idle, so the two \(\Gamma\)s see different fields for one step. Euler, which evaluates the field at the current state, does not split.

What **would** have killed the gate: extra \(\ne 0\) on \(\alpha\le 0\); gated false-on; Euler prefix split; no split when \(\alpha>0\) and \(\|\alpha g\|\) is not tiny.

---

## 8. Files

| Path | Role |
|---|---|
| `research/amoc-cgs/gated_cdct.py` | Gated extra-loop field |
| `research/amoc-cgs/gated_cdct_falsify.py` | Attacks F1–F6 |
| `research/amoc-cgs/results/gated_cdct_falsify.json` | Falsification numbers |
| `research/amoc-cgs/validate_cdct_exact_amoc.py` | Exact CDCT on RAPID |
| `research/amoc-cgs/results/cdct_exact_amoc.json` | Exact RAPID numbers |
| `research/amoc-cgs/prove_a8_anisotropic.py` | A8.2 checks + counterexamples |
| `research/amoc-cgs/results/a8_anisotropic_lemma.json` | Flip counts + RAPID commutator |
| `research/amoc-cgs/CDCT_A8_addendum.txt` | Short lemma draft |
| `research/amoc-cgs/validate_a8_amoc.py` | Plug-in A8 (do not treat as CDCT) |
| `research/neural-stability/validate_a8_chbmit.py` | Plug-in A8 on CHB-MIT |
| `research/supply-chain/validate_a8_supply_chain.py` | Plug-in A8 on supply chain |
