"""
The full Y* controller family on the VERIFIED ystar.py foundation:
corrected brake (gates all directions), rolling metric, theta recalibration.

Gains
  E            gamma = E/(E+theta)                          [baseline]
  unified      E_u = E*(1+beta*kappa_n); gamma = E_u/(E_u+theta)
               kappa_n = lam_max_hess / A_t^2,  A_t = ||g_X||/sqrt(E)
  robust       gamma = (E + m*||g_X||)/(E + m*||g_X|| + theta)
  adversarial  robust gain, plus worst-case F perturbation +m*g_X/||g_X||
  friction     unified gain, plus adaptive friction xi = xi0*(1+gamma)
  ext7         bounded-u gain: u = c/(c+theta_u), c = cos_+ * E/theta
"""
import math
import numpy as np
import torch

__all__ = ["YStarFamily"]

MODES = ("E", "unified", "robust", "adversarial", "friction", "ext7")


class YStarFamily:
    def __init__(self, params, lr=0.2, mode="E", u_rate=0.1, beta1=0.9,
                 cal_steps=20, warm_scale=0.02, warm_ramp=100,
                 roll_rho=0.99, recal_start=30, recal_win=30,
                 beta=0.08, m_adv=0.1, xi_base=1.0, theta_u=0.5, theta_q=0.95,
                 cstar=True, c_safety=0.9, probe_eps=1e-3, lam_smooth=0.7, lam_interval=10,
                 vector=False, beta2=0.999, eps_pc=1e-8,
                 armijo_c1=1e-4, max_bt=8):
        assert mode in MODES, mode
        self.params=[p for p in params if p.requires_grad]
        self.lr=lr; self.mode=mode; self.u_rate=u_rate; self.beta1=beta1
        self.cal_steps=cal_steps; self.warm_scale=warm_scale; self.warm_ramp=warm_ramp
        self.roll_rho=roll_rho; self.recal_start=recal_start; self.recal_win=recal_win
        self.beta=beta; self.m_adv=m_adv; self.xi_base=xi_base; self.theta_u=theta_u
        self.cstar=cstar; self.c_safety=c_safety; self.probe_eps=probe_eps
        self.lam_smooth=lam_smooth; self.lam_interval=lam_interval
        self.vector=vector; self._theta_v=None; self._tv_buf=[]
        self.beta2=beta2; self.eps_pc=eps_pc; self.armijo_c1=armijo_c1; self.max_bt=max_bt; self._v2=None; self._tr_hit=0; self._lamM=None; self._lamM_hi=None; self._bt_hit=0
        self._prev_L=None; self._prev_pred=None; self._radius=None
        self._rho=1.0; self._last_loss=None
        self.theta_q=theta_q
        self.theta=1.0; self._g=0.0; self.step_n=0
        self._cal=[]; self._ready=False; self._mu0=None; self._Sinv=None
        self._mu_r=None; self._var_r=None; self._v1=None
        self._probe=[]; self._recal=False; self._lmh=1.0
        self._Xp=None; self._Gp=None; self._lam=None; self._handover=False
        self._probed=False; self._closure=None; self._lam_hi=None

    def _flat(self):
        return torch.cat([p.data.reshape(-1) for p in self.params]).cpu().float()
    def _flat_grad(self):
        return torch.cat([p.grad.data.reshape(-1).cpu().float() if p.grad is not None
                          else torch.zeros(p.numel()) for p in self.params])
    def _apply(self, d):
        i=0
        for p in self.params:
            n=p.numel(); p.data.add_(d[i:i+n].reshape(p.shape).to(p.device)); i+=n
    def set_loss(self, value):
        """Current minibatch loss, already computed by the caller.
        Makes rho free: no extra forward pass."""
        self._last_loss=float(value)

    def set_closure(self, fn):
        """fn() -> loss. Enables the one-off first-step curvature probe."""
        self._closure=fn

    def _closure_value(self):
        with torch.no_grad():
            return self._closure()

    def _metric_probe(self, G, Mh):
        """lambda_max(M H) via the symmetric M^{1/2} H M^{1/2}.

        For preconditioned descent X <- X - lr M grad L, stability requires
        rho(I - lr M H) < 1, i.e. lr * lambda_max(M H) < 2. MH is not symmetric
        but shares its spectrum with M^{1/2} H M^{1/2}, so probing along
        d = M^{1/2} u for unit u and measuring ||M^{1/2} dG||/eps estimates the
        leading PRECONDITIONED curvature. The raw Hessian eigenvalue is the
        wrong quantity once M is present -- no Euclidean bound is used anywhere.
        """
        if self._closure is None: return None
        u=Mh*G
        nu=float(u.norm())
        if nu<1e-12: return None
        u=u/nu
        d=Mh*u                                  # M^{1/2} u
        nd=float(d.norm())
        if nd<1e-12: return None
        eps=self.probe_eps
        self._apply(d*(eps/nd))
        for p in self.params:
            if p.grad is not None: p.grad.zero_()
        self._closure().backward()
        G2=self._flat_grad()
        self._apply(d*(-eps/nd))
        for p in self.params:
            if p.grad is not None: p.grad.zero_()
        lam=float((Mh*(G2-G)).norm())/(eps/nd)
        return lam if math.isfinite(lam) and lam>0 else None

    def _first_probe(self, G):
        if self._closure is None: return None
        gn=float(G.norm())
        if gn<1e-12: return None
        d=G/gn; eps=self.probe_eps
        self._apply(d*eps)
        for p in self.params:
            if p.grad is not None: p.grad.zero_()
        self._closure().backward()
        G2=self._flat_grad()
        self._apply(d*(-eps))
        for p in self.params:
            if p.grad is not None: p.grad.zero_()
        lam=float((G2-G).norm())/eps
        return lam if math.isfinite(lam) and lam>0 else None

    def _update_lam(self, X, G):
        """C* curvature tracking by PROBE, not by trajectory secant.

        The secant ||dG||/||dX|| is only valid when dX is an unbraked step.
        Under the gamma controller dX is shrunk while dG is not, so the ratio
        inflates: measured lambda = 6065 during controlled steps versus ~36 for
        the same problem with no brake -- a 170x overestimate, which drove the
        cap to 3e-4 and throttled every step (R^2 0.99 -> 0.13 at lr=0.05).
        The secant was measuring the controller's own damping, not the loss
        curvature. A finite-difference probe along the gradient is independent
        of the step actually taken.
        """
        if self._closure is None:
            return
        # probe every step for the first 50, then every lam_interval:
        # at high lr curvature changes faster than a stale estimate tracks
        if self.step_n >= 50 and (self.step_n % self.lam_interval) and self._lam is not None:
            return
        lam=self._first_probe(G)
        if lam:
            s=self.lam_smooth
            self._lam=lam if self._lam is None else s*self._lam+(1-s)*lam
            self._lam_hi=lam if self._lam_hi is None else max(0.98*self._lam_hi, lam)

    def _lr_now(self):
        if self.step_n < self.cal_steps: return self.lr*self.warm_scale
        t=(self.step_n-self.cal_steps+1)/self.warm_ramp
        return self.lr*min(1.0, self.warm_scale+(1-self.warm_scale)*t)

    def _calibrate(self):
        M=torch.stack(self._cal); mu0=M[:min(5,M.shape[0])].mean(0)
        var=((M-mu0)**2).sum(0)/max(M.shape[0]-1,1)
        lmax=float(var.max().clamp(min=1e-8))
        diag=var.clamp(min=lmax*0.01)+lmax*0.001
        self._mu0=mu0; self._Sinv=1.0/diag
        self._lmh=2.0/float(diag.min())
        self.theta=max(float((((M-mu0)**2)*self._Sinv).sum(1).median()),1e-12)
        self._ready=True

    def _roll(self,X):
        r=self.roll_rho
        if self._mu_r is None:
            self._mu_r=X.clone(); self._var_r=torch.ones_like(X)*float(X.var().clamp(min=1e-8)); return
        d=X-self._mu_r
        self._mu_r=self._mu_r+(1-r)*d
        self._var_r=r*self._var_r+(1-r)*d*d

    def _geo(self,X):
        if self._mu_r is not None:
            lam=self._var_r.clamp(min=float(self._var_r.max())*1e-3+1e-12)
            S=X-self._mu_r; GS=S/lam
        else:
            S=X-self._mu0; GS=S*self._Sinv
        E=float(S@GS); gX=2.0*GS
        return E, gX, float(gX.norm())+1e-12

    def _gain(self,E,M):
        th=self.theta
        if self.mode=="E":
            return E/(E+th+1e-12)
        if self.mode in ("unified","friction"):
            A=M/math.sqrt(max(E,1e-12))
            kn=math.tanh(self.beta*(self._lmh/(A*A+1e-12)))
            Eu=E*(1.0+kn)
            return Eu/(Eu+th+1e-12)
        if self.mode in ("robust","adversarial"):
            q=E+self.m_adv*M
            return q/(q+th+1e-12)
        if self.mode=="ext7":
            return None
        raise ValueError(self.mode)

    def step(self):
        X=self._flat(); F=-self._flat_grad(); lr=self._lr_now()
        if self._v1 is None: self._v1=torch.zeros(len(X))
        if not self._ready:
            # C* BOUND ON THE UNGATED WINDOW.
            # For the first cal_steps the controller does not exist -- these
            # were plain SGD steps at full lr. Traced at lr=0.5: loss
            # 33 -> 206 -> 2.3e6 -> 2.3e21 -> inf by step 5, all ready=False.
            # C* = {lr*lambda_max = 2} is the classical stability boundary;
            # staying inside it needs no calibration and no schedule.
            self._cal.append(X.clone())
            if len(self._cal)>=self.cal_steps: self._calibrate()
            if self.cstar:
                self._update_lam(X, -F)
                lam_c=self._lam_hi or self._lam
                if lam_c and lam_c>0:
                    lr=min(lr, 2.0*self.c_safety/lam_c)
            self._apply(lr*F); self.step_n+=1; return

        self._roll(X)
        E,gX,M=self._geo(X)
        if not self._recal and (self.step_n-self.cal_steps)>=self.recal_start:
            self._probe.append(E)
            if len(self._probe)>=self.recal_win:
                # theta sets where gamma reaches 0.5. With theta = median(E),
                # gamma ~ 0.5 at TYPICAL energy -- a permanent 2x step
                # reduction in calm training, unrelated to stability. Measured
                # gamma medians: 0.50 (DeepMLP), 0.69 (LinearModel), i.e. the
                # brake was always on. A high quantile puts gamma ~ 0 in normal
                # operation and lets it rise only on genuine anomaly.
                q=float(np.quantile(self._probe, self.theta_q))
                if q>1e-12: self.theta=q
                self._recal=True

        # ---------------- VECTOR VARIANT ----------------
        # COMMENSURATE CONTROL.
        #
        # The scalar law sets gamma = E/(E+theta) where E measures PARAMETER
        # DISPLACEMENT, but gamma acts on the GRADIENT STEP. Those are
        # different quantities with no fixed ratio (measured ||g_X||/||F||
        # drifting 1.4 -> 38.8 in six steps), so theta cannot be set correctly
        # and every previous fix bolted on a separate bound -- trust region,
        # lambda_max, Armijo -- instead of making the control commensurate.
        #
        # The commensurate quantity is the ratio of realised to predicted
        # improvement:
        #     rho = [L(X) - L(X+delta)] / <grad L, delta>
        # dimensionless, 1 when the local model is exact, < 1 when curvature is
        # worse than assumed, <= 0 when the step harms. It is in the same units
        # as the thing being controlled -- the step's effect on the loss -- so
        # the gain needs no calibration. It is also FREE: computed from the
        # PREVIOUS step's outcome, no extra forward pass.
        #
        #     gamma = clip(1 - rho, 0, 1)        engage exactly as the model fails
        #     radius <- radius * {2 if rho>0.75 ; 0.5 if rho<0.25 ; 1 otherwise}
        if self.vector:
            G=-F
            L_now=float(self._last_loss) if self._last_loss is not None else None

            # --- commensurate ratio from the previous step (free) ---
            if (self._prev_L is not None and self._prev_pred is not None
                    and abs(self._prev_pred)>1e-12 and L_now is not None):
                rho=(self._prev_L-L_now)/self._prev_pred
            else:
                rho=1.0
            self._rho=rho
            g=float(min(max(1.0-rho,0.0),1.0))          # commensurate gain
            self._g=g

            # --- adapt the metric radius on the same ratio ---
            if self._radius is None:
                self._radius=lr
            elif rho>0.75: self._radius=min(self._radius*2.0, lr)
            elif rho<0.25: self._radius=max(self._radius*0.5, 1e-8)

            # --- diagonal metric M from the gradient second moment ---
            self._v2=(self.beta2*self._v2+(1-self.beta2)*G*G) if self._v2 is not None \
                     else (1-self.beta2)*G*G
            t2=self.step_n+1
            v2h=self._v2/(1-self.beta2**t2)
            Minv_half=(v2h.sqrt()+self.eps_pc).sqrt()
            Mh=1.0/Minv_half
            MF=(Mh*Mh)*F                                 # M F

            # --- canonical rank-1 correction, Euclidean projection (Rule 2) ---
            lam_v=self._var_r.clamp(min=float(self._var_r.max())*1e-3+1e-12)
            S_v=X-self._mu_r
            gX_v=2.0*S_v/lam_v
            ghat=gX_v/(float(gX_v.norm())+1e-12)
            proj=float(torch.dot(MF,ghat))
            Fe=(1.0-g)*(MF-g*max(proj,0.0)*ghat)

            self._v1=self.beta1*self._v1+(1-self.beta1)*Fe
            t=self.step_n+1
            delta=self._v1/(1-self.beta1**t)

            # --- metric trust region at the adapted radius ---
            dm=float(Minv_half*delta.norm()) if delta.dim()==0 else float((Minv_half*delta).norm())
            lim=self._radius*float((Mh*F).norm())
            if dm>lim>0:
                delta=delta*(lim/dm); self._tr_hit+=1

            # record the prediction this step makes, for next step's rho
            self._prev_pred=float(torch.dot(G,-delta))    # predicted decrease
            self._prev_L=L_now

            if torch.isfinite(delta).all(): self._apply(delta)
            self.step_n+=1; return
        # ------------- end vector variant -------------

        gdir=gX/M
        if self.mode=="adversarial":
            F=F+self.m_adv*gdir
        proj=float(torch.dot(F,gdir))

        if self.mode=="ext7":
            cos_p=max(proj/(float(F.norm())+1e-12),0.0)
            c=cos_p*(E/(self.theta+1e-12))
            g_t=c/(c+self.theta_u+1e-12)
        else:
            g_t=self._gain(E,M)
        # HANDOVER: gamma previously started at 0 and rose at u_rate, leaving
        # ~1/u_rate steps unprotected. Initialise from the margin to C*.
        if self.cstar and not self._handover:
            self._handover=True
            if self._lam and self._lam>0:
                s=lr*self._lam/2.0
                if s>1: self._g=float(np.clip(1.0-1.0/s,0.0,0.99))
        dg=g_t-self._g
        if dg<0: dg=max(-self.u_rate,dg)
        self._g+=dg; g=self._g

        Fe=(1.0-g)*(F-g*max(proj,0.0)*gdir)
        self._v1=self.beta1*self._v1+(1-self.beta1)*Fe
        t=self.step_n+1
        # C* CAP on the controlled step: active only outside the safe region
        if self.cstar:
            self._update_lam(X, -F)
            lam_c=self._lam_hi or self._lam
            if lam_c and lam_c>0:
                lr=min(lr, 2.0*self.c_safety/lam_c)
        delta=lr*(self._v1/(1-self.beta1**t))
        if self.mode=="friction":
            delta=delta/(self.xi_base*(1.0+g))
        if torch.isfinite(delta).all(): self._apply(delta)
        self.step_n+=1

    def zero_grad(self,set_to_none=False):
        for p in self.params:
            if p.grad is not None:
                if set_to_none: p.grad=None
                else: p.grad.zero_()
    @property
    def gamma(self): return self._g
