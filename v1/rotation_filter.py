"""Controller-only whole-coast rotation allowance with explicit model selection."""

import json
from pathlib import Path

import numpy as np

from env.arm_qp import ObjectConstraint
from env.safety import finite_vector
from coast_envelope import WholeCoastEnvelope
from run_io import environment_digest, sha256_file
from filters import SafetyFilter,project_command


def rotation_h(d,delta,velocity,mu,parameters,envelope):
    v = finite_vector(velocity,2,'planar velocity')
    if not np.all(np.isfinite([d,delta])) or delta<0:
        raise ValueError('finite distance and nonnegative safety offset required')
    return float(d-delta-envelope.edge_upper(v,mu)-parameters.tau_eff*max(v[0],0.))


def rotation_rate_bound(d,delta,speed_cap,mu,parameters,envelope):
    """Exact piecewise scalar inequality at conservative planar speed cap.

    K*max(u_x+b,0)+T*max(u_x,0)<=C. For C<0 no velocity is feasible;
    caller reports that state instead of inventing a restorative safety claim.
    """
    if not np.all(np.isfinite([d,delta,speed_cap,mu])) or min(speed_cap,mu)<=0 or delta<0:
        raise ValueError('finite positive speed/friction and nonnegative delta required')
    b = envelope.rho*envelope.projected_rate_cap
    K = (speed_cap+b)/(2*mu*envelope.g)+envelope.k*envelope.tau_h
    C = d-delta-envelope.k*envelope.eps-envelope.rho*min(envelope.theta_budget,2.)
    if C<0:
        return None
    if C<K*b:
        return float(C/K-b)
    return float((C-K*b)/(K+parameters.tau_eff))


class RotationSafetyFilter(SafetyFilter):
    """Reuse original public-state/privacy/contact/QP interface and oracle setup."""

    def __init__(self,candidate_path,candidate_sha256,*,mode='coast',oracle=False,research=False,approved=False,config=None):
        if mode not in ('coast','oracle'):
            raise ValueError('rotation adapter is only for coast/oracle modes')
        if not (research or approved):
            raise ValueError('unadopted model requires explicit research=True or approved adoption')
        path = Path(candidate_path)
        if sha256_file(path)!=candidate_sha256:
            raise ValueError('whole-coast candidate hash changed')
        self.envelope = WholeCoastEnvelope(**json.loads(path.read_text())['parameters'])
        self.candidate_sha256,self.research = candidate_sha256,bool(research)
        super().__init__(mode,config,oracle=oracle)
        if (self.parameters.eps,self.parameters.tau_h,self.parameters.k)!=(self.envelope.eps,self.envelope.tau_h,self.envelope.k):
            raise ValueError('original calibration differs from candidate parent')

    def filter(self,state,u_nominal):
        # This retains the existing validation, hidden-field guard, explicit
        # oracle channel and robot contact geometry; only the scalar bound changes.
        _,info = super().filter(state,u_nominal)
        u = finite_vector(u_nominal,2,'nominal command').copy()
        u *= min(1.,self.cap/max(np.linalg.norm(u),np.finfo(float).tiny))
        h = rotation_h(info['d'],self.delta,np.asarray(state['velocity'])[:2],self.mu_hat,self.parameters,self.envelope)
        bound = rotation_rate_bound(info['d'],self.delta,self.cap,self.mu_hat,self.parameters,self.envelope)
        feasible_state = bound is not None
        if bound is None:
            bound = -self.cap-self.config['velocity_floor']
        info.update(frozen_h_before=info['h_before'],h_before=h,bound=bound,
            active=False,object_constraint=None,barrier_state_feasible=feasible_state,
            controller_bound_model='whole_coast_rotation',candidate_sha256=self.candidate_sha256,
            research_candidate=self.research,uncontrollable=bool(not info['contact_guard'] and h<0))
        applied = u.copy()
        if not info['contact_guard']:
            info['status'] = 'separated_no_object_authority'
        elif bound<self.cap or h<0:
            applied,feasible = project_command(u,bound,self.cap)
            info.update(active=True,object_constraint=ObjectConstraint(np.array([1.,0.]),bound),
                feasible_speed_ball=bool(feasible and feasible_state),
                status='projected' if feasible and feasible_state else 'below_rotation_margin')
        self.previous_applied = applied.copy()
        return applied,info

