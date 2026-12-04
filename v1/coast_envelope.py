"""Empirical whole-coast allowance for bounded object rotation."""

from dataclasses import dataclass, asdict
import numpy as np

@dataclass(frozen=True)
class WholeCoastEnvelope:
    eps:float
    tau_h:float
    k:float
    g:float
    com_offset_abs:float
    maximum_tilt:float
    maximum_spin:float
    roll_speed_cap:float
    theta_budget:float

    def __post_init__(self):
        if not np.all(np.isfinite(list(asdict(self).values()))) or min(asdict(self).values())<0 or self.k<1 or self.g<=0:
            raise ValueError('invalid whole-coast parameters')

    @property
    def rho(self):
        return np.sqrt(2)*self.com_offset_abs

    @property
    def projected_rate_cap(self):
        return self.maximum_spin+np.sin(self.maximum_tilt)*self.roll_speed_cap

    def quantities(self,velocity,assumed_mu):
        v = np.asarray(velocity,dtype=float)
        if v.ndim!=2 or v.shape[1]!=2 or not np.all(np.isfinite(v)) or not np.isfinite(assumed_mu) or assumed_mu<=0:
            raise ValueError('finite velocity(n,2) and positive friction hypothesis required')
        speed = np.linalg.norm(v,axis=1)
        normals = np.array([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]])
        perturbation = self.rho*self.projected_rate_cap
        s = speed+perturbation
        weights = np.column_stack((s,np.maximum(v@normals.T+perturbation,0.)))
        original_weights = np.column_stack((speed,np.maximum(v@normals.T,0.)))
        base = speed[:,None]*original_weights/(2*assumed_mu*self.g)
        rotation = self.rho*np.array([self.theta_budget,*([min(self.theta_budget,2.)]*4)])
        upper = s[:,None]*weights/(2*assumed_mu*self.g)+self.k*(self.eps+self.tau_h*weights)+rotation
        return {'upper':upper,'base':base,'correction':upper-base}

    def edge_upper(self,velocity,assumed_mu):
        return float(self.quantities(np.asarray(velocity,dtype=float)[None,:2],assumed_mu)['upper'][0,1])


