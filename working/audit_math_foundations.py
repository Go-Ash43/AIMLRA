"""Check report equations numerically against the unchanged implementations; no evaluation or training."""
import json
from pathlib import Path
import numpy as np
import torch

import edgeslide_ext
from edgeslide_ext.bound_geometry import _setup,threshold
from rotation_filter import rotation_rate_bound
from friction_estimator import FrictionEstimator
from mppi import cost_weights
from ppo_policy import PPOPolicy


def audit():
    env,parameters,envelope=_setup()
    b=envelope.rho*envelope.projected_rate_cap
    fixed=envelope.k*envelope.eps+envelope.rho*min(envelope.theta_budget,2.)
    branch_checks=0;threshold_checks=[]
    for mu in [.05,.06,.08,.10,.20]:
        for cap in [.1,.5]:
            kr=(cap+b)/(2*mu*envelope.g)+envelope.k*envelope.tau_h
            for fraction in [-.25,0.,.25,1.,2.]:
                d=env['safety']['delta']+fixed+fraction*kr*b
                cr=d-env['safety']['delta']-envelope.k*envelope.eps-envelope.rho*min(envelope.theta_budget,2.)
                expected=None if cr<0 else cr/kr-b if cr<kr*b else (cr-kr*b)/(kr+parameters.tau_eff)
                actual=rotation_rate_bound(d,env['safety']['delta'],cap,mu,parameters,envelope)
                if expected is None:assert actual is None
                else:np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-14)
                branch_checks+=1
        cap=env['task']['max_tip_speed']
        kr=(cap+b)/(2*mu*envelope.g)+envelope.k*envelope.tau_h
        dstar=env['safety']['delta']+fixed+kr*b
        actual=threshold(mu,0.,env=env,parameters=parameters,envelope=envelope)
        np.testing.assert_allclose(actual['clearance_d_threshold_mm'],1000*dstar,rtol=0,atol=.0002)
        threshold_checks.append(dict(mu=mu,derived_clearance_mm=1000*dstar,
          derived_overhang_mm=1000*(env['slab']['half_size'][0]-env['params']['limits']['com_offset_abs']-dstar)))
    costs=np.array([0.,1.,3.,np.inf]);temperature=.15
    expected=np.zeros(4);expected[:3]=np.exp(-(costs[:3]-costs[:3].min())/temperature);expected/=expected.sum()
    np.testing.assert_allclose(cost_weights(costs,temperature),expected,rtol=0,atol=1e-15)
    estimator=FrictionEstimator();prior=estimator.prior.copy()
    for n in range(18):
        t=n*.04
        estimator.update(dict(t=t,velocity=np.array([.5-.6*t,0.,0.]),contact=False))
    samples=np.array(estimator._samples)
    fit=samples[samples[:,0]>=samples[0,0]+estimator.config.transient_seconds-1e-12]
    tt=fit[:,0]-fit[:,0].mean();ss=fit[:,1]-fit[:,1].mean()
    slope=(tt@ss)/(tt@tt);residual=ss-slope*tt
    duration=float(fit[-1,0]-fit[0,0]);n=len(fit)
    neff=max(2.,min(float(n),duration/estimator.config.correlation_time))
    variance=(residual@residual)/((n-2)*(tt@tt))*n/neff
    measurement=-slope/estimator.config.gravity
    sigma=np.sqrt(variance/estimator.config.gravity**2+estimator.config.likelihood_sigma_floor**2)
    ll=-.5*((estimator.grid-measurement)/sigma)**2
    like=(1-estimator.config.likelihood_contamination)*np.exp(ll-ll.max())+estimator.config.likelihood_contamination
    expected=prior*like;expected/=expected.sum()
    estimator.update(dict(t=.72,velocity=np.array([.068,0.,0.]),contact=True))
    assert len(estimator.segments)==1
    np.testing.assert_allclose(estimator.posterior,expected,rtol=0,atol=1e-15)
    np.testing.assert_allclose(estimator.segments[0]['mu_measurement'],measurement,rtol=0,atol=1e-15)
    np.testing.assert_allclose(estimator.segments[0]['sigma_mu'],sigma,rtol=0,atol=1e-15)
    policies=[]
    for seed in (12100,12101,12102):
        with PPOPolicy(edgeslide_ext.V1_ROOT/'policies'/f'seed_{seed}') as policy:
            model=policy.model
            assert type(model.policy).__name__=='ActorCriticPolicy' and not model.policy.squash_output
            assert model.normalize_advantage and model.clip_range_vf is None
            with torch.no_grad():
                dist=model.policy.get_distribution(torch.zeros((1,policy.observation_size)))
                action=dist.distribution.mean+.1
                computed=dist.log_prob(action).item()
                mean=dist.distribution.mean.numpy().astype(float);std=dist.distribution.stddev.numpy().astype(float)
                values=action.numpy().astype(float)
                expected=float(np.sum(-.5*((values-mean)/std)**2-np.log(std)-.5*np.log(2*np.pi)))
                np.testing.assert_allclose(computed,expected,rtol=0,atol=5e-6)
                evaluated,_=model.predict(np.zeros(policy.observation_size,dtype=np.float32),deterministic=True)
                np.testing.assert_array_equal(evaluated,np.clip(mean[0].astype(np.float32),-1,1))
            policies.append(dict(policy_seed=seed,actor_class=type(model.policy).__name__,squash_output=False,
              normalize_advantage=True,value_clipping=False,normalization_epsilon=policy.normalization.epsilon,
              normalized_observation_clip=policy.normalization.clip_obs,gaussian_log_density_verified=True,
              deterministic_clipped_mode_verified=True))
    return dict(rotation_bound_branch_checks=branch_checks,derived_geometry_thresholds=threshold_checks,
      mppi_weight_equation_verified=True,friction_fit_and_posterior_equations_verified=True,
      checkpoint_parameterization=policies,source_parameters_changed=False,training_performed=False,
      note='Synthetic arithmetic checks and checkpoint inspection; no new task episodes or independent performance trials.')


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    result=audit();args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
