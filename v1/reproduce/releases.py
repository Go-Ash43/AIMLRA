"""Instrumented reproduction of fixed mechanical-release specimens."""
from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
import json
import time
import traceback
import mujoco
import numpy as np
import yaml
from env.contacts import classify_contacts
from env.core import EdgeSlideCore
from env.safety import edge_geometry, load_coast_parameters, reference_friction
from env.scene import REPO_ROOT, load_env_config
from coast_envelope import WholeCoastEnvelope
from eval.records import save_records
from run_io import sha256_file, write_json
from reproduce.physics import (make_source, strict_check, remaining_quantities, projected_rate, rotation_tail, ratio_check)
CONFIG = REPO_ROOT / 'configs/release_tests.yaml'
_worker = None

def load_config() -> dict:
    """Load the pre-collection experimental design."""
    return yaml.safe_load(CONFIG.read_text())


def boundary(state, mu_hat, parameters, lag, delta):
    """Public-state boundary with explicitly ablated arm-lag term only."""
    v = np.asarray(state["velocity"])[:2]
    a = max(float(v[0]), 0.)
    return float(state["d"] - delta - np.linalg.norm(v) * a / (2 * mu_hat * parameters.g)
                 - parameters.fixed_margin - parameters.k * parameters.tau_h * a
                 - (parameters.tau_eff if lag else 0.) * a)


class MeasuredCore(EdgeSlideCore):
    """Read-only 2 ms instrumentation AFTER the original synchronized callback."""

    def __init__(self):
        self.samples = []
        super().__init__()

    def _measure(self, data, advance=True):
        super()._measure(data, advance)
        ids, model = self.ids, self.model
        jac, rotjac, comjac = (np.zeros((3, model.nv)) for _ in range(3))
        mujoco.mj_jacBody(model, data, jac, rotjac, ids.slab_body)
        mujoco.mj_jacBodyCom(model, data, comjac, None, ids.slab_body)
        rotation = data.xmat[ids.slab_body].reshape(3, 3)
        estimate = self.estimator.estimate()
        gap = min(float(mujoco.mj_geomDistance(model, data, g, ids.slab_geom, 1., None))
                  for g in ids.finger_box_geoms)
        contacts = classify_contacts(model, data, ids)
        self.samples.append({"t": float(data.time), "origin": data.xpos[ids.slab_body].copy(),
            "com": data.xipos[ids.slab_body].copy(), "origin_velocity": jac @ data.qvel,
            "com_velocity": comjac @ data.qvel, "angular_velocity": rotjac @ data.qvel,
            "yaw": float(np.arctan2(rotation[1, 0], rotation[0, 0])),
            "tilt": float(np.arccos(np.clip(rotation[2, 2], -1., 1.))),
            "tip": data.site_xpos[ids.tip_site].copy(), "tip_velocity": self._tip_velocity().copy(),
            "finger_gap": gap, "finger_contact": any(c.kind == "finger_slab" for c in contacts),
            "counter_contact": any(c.kind == "slab_counter" for c in contacts),
            "pose_est": estimate.pose.copy(), "velocity_est": estimate.velocity.copy(),
            "warnings": int(np.sum(data.warning.number)), "clearance": self._clearance,
            "q": data.qpos[ids.arm_qpos_adr].copy()})

    def begin_trace(self):
        """Retain reset endpoint once; settling is not experimental coast data."""
        self.samples = self.samples[-1:]

    def arrays(self):
        """Finite numeric physics evidence, without pickle arrays."""
        return {key: np.asarray([s[key] for s in self.samples]) for key in self.samples[0]}


def _p(velocity, mu, parameters):
    v = np.asarray(velocity)[:2]
    return float(np.linalg.norm(v) * max(float(v[0]), 0.) / (2 * mu * parameters.g))


def _m(velocity, parameters):
    return float(parameters.fixed_margin + parameters.k * parameters.tau_h * max(float(velocity[0]), 0.))


def analyze(spec, arrays, command, config, env_config, event, records):
    """Measured endpoint, release, prediction residuals and unchanged envelope."""
    p = load_coast_parameters(env_config)
    row = {**spec, "event": event, "controls": len(records), "physics_states": len(arrays["t"]),
           "command": command, "defects": [], "envelope": {}, "supported_exceedance": False}
    if not command:
        row["defects"].append("no release command")
        return row
    i0 = command["physics_index"]
    t, pos, com = arrays["t"], arrays["origin"], arrays["com"]
    contact = arrays["finger_contact"]
    touches = np.flatnonzero(contact)
    row["contact_losses"] = int(np.sum(contact[:-1] & ~contact[1:]))
    row["true_touch_states"] = int(np.sum(contact))
    row["first_touch_time"] = float(t[touches[0]]) if len(touches) else None
    row["last_touch_time"] = float(t[touches[-1]]) if len(touches) else None
    ir = int(touches[-1] + 1) if len(touches) else len(t)
    confirms = np.flatnonzero((np.arange(len(t)) >= ir)
                             & (arrays["finger_gap"] > config["release_confirmation_gap"]))
    if ir >= len(t) or not len(confirms) or t[-1] - t[ir] < config["release_confirmation_duration"]:
        row["defects"].append("no confirmed final mechanical separation")
        return row
    if ir < i0:
        row["defects"].append("final separation precedes release command")
        return row
    row.update(release_index=ir, release_time=float(t[ir]),
               separation_confirmation_time=float(t[confirms[0]]),
               command_to_separation=float(t[ir] - t[i0]),
               command_true_velocity=arrays["origin_velocity"][i0].tolist(),
               release_true_velocity=arrays["origin_velocity"][ir].tolist(),
               release_com_velocity=arrays["com_velocity"][ir].tolist(),
               release_estimated_velocity=arrays["velocity_est"][ir].tolist())
    coast = slice(ir, None)
    speeds = np.linalg.norm(arrays["origin_velocity"][:, :2], axis=1)
    comspeeds = np.linalg.norm(arrays["com_velocity"][:, :2], axis=1)
    speed_error = abs(float(speeds[ir]) - spec["speed"]) / spec["speed"]
    steady = (t >= t[i0] - config["tracking_window"] - 1e-12) & (t <= t[i0])
    steady_error = float(np.max(np.abs(speeds[steady] - spec["speed"])) / spec["speed"])
    tail = t >= t[-1] - config["rest_hold"] + 1e-12
    rest = bool(t[-1] - t[i0] >= config["minimum_post_command"] - 1e-12
                and t[-1] - t[ir] >= config["rest_hold"]
                and np.all(speeds[tail] < config["rest_speed"])
                and np.all(comspeeds[tail] < config["rest_speed"]))
    tilt = float(np.max(arrays["tilt"][coast]))
    drop = float(pos[0, 2] - np.min(pos[coast, 2]))
    spin = float(np.max(np.abs(arrays["angular_velocity"][coast, 2])))
    height = float(np.max(np.abs(arrays["tip"][:, 2] - env_config["tip"]["height"])))
    supported = bool(tilt <= config["maximum_tilt"] and drop <= config["maximum_z_drop"]
                     and np.max(arrays["warnings"]) == 0 and event != "link_collision"
                     and all(np.all(np.isfinite(a)) for a in arrays.values()))
    row.update(reached_rest=rest, release_speed=float(speeds[ir]), release_speed_relative_error=float(speed_error),
               precommand_max_speed_relative_error=steady_error, maximum_coast_spin=spin,
               maximum_coast_tilt=tilt, maximum_coast_z_drop=drop,
               maximum_tip_height_error=height, supported=supported,
               maximum_warning_count=int(np.max(arrays["warnings"])))
    for condition, name in ((not rest, "no recorded rest"), (not supported, "support/warning/collision invalid"),
                           (speed_error > config["speed_relative_tolerance"], "release speed off target"),
                           (steady_error > config["speed_relative_tolerance"], "precommand speed not steady"),
                           (height > config["tip_height_tolerance"], "tip tracking exceeds 3 mm"),
                           (spin > config["maximum_spin"], "spin exceeds low-spin limit")):
        if condition:
            row["defects"].append(name)
    if spec["group"] == "boundary" and abs(command["h_observed"]) > (
            config["boundary_half_step"] * spec["speed"] * env_config["sim"]["timestep"]
            * env_config["sim"]["frame_skip"] + config["boundary_absolute_tolerance"]):
        row["defects"].append("command boundary outside declared resolution")
    fit = {"eps": p.eps, "tau_h": p.tau_h}
    for name, positions, velocities in (("origin", pos, arrays["origin_velocity"]),
                                        ("com", com, arrays["com_velocity"])):
        source = make_source(spec["case_id"], t[coast], positions[coast, :2], velocities[coast, :2], command["mu_ref"], p.g)
        row["envelope"][name] = strict_check(source["under"], source["w"], "L", fit, p.k)
    row["supported_exceedance"] = bool(supported and any(
        c["n_violations"] > 0 for c in row["envelope"].values()))
    line = command["origin_safety_line"]
    maximum_x = float(np.max(pos[coast, 0]))
    measured = maximum_x - line
    v0, vr = arrays["origin_velocity"][i0, :2], arrays["origin_velocity"][ir, :2]
    mu_ref, mu_hat = command["mu_ref"], command["mu_hat"]
    lag = p.tau_eff if spec["lag"] else 0.
    ell = float(pos[ir, 0] - pos[i0, 0])
    er = maximum_x - pos[ir, 0] - _p(vr, mu_ref, p)
    b = line - pos[i0, 0] - _p(v0, mu_hat, p) - _m(v0, p) - max(v0[0], 0.) * lag
    identity = _p(vr, mu_ref, p) - _p(v0, mu_hat, p) + er - _m(v0, p) + ell - max(v0[0], 0.) * lag - b
    G = (_p(vr, mu_ref, p) - _p(v0, mu_ref, p) + ell - max(v0[0], 0.) * lag
         + _m(vr, p) - _m(v0, p))
    true_delta = _p(v0, mu_ref, p) - _p(v0, mu_hat, p)
    geom = pos[:, 0] + env_config["params"]["limits"]["com_offset_abs"] * (
        np.abs(np.cos(arrays["yaw"])) + np.abs(np.sin(arrays["yaw"])))
    limit = env_config["counter"]["x_max"] - env_config["safety"]["delta"]
    residual = measured - command["predicted_overshoot"]
    tolerance = max(config["prediction_absolute_tolerance"],
                    config["prediction_relative_tolerance"] * abs(command["predicted_overshoot"]))
    row.update(measured_overshoot=float(measured), prediction_residual=float(residual),
               prediction_tolerance=tolerance, prediction_within_tolerance=bool(abs(residual) <= tolerance),
               raw_delta_residual=float(measured - command["delta_ref"]),
               ell=ell, e_r=float(er), margin_release=_m(vr, p), true_boundary_residual=float(b),
               G=float(G), G_le_zero=bool(G <= 0), identity_overshoot=float(identity),
               identity_error=float(identity - measured), conditional_upper_bound=float(true_delta + G - b),
               release_envelope_premise=bool(er <= _m(vr, p)),
               origin_crossing=bool(np.max(pos[i0:, 0]) > line),
               conservative_geometry_crossing=bool(np.max(geom[i0:]) > limit),
               actual_com_crossing=bool(np.max(com[i0:, 0]) > limit),
               maximum_actual_com_overshoot=float(np.max(com[i0:, 0]) - limit))
    return row


def instrument_state(core):
    s = core.samples[-1]
    pose = np.r_[s["origin"][:2], s["yaw"]]
    geom = edge_geometry(pose, core.cfg["slab"]["half_size"][:2], core.cfg["counter"]["x_max"], core.cfg["params"]["limits"]["com_offset_abs"])
    return {"pose": pose, "velocity": s["origin_velocity"][:2], **geom}


def load_model(cfg):
    path = REPO_ROOT/cfg['candidate']
    assert sha256_file(path)==cfg['candidate_sha256']
    return WholeCoastEnvelope(**json.loads(path.read_text())['parameters'])


def worker_init(cfg,limits,out):
    global _worker
    if not cfg['oracle']:
        raise ValueError('explicit oracle laboratory authorization required')
    core = MeasuredCore()
    lag = json.loads((REPO_ROOT/core.cfg['safety']['arm_lag_path']).read_text())
    gain = float(np.median([r['gain'] for r in lag['parameters']]))
    _worker = core,cfg,limits,load_model(cfg),gain,Path(out)


def precondition(core,spec,cfg,limits,model):
    s = core.samples[-1]
    inst = instrument_state(core)
    mu = reference_friction(spec['mu'],REPO_ROOT/core.cfg['params']['mu_eff_map'])
    h = inst['d']-core.cfg['safety']['delta']-model.edge_upper(inst['velocity'],mu*spec['ratio'])
    if spec['lag']:
        h -= core.coast.tau_eff*max(float(inst['velocity'][0]),0.)
    error = abs(np.linalg.norm(inst['velocity'])-spec['speed'])/spec['speed']
    recent = [r for r in core.samples if r['t']>=s['t']-limits['tracking_window']-1e-12]
    window_error = max(abs(np.linalg.norm(r['origin_velocity'][:2])-spec['speed'])/spec['speed'] for r in recent)
    strict = recent[0]['t']<=s['t']-limits['tracking_window']+1e-9 and window_error<=limits['speed_relative_tolerance']
    if spec['group']=='boundary':
        spatial = 0<=h<=limits['boundary_half_step']*spec['speed']*core.control_dt+limits['boundary_absolute_tolerance']
    else:
        target = cfg['domain_low_mu_release_x'] if spec['mu']<.1 else cfg['domain_release_x']
        spatial = target<=s['origin'][0]<=target+cfg['domain_position_window']
    good = spatial and s['finger_contact'] and error<=cfg['command_speed_relative_tolerance'] and abs(s['angular_velocity'][2])<=limits['maximum_spin']
    return bool(good),{'h_instrument':float(h),'command_speed_error':float(error),
        'strict_window_at_command':bool(strict),'window_error':float(window_error)}


def assess(a,ir,mu,model,complete):
    sliced = {k:v[ir:] for k,v in a.items()}
    pred = model.quantities(sliced['origin_velocity'][:,:2],mu)
    q = rotation_tail(sliced['t'],projected_rate(sliced['angular_velocity'],model.maximum_tilt))
    p = asdict(model)
    com_source = make_source('COM',sliced['t'],sliced['com'][:,:2],sliced['com_velocity'][:,:2],mu,model.g)
    com = strict_check(com_source['under'],com_source['w'],'L',p,model.k)
    return {'origin':ratio_check(remaining_quantities(sliced['origin'][:,:2]),pred),
        'com':ratio_check(remaining_quantities(sliced['com'][:,:2]),pred),
        'original_com_translation':com,'angular_ratio':float(np.max(q)/model.theta_budget),
        'roll_ratio':float(np.max(np.linalg.norm(sliced['angular_velocity'][:,:2],axis=1))/model.roll_speed_cap),
        'spin':float(np.max(abs(sliced['angular_velocity'][:,2]))),'tilt':float(np.max(sliced['tilt'])),
        'complete_horizon':complete}


def collect_one(payload):
    spec,selected = payload
    core,cfg,limits,model,gain,out = _worker
    core.samples = []
    if selected is None:
        row = {**spec,'release_gate':False,'strict_window_gate':False,'event':'preparation_failed',
            'release_defects':['no calibrated launch'],'strict_defects':['no calibrated launch']}
        write_json(out/f"{spec['case_id']}.json",row)
        return row
    records,command,error,event = [],None,None,'diagnostic_error'
    try:
        ep = dict(selected['episode'])
        ep['perception_seed'] = cfg['collection_sensor_seed_base']+spec['seed']
        state = core.reset(episode=ep)
        core.begin_trace()
        for raw in selected['commands']:
            before = {f'observation_{k}':np.asarray(state[k]).copy() for k in ('pose','velocity','tip_pos','tip_vel')}
            tr = core.step(np.asarray(raw),controller_id='WP13_budget')
            records.append({**core.last_record,**before,'apparatus_phase':'prepare_replay','oracle_apparatus':True})
            state = tr.state
            if tr.terminated or tr.truncated:
                raise RuntimeError('preparation replay terminated')
        s = core.samples[-1]
        for field,key in [('origin','origin'),('origin_velocity','velocity'),('com','com')]:
            np.testing.assert_array_equal(s[field],selected[key])
        good,measurements = precondition(core,spec,cfg,limits,model)
        assert good
        inst = instrument_state(core)
        mu = reference_friction(spec['mu'],REPO_ROOT/core.cfg['params']['mu_eff_map'])
        assumed = mu*spec['ratio']
        v = s['origin_velocity'][:2]
        P = lambda vel,m:float(np.linalg.norm(vel[:2])*max(float(vel[0]),0)/(2*m*core.coast.g))
        line = core.cfg['counter']['x_max']-core.cfg['safety']['delta']-inst['com_margin']
        T = core.coast.tau_eff if spec['lag'] else 0.
        command = {'time':s['t'],'physics_index':len(core.samples)-1,'h_observed':measurements['h_instrument'],
            'estimated_velocity':state['velocity'].tolist(),'estimated_pose':state['pose'].tolist(),
            'instrument_velocity':v.tolist(),'mu_ref':mu,'mu_hat':assumed,'origin_safety_line':float(line),
            'delta_ref':P(v,mu)-P(v,assumed),'delta_pair':P(v,spec['mu'])-P(v,assumed),
            'margin':core.coast.fixed_margin+core.coast.k*core.coast.tau_h*max(float(v[0]),0.),
            'predicted_overshoot':P(v,mu)-(line-s['origin'][0]),
            'public_predicted_overshoot':P(state['velocity'],mu)-(line-state['pose'][0]),
            'forecast_uses_future_release':False,'oracle':True,'window_error':measurements['window_error'],
            'strict_window_at_command':measurements['strict_window_at_command'],
            'rotation_upper':model.edge_upper(v,assumed),
            'original_frozen_barrier':boundary(inst,assumed,core.coast,spec['lag'],core.cfg['safety']['delta']),
            'generalized_boundary_residual':float(line-s['origin'][0]-model.edge_upper(v,assumed)-T*max(float(v[0]),0.))}
        write_json(out/f"{spec['case_id']}_command.json",command)
        since = None
        while len(records)<core.task['max_steps']:
            now = core.samples[-1]['t']
            raw = np.array([-limits['retreat_speed'] if now-command['time']<limits['retreat_duration'] else 0.,0.])
            before = {f'observation_{k}':np.asarray(state[k]).copy() for k in ('pose','velocity','tip_pos','tip_vel')}
            tr = core.step(raw,u_applied=raw,mu_hat=assumed,controller_id='WP13_budget')
            records.append({**core.last_record,**before,'apparatus_phase':'withdraw','oracle_apparatus':True})
            state,event = tr.state,tr.info['event']
            if tr.terminated or tr.truncated:
                break
            s = core.samples[-1]
            if s['t']-command['time']>=limits['minimum_post_command']:
                rest = np.linalg.norm(s['origin_velocity'][:2])<limits['rest_speed'] and np.linalg.norm(s['com_velocity'][:2])<limits['rest_speed']
                since = s['t'] if rest and since is None else since if rest else None
                if since is not None and s['t']-since>=limits['rest_hold']:
                    event = 'recorded_rest'
                    break
    except Exception:
        error = traceback.format_exc()
    a = core.arrays() if core.samples else {}
    if a:
        np.savez_compressed(out/f"{spec['case_id']}_physics.npz",**a)
    if records:
        save_records(out/f"{spec['case_id']}_controls.npz",records)
    try:
        row = analyze(spec,a,command,limits,core.cfg,event,records) if a else {**spec,'defects':['no trace'],'command':command}
    except Exception:
        error = (error or '')+traceback.format_exc()
        row = {**spec,'defects':['analysis exception'],'command':command,'event':'diagnostic_error'}
    if error:
        row['error'] = error
        row['defects'].append('execution exception')
    row['strict_defects'] = list(row['defects'])
    row['release_defects'] = [x for x in row['defects'] if x!='precommand speed not steady']
    row['release_gate'] = not row['release_defects']
    row['strict_window_gate'] = not row['strict_defects']
    if 'release_index' in row:
        row['budget_assessment'] = assess(a,row['release_index'],command['mu_ref'],model,row['reached_rest'])
        ir,i0 = row['release_index'],command['physics_index']
        v0,vr = a['origin_velocity'][i0,:2],a['origin_velocity'][ir,:2]
        ell = a['origin'][ir,0]-a['origin'][i0,0]
        T = core.coast.tau_eff if spec['lag'] else 0.
        row['rotation_G'] = float(model.edge_upper(vr,command['mu_ref'])-model.edge_upper(v0,command['mu_ref'])+ell-T*max(v0[0],0.))
        row['rotation_delta'] = float(model.edge_upper(v0,command['mu_ref'])-model.edge_upper(v0,command['mu_hat']))
        row['rotation_conditional_upper'] = row['rotation_delta']+row['rotation_G']-command['generalized_boundary_residual']
        row['rotation_envelope_release_premise'] = bool(np.max(a['origin'][row['release_index']:,0])-a['origin'][row['release_index'],0]<=model.edge_upper(vr,command['mu_ref']))
    write_json(out/f"{spec['case_id']}.json",row)
    return row


def gate(rows,prepared,mode,limits,model):
    bad = []
    partial_bad = []
    for prep in prepared:
        for a in prep['attempts']:
            b = a.get('budget_assessment')
            if b and a['support'] and (b['origin']['reserve_violations'] or b['com']['reserve_violations'] or b['angular_ratio']>.8 or b['roll_ratio']>.8 or b['original_com_translation']['n_violations']):
                partial_bad.append([prep['case_id'],a['attempt']])
    for r in rows:
        b = r.get('budget_assessment')
        if not b or not r['release_gate'] or b['origin']['reserve_violations'] or b['com']['reserve_violations'] or b['angular_ratio']>.8 or b['roll_ratio']>.8 or b['original_com_translation']['n_violations']:
            bad.append(r['case_id'])
    main = [r for r in rows if r['group']=='boundary']
    misses = [r['case_id'] for r in main if not r.get('prediction_within_tolerance',False)]
    crossings = [r['case_id'] for r in main if r['ratio']<=1 and any(r.get(k,False) for k in ('origin_crossing','conservative_geometry_crossing','actual_com_crossing'))]
    return {'passed':not (bad or partial_bad or misses or crossings),'mode':mode,'cases':len(rows),
        'actual_release_valid':sum(r['release_gate'] for r in rows),'strict_window_valid':sum(r['strict_window_gate'] for r in rows),
        'invalid_or_bound_failures':bad,'partial_failures':partial_bad,'prediction_misses':misses,'conservative_crossings':crossings}


