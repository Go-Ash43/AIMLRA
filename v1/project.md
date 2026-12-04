# Edge-slide placement with empirical coast safety

This project studies contact manipulation near a support boundary: a simulated Franka Panda pushes a rectangular slab toward a counter edge, aiming to leave its leading edge overhanging by 30–50 mm without dropping the slab or colliding the robot. It compares scripted, model predictive path integral (MPPI), and trained proximal policy optimization (PPO) proposals, with distance, coast, adaptive-friction, and rollout-to-rest safety adapters. The central question is whether accounting for motion after contact loss improves the balance between placement completion and falls under uncertain friction and center of mass (COM).

The principal implemented contributions are a common full-arm simulation and public-observation contract for every controller, a calibrated translation/rotation coast allowance coupled to an object constraint in the arm QP, and fixed-cohort evaluation with preserved PPO checkpoints and explicit outcome accounting.

The evidence supports a conditional empirical safety model and a reproducible controller comparison. It does not establish guaranteed safe manipulation. In the main MPPI comparison, adaptive-coast filtering records 0/80 falls but only 15/80 successes; the privileged friction reference achieves 75/80 successes with 0/80 falls. With PPO, the same adaptive adapter reduces pooled OOD falls from 20/90 to 3/90 but also reduces pooled overall success from 134/240 to 54/240 and introduces 8/150 ID falls. These tradeoffs and the large variation between trained policies are central results.

## Task, simulator, and information boundary

The authoritative simulation and task logic are in [env/core.py](env/core.py), with geometry in [env/scene.py](env/scene.py), parameters in [configs/env.yaml](configs/env.yaml), and a bundled [Panda model](assets/franka_emika_panda/panda.xml). The scene contains a horizontal counter, an overhead cabinet obstacle, the seven-joint arm with closed fingers, and a free rigid slab. The fingers push rather than grasp the slab. Counter coordinates are x ∈ [−0.2, 0.8] m and y ∈ [−0.4, 0.4] m; the slab dimensions are 0.18 × 0.12 × 0.025 m. Cabinet underside heights are 0.66, 0.72, and 0.80 m. The fixed desired fingertip height is 0.015 m.

MuJoCo uses a 0.002 s physics step, `implicitfast` integration, elliptic friction cones, and 20 physics steps per 0.04 s control interval (25 Hz). Slab–counter contacts use three-dimensional contact constraints (`condim=3`). Nominal slab mass and pair friction are 0.8 kg and 0.35, with randomized values supplied only through the environment. Physics, geometric sampling, perception noise, and controller sampling have separate deterministic random streams in [env/episodes.py](env/episodes.py).

An action requests planar fingertip velocity u = (u_x, u_y), in m/s. The core enforces ||u||₂ ≤ 0.5 m/s and limits changes in the nominal command to 3 m/s². An explicit safety-filter override may bypass that nominal acceleration limiter while retaining the speed cap. All methods retain the arm QP and checked physics loop; an “unfiltered” proposal therefore still uses constrained robot control.

The public state contains noisy filtered slab x, y, yaw and planar/yaw velocity; known fingertip position and velocity; arm joint positions; cabinet height; conservative edge clearance; overhang; minimum robot–cabinet clearance; the previous QP slack flag; target overhang; and timestamped inferred contact. It excludes actual friction, mass, COM offset, true object velocity, and true contact. Ordinary controllers and filters reject hidden fields. The Oracle adapter has an explicit evaluator channel supplying true effective friction to the safety filter only. Its MPPI planner remains nominal unless a friction-assumption sweep is requested.

Let x_e = 0.8 m, slab planar half-sizes (a,b) = (0.09,0.06) m, yaw ψ, and maximum body-frame COM coordinate offset c = 0.03 m. [env/safety.py](env/safety.py) implements

$$
o=x+a|\cos\psi|+b|\sin\psi|-x_e,
\qquad d=x_e-x-c(|\cos\psi|+|\sin\psi|).
$$

Overhang o is signed, including negative values while the slab is fully supported. The clearance d uses the worst allowed COM projection, rather than the actual episode COM. Success requires **true** overhang in [0.03,0.05] m and true planar slab speed below 0.01 m/s for 0.20 s. A fall is latched if actual COM height drops more than 0.03 m below its nominal height or actual COM x exceeds the counter edge by more than 0.005 m. Unexpected robot contacts terminate as `link_collision`; allowed finger–slab and slab–counter contacts do not. Event priority is collision, fall, success, then timeout. The control budget is 200 steps, or 8 s after reset settling. Thus success is a finite-horizon resting-placement test, without a subsequent long-duration stability trial.

## Implemented method

```mermaid
flowchart LR
  A[Full arm and slab physics] --> B[Noisy pose sensor and causal Kalman filter]
  A --> C[Known robot motion and delayed contact detector]
  B --> D[Public state]
  C --> D
  D --> E[Scripted / MPPI / frozen PPO proposal]
  D --> F[Optional friction posterior]
  F --> G[Optional object safety filter]
  E --> G
  G --> H[Joint velocity QP and servo targets]
  H --> A
  A --> I[Evaluator-only truth and outcome metrics]
```

### Contact physics and calibration

The Coulomb stopping-distance approximation is s₀ = ||v||²/(2μg), with g = 9.81 m/s². Toward a particular edge, its implemented counterpart is ||v|| max(v_n,0)/(2μg). These are approximate reference terms: rigid contact transients, small hops, rotation, and delayed robot response can add travel.

[configs/calibration.yaml](configs/calibration.yaml) declares 55 free-slide launches per cone: five pair-friction values {0.05,0.1,0.2,0.35,0.6}, three speeds {0.2,0.35,0.5} m/s, and directions {0°,45°,90°}, plus ten additional mass checks completing masses {0.3,0.8,1.5} kg at 0.5 m/s and 90°. Both cone configurations are preserved in [elliptic](data/reference/calibration_elliptic.json.gz) and [pyramidal](data/reference/calibration_pyramidal.json.gz) references, with their numerical trajectories. The cone experiments use their embedded recorded scene configurations, including unlocked fingers, while the main task locks the closed fingers. Runs with travel below 0.01 m remain recorded but are excluded from precision-dependent pooled comparisons. Physical validity and precision are separate criteria.

| Calibration quantity | Pyramidal | Elliptic |
| --- | ---: | ---: |
| Physically valid launches / planned | 55/55 | 55/55 |
| Precision-qualified launches / planned | 49/55 | 49/55 |
| Largest direction spread, % | 32.730 | 0.518 |
| Largest pooled effective-friction spread, % | 33.044 | 0.623 |
| Pooled-friction / mass-dependence checks | fail / pass | pass / pass |
| Constant-deceleration curvature check | fail | fail |

Spreads are (maximum−minimum)/mean among eligible samples, not confidence intervals. The elliptic model reduces directional variation in these measurements, but **neither cone passes the complete constant-deceleration acceptance gate**. A high linear-fit R² alone does not resolve this failure. The stored [effective-friction map](data/calibration/mu_eff_map.json) is a reference coefficient μ_ref = μ_pair × ratio(μ_pair), with linearly interpolated ratios and no extrapolation beyond [0.05,0.6]. It is used together with an empirical coast allowance; it is not a certified friction lower bound. The calibration summaries and the adopted map are separate stored inputs, and rerunning the cone comparison does not overwrite the adopted map.

The [coast measurements](data/reference/coast_measurements.npz) contain 256 fit coasts and 177 validation coasts. [reproduce/physics.py](reproduce/physics.py) computes remaining path length and maximum future advance along each of four counter-edge normals at every recorded state. For underprediction e relative to the Coulomb term, it fits a linear allowance ε + τ_h w and a constant alternative C, with nonnegative coefficients. ε is at least 0.00029 m; the fitted τ_h is 0.009738216 s and C is 0.004357729 m. Both are multiplied by k = 1.5. The adopted linear allowance therefore has a 0.435 mm fixed term and 0.014607324 s additional speed-dependent allowance. All 177 validation coasts satisfy both recorded alternatives; the worst underprediction/applied-allowance ratios are 0.657761 (linear) and 0.662395 (constant), below the specified 0.8 headroom limit. This comparison refits and checks preserved measurements rather than generating new coasts.

### Perception, friction estimation, and uncertainty

[env/perception.py](env/perception.py) adds independent Gaussian pose noise with standard deviations (0.003 m, 0.003 m, 2°) at each physics step. A six-state constant-velocity Kalman filter estimates (x,y,ψ,v_x,v_y,ω_z), with wrapped yaw residuals and a Joseph covariance update. It starts from a noisy pose and zero velocity, without true velocity initialization. Process acceleration spectral densities are (1,1,4) in the corresponding planar/yaw units.

The active [contact detector](env/contact_detector.py) predicts known-robot motion from joint positions, finger positions, and applied servo commands. It combines motion innovation with a fingertip deceleration rule using [stored calibration](data/calibration/contact_detector_deceleration.json), reporting the preceding physics interval with a source timestamp. Its delay is one 2 ms physics step; the coast controller additionally budgets a configured 20 ms perception allowance. The active detector is distinct from the geometric hysteresis used in controlled free-slide sensor replays.

Ten contact diagnostic episodes (seeds 23000–23009) each push at 0.3 m/s for 0.4 s, retreat at 0.2 m/s for 0.3 s, and continue to 1.2 s. At 30 control endpoints per episode, the [recorded contact validation](data/reference/contact.json.gz) gives:

| Target and prediction | TP | TN | FP | FN | Accuracy | Denominator |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Geometric contact; combined detector | 84 | 213 | 3 | 0 | 99.0% | 300 endpoints |
| Force >0.001 N; motion-innovation detector | 68 | 232 | 0 | 0 | 100.0% | 300 endpoints |

The force result also holds at the recorded 0.0001 N and 0.01 N sensitivity thresholds. The geometric score is at least 29/30 for every diagnostic episode. Endpoints within an episode are correlated; these are diagnostic accuracies, not independent manipulation success trials or hardware contact validation.

[friction_estimator.py](friction_estimator.py) fits deceleration to completed, non-overlapping free-slide segments using only filtered velocity, inferred contact, and time. After a 0.12 s transient exclusion, a segment needs more than 0.20 s and at least six samples, filtered speed >0.06 m/s, |spin| ≤0.5 rad/s, R² ≥0.35, and deceleration ≥0.05 m/s². The estimate μ_meas = −slope(speed)/g updates a 951-point grid on [0.05,1.0] at spacing 0.001. The prior places 0.2 extra probability mass at the lower endpoint; a 0.06 likelihood standard-deviation floor, 0.08 s correlation time, and 0.05 contamination mixture temper the update. The controller uses the posterior fifth percentile as μ_hat and logs posterior standard deviation. These are model-conditional posterior summaries; the fifth percentile is not a frequentist safety guarantee.

The [offline friction assessment](data/reference/friction_offline.json.gz) replays 55 measured elliptic slides with 20 sensor-noise repetitions (1,100 streams; noise seed 211000 + 1000×repetition + launch index). Its 100 friction-group/repetition trials combine distinct launches of the same fixed-friction specimen. At both two and three qualifying segments, 40/40 assessed trials have μ_hat ≤ μ_ref, contain μ_ref in the fifth-to-95th-percentile interval, and meet the information-gain threshold 0.01. Those trials cover only μ_pair ∈ {0.05,0.1}; all 60 trials at {0.2,0.35,0.6} have insufficient data. This controlled evidence does not validate fast adaptation in the task: the verified main trajectories contain at most one accepted segment per N2/N3 episode, and μ_hat remains **0.05 throughout all 80 N2 and 240 N3 episodes**. N2 accepts a segment in 1/80 episodes and N3 in 15/240. No matched fixed-0.05 rotation-filter ablation isolates an online-learning benefit.

The high-friction evidence gap has an identifiable duration bottleneck. An instrumented replay of the unchanged estimator on all 1,100 prescribed sensor streams reproduces the 100 reference trial records exactly. Every rejected candidate segment at the three higher frictions is classified as `insufficient_duration_or_samples`, before the deceleration-fit and likelihood checks:

| Pair friction | Trials / sensor streams | Accepted segments | Rejected candidate segments | Longest post-transient fitting window (ms) |
| --- | ---: | ---: | ---: | ---: |
| 0.20 | 20 / 220 | 0 | 279 | 182 |
| 0.35 | 20 / 220 | 0 | 268 | 86 |
| 0.60 | 20 / 220 | 0 | 252 | 24 |

Candidate segments are the estimator's contiguous eligible intervals; a noisy launch can produce several, so these counts are neither independent samples nor task outcomes. Diagnostics use the public `FrictionEstimator.rejections` records from the same streams generated by [reproduce/friction.py](reproduce/friction.py). The implementation discards the first 120 ms and requires more than 200 ms of fitting data, implying more than 320 ms of uninterrupted eligibility. For comparison, the ideal Coulomb time to slow from the tested maximum 0.5 m/s to the eligibility floor 0.06 m/s is (0.5−0.06)/(μg): about 224, 128, and 75 ms at these three friction values. This approximation explains the duration mismatch; the replayed fitting windows above provide the direct implementation evidence. Diagnosing the rejection cause does not establish high-friction estimator accuracy. Closing that validation gap requires a separately evaluated observation/estimation protocol capable of using the shorter slides, without treating relaxed acceptance thresholds as validation evidence.

### Planning, safety adapters, and arm control

[planning_model.py](planning_model.py) builds a separate approximate MuJoCo model from public object and fingertip state. It substitutes a translating pusher for the articulated arm, nominal mass 0.8 kg, nominal pair friction 0.35, zero COM offset, and a first-order response approximation. It does not clone the true hidden physics state. The model step is 0.01 s, with a 0.04 s command period. [MPPI](mppi.py) samples 128 action sequences over 25 control intervals (1 s horizon), with four rollout threads, temperature 0.15, correlated noise coefficient 0.8, and velocity noise standard deviations (0.14,0.025) m/s. Costs penalize band error, edge risk, effort, contact gap, lateral alignment, speed, and predicted falls; terminal costs receive multiplier 4. The complete weights are in [configs/mppi.yaml](configs/mppi.yaml).

The [arm response measurements](data/reference/arm.json.gz) fit motions at 0.1, 0.3, and 0.5 m/s and validate at 0.2 and 0.4 m/s. Interpolated gain/dead-time models achieve validation R² values 0.975812 and 0.991874, versus 0.945200 and 0.957565 for the unit-gain first-order alternative. The former passes the 0.95 threshold at both speeds; the latter does not. The empirical equivalent stop allowance is 0.017650044 s. Adding one 0.04 s control period and the 0.02 s perception allowance yields τ_eff = 0.077650044 s in the adopted controller. Free-space response validation alone is not a contact-release guarantee; the separate release tests address that limitation.

For translational coast reasoning, the recorded scalar is

$$
h_{\mathrm{coast}}=d-\delta-k\epsilon
 -\left(\tau_{\mathrm{eff}}+k\tau_h\right)[v_x]_+
 -\frac{\|v\|[v_x]_+}{2\hat\mu g},
\qquad \delta=0.005\ \mathrm{m}.
$$

The main N1/N2/Oracle and N3 evaluations use the whole-coast rotation extension selected in [configs/controller_bound.json](configs/controller_bound.json), rather than treating this translational scalar as the final controller. In [coast_envelope.py](coast_envelope.py), let ρ = √2c, b_r = ρ(ω_max + sin(θ_max)ω_roll,max), s = ||v||+b_r, and w_x = [v_x+b_r]_+. The +x travel allowance is

$$
U_x(v,\hat\mu)=\frac{s w_x}{2\hat\mu g}
 +k(\epsilon+\tau_h w_x)
 +\rho\min(\Theta,2),\qquad
h_R=d-\delta-U_x-\tau_{\mathrm{eff}}[v_x]_+.
$$

The stored [rotation envelope](data/calibration/rotation_envelope.json) uses θ_max = 0.05 rad, ω_max = 0.5 rad/s, ω_roll,max = 3.896830089 rad/s, and integrated projected-angle budget Θ = 0.203867316 rad. The angular and roll budgets are recomputed from 1,202 selected coasts among 1,209 preserved inputs in [rotation measurements](data/reference/rotation_measurements.npz). The reference marks seven inputs unselected but does not record a per-input exclusion reason; their exclusion cannot be interpreted as random missingness. The numerical archive contains exactly 2,404 arrays: one time array and one angular-velocity array for each of the 1,202 selected coasts. The seven unselected entries have neither array prefixes nor archived trajectories. Their original exclusion causes therefore cannot be reconstructed from these inputs; the current release replays are distinct measurements and cannot supply the missing provenance. Envelope fitting is an empirical model construction, not an independent test on those same inputs.

[rotation_filter.py](rotation_filter.py) solves a piecewise scalar command inequality using the conservative speed cap, projects the proposal into its halfspace/speed-ball intersection, and passes the object inequality to the arm QP. The distance-only variant instead uses u_x ≤ 5(d−δ). Filter activation requires inferred contact or estimated fingertip–slab gap ≤0.02 m. A separated slab has no asserted object-control authority; infeasible margins and empty command intersections are explicitly flagged.

The joint-velocity [QP](env/arm_qp.py) tracks planar command, fingertip height, hand orientation, and posture, subject to joint position/velocity bounds and sphere–cabinet clearance inequalities. Object and arm constraints have nonnegative slacks penalized by 10³ and 10⁶, respectively. The object row is e_xᵀJ_xy q̇ − s_obj ≤ bound; the cabinet row is ∇hᵀJq̇+s_arm ≥−5h. Slacks are reported, so a filtered command is not equivalent to hard enforcement. Joint velocities are integrated into position-servo targets, ramped at physics rate, with gravity and velocity feedforward.

### Compared controllers

| Code | Proposal | Object safety adapter in the reported evaluation |
| --- | --- | --- |
| S0 | Scripted approach/push/stop logic | None |
| B1 | MPPI | None |
| B2 | MPPI | Distance constraint |
| B6 | MPPI | 25 candidate commands, rollout through withdrawal to rest for at most 2 s, using pair-friction lower assumption 0.05 |
| N1 | MPPI | Whole-coast rotation constraint, nominal mapped friction |
| N2 | MPPI | Same rotation constraint, causal friction posterior fifth percentile |
| Oracle | MPPI | Same rotation constraint, true mapped effective friction supplied to filter |
| B3 | Frozen trained PPO | None |
| B5 | Same frozen PPO | Distance constraint |
| N3 | Same frozen PPO | Rotation constraint and causal friction posterior, as N2 |

The exact factories are [eval/run_eval.py](eval/run_eval.py) and [eval/trained_ppo.py](eval/trained_ppo.py). No separate policy is retrained for B5 or N3. B6 runs on a smaller declared task cohort and must not be ranked as though it used the full main cohort.

### PPO training and checkpoint use

The preserved policies use the 25-component current-state observation from [configs/obs_spec.yaml](configs/obs_spec.yaml), without history stacking (`history_length=0`). Components comprise edge-relative slab x, y, cosine/sine yaw, planar/yaw velocity, overhang, fingertip position/velocity, seven joint positions, cabinet height, conservative edge clearance, link clearance, and slack flag. The contact inference is available to the external filter but is not an additional PPO observation component. The two policy outputs lie in [−1,1] and are scaled by 0.5 m/s before the common norm/rate limits. Evaluation uses deterministic inference and each checkpoint's frozen normalization statistics.

[configs/ppo.yaml](configs/ppo.yaml) and the per-seed training configurations in [recorded training measurements](data/reference/training_history.json.gz) specify:

| Setting | Value |
| --- | --- |
| Algorithm / implementation | PPO / Stable-Baselines3, CPU |
| Policy and value network hidden widths | 64, 64 |
| Training workers / rollout steps per worker | 4 / 128 |
| Target transitions | 2,000,000 per seed |
| Learning rate / minibatch / epochs | 0.0003 / 256 / 5 |
| Discount γ / GAE λ | 0.99 / 0.95 |
| PPO clip / target KL | 0.2 / 0.01 |
| Entropy / value coefficient / maximum gradient norm | 0.01 / 0.5 / 0.5 |
| Initial action log standard deviation | −2.302585093 (standard deviation 0.1) |
| Observation / reward normalization in training | enabled / enabled; both clip at 10 |
| Recorded configuration `checkpoint_steps` | 10,000 transitions |

The reward combines discounted progress toward 40 mm overhang, band-distance shaping, a per-step penalty, edge-depth and QP-intervention penalties, approach/first-contact shaping, a +30 success reward, and −100 fall/collision penalties; exact coefficients and terminal potential handling are in [env/core.py](env/core.py) and [configs/env.yaml](configs/env.yaml). Training reward is not a held-out safety metric.

| Policy seed | Environment seed | Preserved final transitions | Bundle |
| --- | ---: | ---: | --- |
| 12100 | 14100 | 2,000,484 | [12100](policies/seed_12100/bundle.json) |
| 12101 | 24100 | 2,000,088 | [12101](policies/seed_12101/bundle.json) |
| 12102 | 34100 | 2,000,384 | [12102](policies/seed_12102/bundle.json) |

The current training callback saves checkpoint pairs by elapsed wall time (default 180 s); it does not consume the `checkpoint_steps` field. These are the preserved final checkpoint/normalization pairs, selected by [policies/index.json](policies/index.json); the release does not perform a best-validation-checkpoint search. The original trained checkpoints were preserved; full training was not rerun. The three seeds are not identical-protocol independent training replicates: 12100 and 12101 combine recorded training under different reset contracts, with reset-sampling boundaries at 1,140,836 and 487,640 transitions, while 12102 has no such boundary. The current training runtime uses [nominal-geometry feasibility checks](training/feasible_reset.py), configured by [training_runtime.yaml](configs/training_runtime.yaml). Training anew with that runtime is a new experiment, rather than an exact regeneration of these mixed-protocol weights.

Learning curves generated by [reproduce/figures.py](reproduce/figures.py) use recorded completed-episode measurements and a moving mean of 100 episodes. Records beyond a committed resume point are excluded before concatenation. Their x-axis is cumulative training transitions; training success curves are not held-out evaluation, and they do not imply that training was rerun.

## Experimental protocol and statistical accounting

[configs/episodes.yaml](configs/episodes.yaml) defines train/validation/ID friction on [0.1,0.6] and low-friction OOD on [0.05,0.1]. All splits sample mass uniformly on [0.3,1.5] kg and each COM coordinate uniformly on [−0.03,0.03] m. Initial slab x is sampled on [0.48,0.55] m, y on [−0.06,0.06] m, with zero initial yaw and one of the three cabinet heights. Only nominal geometry is rejection-sampled for start and goal reachability; hidden physics is drawn once before any geometry retries. All 100 frozen validation/ID/OOD scenes record acceptance on their first geometry attempt. Static reachability does not prove a collision-free connecting trajectory.

| Cohort | Episode seeds | Unique scenes | Controllers / repetition | Evaluated runs |
| --- | --- | ---: | --- | ---: |
| Main ID | 3000–3049 | 50 | S0, B1, B2, N1, N2, Oracle | 300 |
| Main OOD | 4000–4029 | 30 | Same six methods | 180 |
| B6 subset | 3000–3009; 4000–4009 | 10 per split | B6 only | 20 |
| Friction-assumption sweep | 3000–3019 | 20 ID | Six methods × five ratios | 600 |
| Trained PPO ID/OOD | Same 50 ID + 30 OOD | 80 reused scenes | B3, B5, N3 × three trained policies | 720 |
| Trained PPO validation | 2000–2004 | 5 reused scenes | B3, B5, N3 × three policies | 45 |

The complete frozen [validation](data/episodes/val.json) file has 20 scenes (2000–2019); the recorded PPO validation uses only the first five. [eval_id.json](data/episodes/eval_id.json) and [eval_ood.json](data/episodes/eval_ood.json) supply the shared evaluation scenes. ID and OOD together have 23/25/32 scenes at cabinet heights 0.66/0.72/0.80 m. Training uses a separate split and environment seeds. Checkpoint selection uses the final pairs, and evaluation cases are declared before running; selected demonstrations below are chosen afterward and are not a separate test set. Available evidence does not establish a broader held-out hyperparameter-selection protocol.

The [metric implementation](eval/metrics.py) keeps every declared case in its outcome denominator, including exceptions. Here, the 1,100 baseline runs (480 main + 20 subset + 600 sweep) and 720 trained runs have no execution errors or link-collision terminations. Run counts describe coverage; they are not task-performance scores.

* Success and fall rates are episode counts divided by the declared method/cohort size. Failure is the complement of success and includes both falls and timeouts here. B6's 20-run pooled result is balanced ID/OOD; the full 80-scene result weights ID/OOD as 50/30.
* Endpoint placement error is |o_final−0.04| in metres, reported below in mm, averaged over **all** recorded endpoints including failed episodes. It is overhang error, not Euclidean object-pose error. Mean success time averages only successful episodes, from the end of reset settling; its denominator is the success count in the same row.
* A filter intervention is an applied command differing from the rate-limited nominal command by more than the implementation's elementwise 10⁻¹² tolerance. Conflict counts are control intervals whose QP object or arm slack exceeds 10⁻⁶. Height exceedance counts episodes whose maximum sampled fingertip height error exceeds 3 mm.
* Arithmetic means are episode-weighted for placement and successful-episode-weighted for success time. Intervention/conflict exposure rates divide summed control counts, so longer episodes contribute more exposure. Controller compute is planner/inference + filter + arm QP time; physics and reset time are excluded. Mean and 95th-percentile compute are calculated over individual controls rather than over episode means.
* The non-PPO fall intervals use the [implemented Wilson calculation](eval/metrics.py): with p=f/n and z=1.9599639845, center=(p+z²/2n)/(1+z²/n) and half-width=z√(p(1−p)/n+z²/4n²)/(1+z²/n). These are descriptive binomial intervals for the fixed sampled cohort, not a safety guarantee. In particular 0/80 has an upper endpoint of 4.58%.
* PPO results pool three policies on the same scenes and perception seeds. Those runs are dependent, and training protocols differ. Pooled means/rates are descriptive; no naive pooled binomial confidence interval is assigned. Per-policy results are retained below. The outcome figure's PPO error bars show the full seed range, not standard error or confidence intervals. No inferential significance test or bootstrap claim is made.

## Results

All task tables below are recalculated from the preserved [baseline](data/reference/baseline.json.gz) and [trained-policy](data/reference/ppo.json.gz) episode measurements. The existing verified simulation replay matches their non-timing scientific trajectories and metrics. The [62-row metrics CSV](data/reference/all_metrics.csv) preserves the original split/seed/sweep breakdown; pooled rows here are explicit reaggregations and exclude the sweep.

### Overall placement, falls, and completion

| Method | Episodes | Success | Failure | Fall | Timeout | Fall Wilson 95% (%) | Mean error (mm) | Mean success time (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S0 | 80 | 24 (30.00%) | 56 (70.00%) | 31 (38.75%) | 25 | 28.82–49.71 | 34.24 | 1.05 |
| B1 | 80 | 49 (61.25%) | 31 (38.75%) | 23 (28.75%) | 8 | 19.99–39.46 | 23.36 | 1.07 |
| B2 | 80 | 49 (61.25%) | 31 (38.75%) | 15 (18.75%) | 16 | 11.71–28.66 | 19.76 | 0.96 |
| B6 | 20 | 16 (80.00%) | 4 (20.00%) | 3 (15.00%) | 1 | 5.24–36.04 | 11.62 | 1.32 |
| N1 | 80 | 49 (61.25%) | 31 (38.75%) | 18 (22.50%) | 13 | 14.73–32.79 | 22.35 | 1.09 |
| N2 | 80 | 15 (18.75%) | 65 (81.25%) | 0 (0.00%) | 65 | 0.00–4.58 | 12.59 | 3.99 |
| Oracle | 80 | 75 (93.75%) | 5 (6.25%) | 0 (0.00%) | 5 | 0.00–4.58 | 5.33 | 1.40 |
| B3 | 240 | 134 (55.83%) | 106 (44.17%) | 20 (8.33%) | 86 | — | 20.75 | 1.58 |
| B5 | 240 | 129 (53.75%) | 111 (46.25%) | 19 (7.92%) | 92 | — | 24.02 | 1.70 |
| N3 | 240 | 54 (22.50%) | 186 (77.50%) | 11 (4.58%) | 175 | — | 51.79 | 3.82 |

Failure is n−success and equals fall+timeout for every row. B6's 80% success applies only to its declared 20-case subset. For the other methods, pooling uses 50 ID and 30 OOD scenes per policy.

Relative to B1, N2 reduces observed falls from 28.75% to 0% (−28.75 percentage points; a 100% relative decrease in this cohort), but success drops from 61.25% to 18.75% (−42.50 points). Oracle improves success over N2 by 75.00 points, from 18.75% to 93.75%. This demonstrates the size of the gap between a low conservative assumption and privileged friction knowledge in the implemented system; it is not evidence that the learned estimator closes that gap.

For PPO, B3→N3 reduces overall observed falls from 8.33% to 4.58% (−3.75 points; 45% relative reduction, 20→11 falls), while success falls from 55.83% to 22.50% (−33.33 points; 59.7% relative reduction). Endpoint overhang error rises from 20.75 to 51.79 mm. B5 does not give a uniform gain either: its overall success is 53.75%, with 19 falls compared with B3's 20.

### Friction shift and trained-policy variation

| Method | ID success | ID falls | ID error (mm) | OOD success | OOD falls | OOD error (mm) |
| --- | --- | --- | --- | --- | --- | --- |
| S0 | 24/50 (48.0%) | 2/50 (4.0%) | 15.35 | 0/30 (0.0%) | 29/30 (96.7%) | 65.73 |
| B1 | 48/50 (96.0%) | 1/50 (2.0%) | 5.40 | 1/30 (3.3%) | 22/30 (73.3%) | 53.28 |
| B2 | 49/50 (98.0%) | 0/50 (0.0%) | 3.51 | 0/30 (0.0%) | 15/30 (50.0%) | 46.85 |
| B6 | 10/10 (100.0%) | 0/10 (0.0%) | 4.08 | 6/10 (60.0%) | 3/10 (30.0%) | 19.16 |
| N1 | 48/50 (96.0%) | 0/50 (0.0%) | 5.18 | 1/30 (3.3%) | 18/30 (60.0%) | 50.98 |
| N2 | 10/50 (20.0%) | 0/50 (0.0%) | 12.24 | 5/30 (16.7%) | 0/30 (0.0%) | 13.18 |
| Oracle | 50/50 (100.0%) | 0/50 (0.0%) | 3.67 | 25/30 (83.3%) | 0/30 (0.0%) | 8.10 |
| B3 | 109/150 (72.7%) | 0/150 (0.0%) | 12.95 | 25/90 (27.8%) | 20/90 (22.2%) | 33.76 |
| B5 | 99/150 (66.0%) | 0/150 (0.0%) | 20.44 | 30/90 (33.3%) | 19/90 (21.1%) | 29.99 |
| N3 | 34/150 (22.7%) | 8/150 (5.3%) | 47.38 | 20/90 (22.2%) | 3/90 (3.3%) | 59.15 |

The low-friction shift is severe for nominal MPPI: B1 success falls from 96.0% ID to 3.3% OOD, with OOD falls in 22/30 scenes. The distance adapter reduces those falls to 15/30 but achieves no OOD successes. The nominal-friction rotation adapter N1 still falls in 18/30 OOD scenes. Adaptive N2 and Oracle record no falls on either split, but differ substantially in completion.

PPO's pooled OOD B3→N3 fall-rate reduction is 22.22%→3.33%, or −18.89 percentage points and 85% relative reduction (20→3). OOD success also declines, 27.78%→22.22% (−5.56 points; 20% relative reduction). On ID, B3 has 0/150 falls while N3 has 8/150 (5.33%); the adaptive filter therefore cannot be described as uniformly safer across conditions.

| PPO seed | Method | ID S / F / T (n=50) | ID error (mm) | OOD S / F / T (n=30) | OOD error (mm) |
| --- | --- | --- | --- | --- | --- |
| 12100 | B3 | 47 / 0 / 3 | 5.09 | 5 / 4 / 21 | 35.64 |
| 12100 | B5 | 48 / 0 / 2 | 5.19 | 6 / 4 / 20 | 33.18 |
| 12100 | N3 | 26 / 1 / 23 | 21.26 | 16 / 0 / 14 | 18.94 |
| 12101 | B3 | 25 / 0 / 25 | 16.52 | 8 / 6 / 16 | 24.24 |
| 12101 | B5 | 27 / 0 / 23 | 18.95 | 8 / 6 / 16 | 24.32 |
| 12101 | N3 | 8 / 0 / 42 | 36.66 | 4 / 0 / 26 | 55.90 |
| 12102 | B3 | 37 / 0 / 13 | 17.23 | 12 / 10 / 8 | 41.39 |
| 12102 | B5 | 24 / 0 / 26 | 37.19 | 16 / 9 / 5 | 32.46 |
| 12102 | N3 | 0 / 7 / 43 | 84.22 | 0 / 3 / 27 | 102.61 |

S/F/T denote success/fall/timeout counts. These are paired scenes within each trained policy, not nine independently trained policies. For seed 12100, N3 improves OOD success from 5/30 to 16/30 (+36.67 points) and removes four observed falls, while reducing ID success from 47/50 to 26/50. Seed 12102 has **0/80 N3 successes and 10/80 falls**, despite B3 achieving 49/80 successes for that same policy. Aggregate improvement on one condition must not hide that failure.

![Fixed-cohort success and fall rates](media/trained_comparison.png)

**Figure 1.** Preserved outcome figure, regenerated and verified against its recorded image digest. Grey points are non-PPO methods; blue points are the mean and full range across three trained policies. B6 uses ten cases per split. The plotted range measures between-policy variation; it is not a confidence interval.

The separate five-scene [PPO validation](data/reference/ppo_validation.json.gz) gives success counts B3/B5/N3 of 5/5/3 for seed 12100, 2/4/0 for 12101, and 4/4/0 for 12102, each out of five. Only N3 seed 12102 falls (2/5). This small validation cohort corroborates policy-dependent behavior but is insufficient to certify generalization or select a universally superior adapter.

### Robot safety, interventions, and scene height

| Method | Controls | Interventions | Interventions / 1,000 controls | Object slack exceedances | Height exceedance episodes |
| --- | --- | --- | --- | --- | --- |
| S0 | 6354 | 0 | 0.0 | 0 | 0/80 |
| B1 | 3713 | 0 | 0.0 | 0 | 0/80 |
| B2 | 4716 | 722 | 153.1 | 27 | 6/80 |
| B6 | 797 | 321 | 402.8 | 0 | 8/20 |
| N1 | 4637 | 560 | 120.8 | 102 | 6/80 |
| N2 | 14496 | 10392 | 716.9 | 0 | 0/80 |
| Oracle | 3629 | 2011 | 554.1 | 0 | 0/80 |
| B3 | 23245 | 0 | 0.0 | 0 | 26/240 |
| B5 | 24484 | 890 | 36.4 | 7 | 32/240 |
| N3 | 41913 | 16464 | 392.8 | 0 | 61/240 |

All rows have zero recorded arm-slack exceedances, zero link-collision terminations, and zero execution errors. Those observations coexist with the object conflicts, height excursions, falls, and timeouts above. A height excursion is a tracking criterion, not automatically a collision. For example, N3 exceeds 3 mm in 61/240 episodes despite having no object-slack exceedances; N1's maximum recorded height error is 25.03 mm. For the main and subset rows, minimum recorded geometric robot–cabinet clearance is 32.88 mm (B3). These are simulation observations within the sampled scenes, not global robot safety certificates.

| Method | 0.66 m: S / F / n | 0.72 m: S / F / n | 0.80 m: S / F / n |
| --- | --- | --- | --- |
| B1 | 13 / 8 / 23 | 15 / 8 / 25 | 21 / 7 / 32 |
| N2 | 7 / 0 / 23 | 2 / 0 / 25 | 6 / 0 / 32 |
| Oracle | 22 / 0 / 23 | 23 / 0 / 25 | 30 / 0 / 32 |
| B3 | 36 / 2 / 69 | 44 / 9 / 75 | 54 / 9 / 96 |
| N3 | 14 / 3 / 69 | 17 / 7 / 75 | 23 / 1 / 96 |

These height strata combine ID/OOD and, for PPO, all three policies. They are descriptive: height, friction, and initial geometry are not independently balanced in these subsets. A larger count of falls at one height does not isolate a causal cabinet-height effect.

![QP conflict exposure by cabinet height](media/conflicts_by_height.png)

**Figure 2.** Object and arm slack exceedances per 1,000 control intervals, retaining main methods and the B6 subset. The denominator is control exposure, so PPO repetitions and long timeouts contribute repeatedly. Every arm-conflict bar is zero.

Historical pooled PPO compute mean/p95 values are 0.917/1.036 ms (B3), 1.065/1.163 ms (B5), and 1.295/1.427 ms (N3). These measurements describe the recorded host/load conditions, not a controlled hardware-speed comparison with MPPI or guaranteed 25 Hz execution. The CSV and report regeneration retain historical timing samples; new wall-clock measurements are kept separately and need not match.

### Friction-assumption sweep

The sweep sets an explicitly hypothesized effective coefficient μ_assumed = r μ_ref for the approximate planner, leaving actual scene physics unchanged. B2/N1 also receive that hypothesis in their filter; N2 uses its own estimator, Oracle its explicit true-friction channel, and B6 its lower-friction rest model. Thus r does not change every method's safety adapter in the same way. This is a method-specific sensitivity experiment, not an identical friction ablation for all controllers.

| Method | r=0.50 | r=0.75 | r=1.00 | r=1.50 | r=2.00 |
| --- | --- | --- | --- | --- | --- |
| B1 | 20/20 | 20/20 | 20/20 | 19/20 | 18/20 |
| B2 | 20/20 | 20/20 | 20/20 | 20/20 | 20/20 |
| B6 | 20/20 | 20/20 | 20/20 | 20/20 | 20/20 |
| N1 | 20/20 | 20/20 | 20/20 | 20/20 | 20/20 |
| N2 | 6/20 | 4/20 | 6/20 | 3/20 | 5/20 |
| Oracle | 20/20 | 20/20 | 20/20 | 20/20 | 20/20 |

Each entry is successes out of 20 fixed ID scenes at the indicated ratio. All 600 sweep runs record zero falls, with remaining outcomes timeouts. B1 decreases from 20/20 to 18/20 as the hypothesis rises to 2×, while N2 succeeds in only 3–6/20 across ratios. The sweep alone gives no evidence about OOD fall suppression, and its zero-fall outcome must not replace the main low-friction comparison.

![Sensitivity to hypothesized effective friction](media/baseline_friction_ratio.png)

**Figure 3.** Verified friction-ratio figure from the fixed ID sweep. The right panel shows success for the same six methods and ratio cells. Different filter treatments of the friction hypothesis are defined above and in the evaluator factory.

### Mechanical releases: validation and ablation scope

The release apparatus in [reproduce/releases.py](reproduce/releases.py) is privileged and instrumented at 2 ms. It uses saved preparation commands, true instantaneous velocity, mapped true friction, and explicit release timing; it is not an ordinary public-state controller. The diagnostic target band differs from the placement task so the apparatus can observe withdrawal and coast to rest. The [complete release reference](data/reference/release_complete.json.gz) contains 128 boundary cases and 216 domain cases; the [fresh-value reference](data/reference/release_fresh.json.gz) contains 432 domain cases.

The boundary matrix crosses speeds {0.2,0.3,0.4,0.5} m/s, pair frictions {0.1,0.2,0.35,0.5}, ratios {0.5,1,1.5,2}, and lag included/omitted. Domain cases cover nine COM offsets on {−0.03,0,0.03}² m and pair frictions {0.05,0.1,0.2,0.35,0.5,0.6}, crossed with all four speeds {0.2,0.3,0.4,0.5} m/s (6×4×9 = 216). Fresh-value cases cross eight frictions {0.052,0.089,0.137,0.229,0.359,0.479,0.553,0.597}, three speeds {0.22,0.34,0.48} m/s, masses {0.55,1.1} kg, and the same nine offsets (8×3×2×9 = 432).

| Release cohort | Cases | Valid mechanical releases | Strict steady-speed windows | Forecast within tolerance | Conservative geometry crossings | Actual COM crossings |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Boundary | 128 | 128 | 48 | 128 | 5 | 0 |
| Complete domain | 216 | 216 | 70 | 216 | 0 | 0 |
| Fresh-value domain | 432 | 432 | 144 | 432 | 0 | 0 |

A valid release requires confirmed final finger separation, a recorded rest endpoint, release speed within 10% of target, and the recorded support/rotation/height checks. The strict criterion additionally requires precommand speed within 10% of target over 0.12 s. Consequently 514/776 mechanically valid releases fail the stricter steady-speed-window criterion; they are retained and explicitly separated, rather than described as ideal steady releases. The release predictions tolerate max(0.01 m, 20% of the prospective predicted overshoot magnitude). Passing this tolerance is not exact forecast agreement.

All five boundary geometry crossings occur with **lag omitted and r>1**; three have strict steady-speed windows. No actual COM crosses the physical counter edge. There are no conservative geometry crossings for boundary r≤1. The conservative geometry test compares body x plus its worst-case yaw-dependent COM margin with x_e−δ = 0.795 m; the actual COM test compares true COM x with that same line. A crossing is not necessarily a physical fall. The whole-coast correction and angular/roll reserve checks pass for the replayed selected fixtures. These counts validate properties of a release apparatus over its tested domain; **776 reproduced release specimens are not 776 successful placement tasks**.

Fixtures were selected by recorded preparation criteria before their final coasts. The clean reproduction replays those selected fixtures; historical fixture-search runs were not repeated. The selection success rate and search cost therefore cannot be estimated from the replay, and the selected cohort does not imply that arbitrary initial states satisfy the release premises. The seven unselected rotation-fit inputs also lack documented individual exclusion reasons.

![Measured mechanical release with omitted lag](media/baseline_annotated_release.png)

**Figure 4.** Verified boundary specimen `complete_031`: target speed 0.5 m/s, pair friction 0.1, r=2, lag omitted. Command, final mechanical separation, velocity, and subsequent travel are distinct events. This is one of the five conservative-geometry crossings and fails the strict precommand steady-speed criterion; it is not an ideal steady-speed demonstration.

![Prospective release forecast and raw friction mismatch](media/baseline_overshoot.png)

**Figure 5.** All 128 boundary releases, separated by lag included/omitted. The complete prospective forecast and the raw friction-mismatch term Δ_ref are plotted separately against measured signed overshoot. The latter alone does not incorporate command-to-separation travel, response allowance, or boundary residual. All selected boundary cases are shown, including those outside the strict steady-speed subset.

## Actual simulation demonstrations

The GIFs below are new clean-v1 simulations using the original checkpoint/normalization pairs and the exact evaluation runners. [reproduce/render.py](reproduce/render.py) reads rendered states after complete control steps and verifies each episode's scientific metrics plus every non-timing trajectory array against the preserved reference. Rendering does not advance physics. These selected examples illustrate mechanisms and limitations; aggregate performance is given by the full tables above.

All panels use the same fixed camera (azimuth 135°, elevation −30°, distance 1.65 m, look-at [0.43,0,0.16] m), 480×360 simulation viewport, 80 ms display cadence, and **1× simulated-time playback**. Terminal instants are retained, and the final frame holds for 1 s. In a comparison, a terminated panel is explicitly held while the other continues. Time labels exclude reset settling. Labels report true overhang for scientific inspection, not an extra controller input.

![Successful PPO placement](media/ppo_success.gif)

**Demonstration A — success.** B3, PPO seed 12100, ID episode 3000; μ_pair=0.212221, mass 0.382958 kg, cabinet height 0.80 m. It succeeds at 1.00 s with 2.405 mm final overhang error. Selection: the lowest ID episode seed that succeeds for this policy/controller (also the first ID episode). Playback: 1×. Scene and sensor seeds come from the linked frozen ID manifest.

![Matched unfiltered and adaptive-filtered PPO behavior](media/ppo_matched_comparison.gif)

**Demonstration B — matched comparison.** B3 (left) versus N3 (right), the same PPO seed 12100 and OOD episode 4009, with identical scene and perception streams; μ_pair=0.0503771, mass 0.757408 kg, cabinet height 0.80 m. B3 terminates in a fall at 0.96 s; N3 succeeds at 7.16 s with 6.515 mm overhang error. Selection: the lowest OOD seed where B3 falls and N3 succeeds for policy 12100 (the only such case in that policy's 30 OOD scenes). The left panel holds its actual terminal state after 0.96 s. Playback: 1× for both panels. This illustrates a selected benefit alongside a longer completion time; it does not imply that filtering succeeds on the other scenes or trained policies.

![Filtered PPO timeout](media/ppo_timeout.gif)

**Demonstration C — limitation.** N3, PPO seed 12102, ID episode 3000, sharing the physical scene of Demonstration A but using a different trained policy and safety adapter. It times out at 8.00 s with 85.461 mm overhang error. Selection: the first ID episode for this policy/adapter, whose main ID cohort has 0/50 successes. Playback: 1×. This example shows failure to complete within the budget; the paired comparison in B, rather than A versus C, controls both checkpoint and scene.

## Reproducibility and evidence limits

Run commands from the `v1` directory. The pinned environment targets **Python 3.11 on Linux x86_64**, with MuJoCo 3.3.2, NumPy 1.26.4, Gymnasium 1.1.1, SciPy 1.15.3, quadprog 0.1.12, Stable-Baselines3 2.6.0, and CPU Torch 2.6.0. [requirements.txt](requirements.txt) supplies simulation dependencies, [requirements-training.txt](requirements-training.txt) adds checkpoint inference/training and scientific plotting, and [requirements-dev.txt](requirements-dev.txt) adds tests. A working EGL/OpenGL implementation is required for the documented headless rendering backend. The bundled assets require no model download at run time.

The commands below allocate environment, output, plotting cache, and test cache outside the repository, and create only the requested GIFs in `media`. Select a Python 3.11 interpreter as `python` before running this block; the system default may be a different version. Set up the shell once:

```bash
export EDGE_SLIDE_ENV="$(mktemp -d)"
export EDGE_SLIDE_OUTPUT="$(mktemp -d)"
python -c 'import sys; assert sys.version_info[:2] == (3, 11), sys.version'
python -m venv "$EDGE_SLIDE_ENV"
. "$EDGE_SLIDE_ENV/bin/activate"
python -m pip install -r requirements-dev.txt
export MUJOCO_GL=egl
export MPLCONFIGDIR="$EDGE_SLIDE_OUTPUT/matplotlib"
python -m pip check
python -m pytest -q -o "cache_dir=$EDGE_SLIDE_OUTPUT/pytest-cache"
```

The complete reproduction entry point executes all fixed cohorts and scientific dependency checks, with outputs in a new directory:

```bash
python -m reproduce --suite all --workers 2 \
  --output "$EDGE_SLIDE_OUTPUT/full"
```

It checks hashes in [data/reference/catalog.json](data/reference/catalog.json), reruns baseline and trained-policy inference, cone calibrations, arm response, contact episodes, and all 776 fixed release specimens, and compares scientific metrics and non-timing arrays exactly. Each selected suite can also be run independently. Recalculate figures and tables using preserved measurements, or refit the preserved coast/rotation measurements, with:

```bash
python -m reproduce --suite figures --output "$EDGE_SLIDE_OUTPUT/figures"
python -m reproduce --suite coast --output "$EDGE_SLIDE_OUTPUT/coast"
python -m reproduce --suite rotation --output "$EDGE_SLIDE_OUTPUT/rotation"
python -m reproduce --suite friction --output "$EDGE_SLIDE_OUTPUT/friction"
```

The `figures` suite recalculates all 62 metric rows and regenerates eight reference figures, including recorded learning curves, retaining the historical timing samples needed for original report reproduction. It does not rerun the task simulator. The `coast` and `rotation` suites refit/recompute bounds from preserved trajectories. The `friction` suite generates new noisy sensor/estimator streams over recorded free-slide trajectories, rather than rerunning those slides' physics. By contrast, the evaluation, calibration, arm, contact, and selected-release suites rerun simulation.

For standalone full task evaluation, including every declared case:

```bash
python -m eval.run_eval --workers 2 --output "$EDGE_SLIDE_OUTPUT/baseline"
python -m eval.trained_ppo --policy-index policies/index.json --workers 2 \
  --output "$EDGE_SLIDE_OUTPUT/ppo"
python -m eval.trained_ppo --policy-index policies/index.json --validation \
  --workers 2 --output "$EDGE_SLIDE_OUTPUT/ppo-validation"
```

Short full-horizon selections exercise the same runners without claiming full-cohort coverage:

```bash
python -m eval.run_eval --controller S0 --split eval_ood --seeds 4009 \
  --workers 1 --output "$EDGE_SLIDE_OUTPUT/one-baseline"
python -m eval.trained_ppo --policy-index policies/index.json --controller B3 \
  --split eval_id --seeds 3000 --training-seeds 12100 --workers 1 \
  --output "$EDGE_SLIDE_OUTPUT/one-ppo"
```

Generate the three embedded GIFs directly from the simulation:

```bash
python -m reproduce.render --controllers B3 --training-seed 12100 \
  --split eval_id --seed 3000 --output media/ppo_success.gif
python -m reproduce.render --controllers B3 N3 --training-seed 12100 \
  --split eval_ood --seed 4009 --output media/ppo_matched_comparison.gif
python -m reproduce.render --controllers N3 --training-seed 12102 \
  --split eval_id --seed 3000 --output media/ppo_timeout.gif
```

The renderer supports the named baseline controllers as well as PPO. Intermediate evaluation trajectories use the system's temporary-file facility and are removed after verification. Each command prints the controller, training/episode seed, outcome, step count, placement error, verified-array count, GIF frame count, and file size. It retains the original frame geometry and matches comparison times without simulating beyond termination. Output directories for evaluation and reproduction must not already exist; GIF outputs may be regenerated in place.

Checkpoint bytes and their paired `vecnormalize.pkl` statistics live in [policies/seed_12100](policies/seed_12100), [policies/seed_12101](policies/seed_12101), and [policies/seed_12102](policies/seed_12102), with hashes in their bundles and the reference catalog. Scientific inputs are the frozen [episode manifests](data/episodes), [calibration artifacts](data/calibration), and [reference measurements](data/reference). The loader validates the environment/observation contract and checkpoint hashes; evaluation freezes normalization and disables reward normalization. Reproduction retains newly measured wall-clock samples but excludes timing equality from scientific comparisons.

The available verified reproduction covers 1,100 baseline, 720 trained, and 45 validation runs; both 55-launch cone calibrations; ten contact episodes; arm-response traces; all selected release specimens; coast/rotation recalculation; friction sensor replays; and figure/CSV regeneration. Each of the four controller episodes displayed in the GIFs is checked against the preserved scientific reference. The test suite passes 235 tests. Those are verification-coverage facts, separate from success/fall denominators.

The remaining limits are substantive. Evidence is confined to simulated rectangular slabs, the specified support/robot geometry, friction and COM ranges, finite coast endpoints, noisy planar pose sensing, and known simulated robot dynamics. It contains no hardware experiments, image-based perception, arbitrary object shapes, guaranteed recovery after contact loss, or universal invariant-set proof. Calibration curvature failures, incomplete high-friction estimator evidence, nonuniform training reset protocols, severe seed-specific PPO failures, fixture-selection conditioning, and unrecorded individual rotation exclusions prevent stronger claims. Exact non-timing agreement in the tested environment is useful reproducibility evidence; different platforms, floating-point libraries, graphics drivers, threading, or dependency versions are not promised universal bitwise reproducibility.
