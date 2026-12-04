# Edge-Slide Placement with Empirical Coast Safety

Navigation: [B3/N3](#b3-and-n3-at-a-glance) · [Mathematical foundations](#mathematical-foundations-and-notation) · [Original results](#original-fixed-cohort-results) · [Fixed-friction ablation](#adaptive-versus-fixed-friction-ablation) · [Sensitivity](#declared-fixed-friction-sensitivity) · [Matched falls](#matched-b3-to-n3-fall-analysis) · [Animations](#verified-animation-gallery) · [Glossary](#glossary-of-project-terms-and-symbols)

## Project overview

This project studies a contact-manipulation task in which a simulated Franka Panda pushes a free rectangular slab toward the edge of a counter. The goal is to leave the slab resting with its leading edge overhanging by 30–50 mm, without dropping it or colliding the robot with the surrounding scene. The difficulty is that the object can continue moving, rotating or falling after the fingers lose useful contact. Friction, mass and centre-of-mass offset vary between scenes, while ordinary controllers receive noisy public observations rather than the true physical parameters.

The project combines a full-arm simulator, public-observation contracts, empirical coast and rotation models, MPPI and frozen PPO proposals, object-safety adapters, an arm-level quadratic program, and fixed-cohort evaluation. The research extension adds a controlled fixed-friction ablation, estimator and timeout instrumentation, exact matched trajectory comparisons, a declared friction-sensitivity sweep, matched fall-transition evidence, source-separated timing analysis, and verified motion animations.

The evidence supports an empirical tradeoff between task completion and observed failures. It does not establish guaranteed safety. The most consequential findings are:

- Adaptive N2/N3 and a fixed effective-friction filter at 0.05 produce exactly the same physical/action/event trajectories in all 320 matched cells. Their scientific outcome counts are identical.
- The adaptive effective-friction estimate remains 0.05 throughout those episodes. Accepted estimator segments are uncommon, and most rejected candidate segments are too short or have too few samples.
- Changing the declared fixed-friction assumption changes completion, falls and collision outcomes. The response depends on the policy and split; the full sweep is reported without choosing a preferred setting.
- The static rotation bound at zero yaw permits positive pushing only up to approximately 29.58 mm overhang at mu=0.05, just below the 30 mm placement-band boundary. Endpoint associations are consistent with a completion bottleneck in some cases, but do not identify a universal timeout cause.
- Applying N3 to the same PPO policies prevents some B3 OOD falls while introducing ID falls and reducing many successful placements to timeouts. Policy 12102 is particularly problematic under adaptive N3.
- MPPI controller-compute deadline exceedances change substantially with local concurrency. Offline host measurements cannot establish real-time execution or hardware safety.

The combined distribution contains the complete original project in `v1/`, the extension in `extensions/`, selected publication results, raw experiment evidence, reproducibility helpers, checksums and provenance. The protected original installation is preserved separately. The report below distinguishes original reference evidence, new experiments, diagnostic calculations and illustrative replays.

## B3 and N3 at a glance

**B3 is the frozen-PPO baseline with no object-safety adapter. N3 uses the same frozen PPO checkpoint with a causal friction estimator and whole-coast rotation safety adapter.** Both retain the common robot QP, joint/cabinet constraints, speed limits and physics checks. The code `N3` does not identify a different neural-network architecture, and the numeral is not the number of policy seeds.

The [full B3/N3 derivation](#b3-and-n3-explained-explicitly) shows exactly where their pipelines differ. The [glossary](#glossary-of-project-terms-and-symbols) defines method labels, physical quantities, algorithmic terms, mathematical symbols and result metrics.

## Task definition and simulation

### Geometry, dynamics and outcomes

The simulator uses MuJoCo with a 2 ms physics step and 20 physics steps per control interval, giving a 40 ms command period. The arm has seven controlled joints and closed fingers. The fingers push the slab rather than grasping it. The slab dimensions are 0.18 × 0.12 × 0.025 m. The counter edge is at x=0.8 m, and cabinet underside heights are selected from 0.66, 0.72 and 0.80 m.

The main evaluation has an eight-second, 200-control horizon after reset settling. Success requires true leading-edge overhang in [0.03,0.05] m and true planar slab speed below 0.01 m/s for 0.20 s. A fall is latched when the actual centre of mass drops more than 0.03 m below its nominal height or crosses the counter edge by more than 0.005 m. Unexpected robot contacts produce `link_collision`; allowed finger–slab and slab–counter contacts do not. Event priority is collision, fall, success, then timeout.

For slab centre (x,y), yaw psi, half-sizes (a,b) and maximum body-frame centre-of-mass offset c, the reported leading-edge overhang and conservative clearance are

$$
o=x+a|\cos\psi|+b|\sin\psi|-x_e,
\qquad d=x_e-x-c(|\cos\psi|+|\sin\psi|).
$$

Overhang is signed: negative values mean that the yaw-based leading edge is still before the counter edge. Placement error is the absolute difference between final overhang and the 40 mm target. It is not a full object-pose error. Success tests the finite-horizon resting condition; it does not include a separate prolonged stability trial.

The authoritative task logic is in [the simulation core](v1/env/core.py), with scene construction in [scene.py](v1/env/scene.py) and parameters in [env.yaml](v1/configs/env.yaml).

### Randomization and information boundaries

ID scenes sample pair friction on [0.1,0.6]; low-friction OOD scenes sample [0.05,0.1]. Mass is sampled on [0.3,1.5] kg, and each centre-of-mass offset coordinate on [−0.03,0.03] m. Initial slab x and y, cabinet height, perception noise and controller random streams are fixed by the declared scene manifests. Geometry is checked for start/goal reachability using nominal assumptions. That check does not prove that the intervening robot motion is collision-free.

Public observations contain noisy filtered slab pose and velocity, fingertip motion, joint positions, cabinet height, conservative clearance, overhang, link clearance, slack state and timestamped inferred contact. True friction, mass, centre-of-mass offset, object velocity and contact are evaluator-only quantities. The Oracle adapter receives true mapped effective friction through an explicit privileged channel. It is a separate method, not an estimator result.

The animation renderer reads evaluator truth only for visualization. It does not make that truth available to an ordinary proposal, estimator or safety filter.

## Control architecture

```mermaid
flowchart LR
    A[Full arm and object physics] --> B[Noisy pose and delayed contact inference]
    B --> C[Public observation]
    C --> D[Scripted / MPPI / frozen PPO proposal]
    C --> E[Optional causal friction estimator]
    E --> F[Object safety adapter]
    D --> F
    F --> G[Joint velocity QP and servo targets]
    G --> A
    A --> H[Evaluator-only outcomes and diagnostics]
```

All ordinary methods use the common arm QP and checked physics loop. An unfiltered object proposal still passes through robot-level constraints. Planar fingertip commands are limited to 0.5 m/s, with a nominal acceleration limit of 3 m/s². A filter override may bypass the nominal acceleration limiter while retaining the speed cap.

| Code | Proposal | Object-safety treatment |
|---|---|---|
| S0 | Scripted approach, push and stop | None |
| B1 | MPPI | None |
| B2 | MPPI | Distance constraint |
| B6 | MPPI | Candidate-command simulation through withdrawal and rest |
| N1 | MPPI | Whole-coast rotation constraint with nominal mapped friction |
| N2 | MPPI | Whole-coast rotation constraint with causal friction posterior fifth percentile |
| Oracle | MPPI | Same rotation constraint with privileged true mapped friction |
| B3 | Frozen PPO | None |
| B5 | Same frozen PPO | Distance constraint |
| N3 | Same frozen PPO | Rotation constraint and causal friction posterior |

B6 uses a smaller declared task subset and cannot be ranked as though it had the same 80-scene main cohort. B5 and N3 reuse B3's policy checkpoints; they are not separately trained policies.

### MPPI proposal

The planner uses an approximate model with a translating pusher, nominal mass and friction, zero centre-of-mass offset and an empirical first-order response approximation. It does not clone the true hidden physical state. MPPI samples 128 action sequences over 25 control intervals, giving a one-second planning horizon. It uses four rollout threads, temperature 0.15, correlated noise coefficient 0.8 and planar velocity-noise standard deviations (0.14,0.025) m/s. Costs cover placement-band error, edge risk, action effort, contact gap, alignment, speed and predicted falls.

The model and planner are implemented in [planning_model.py](v1/planning_model.py) and [mppi.py](v1/mppi.py).

### PPO proposal and preserved training evidence

The preserved policies use a 25-component current-state observation, two bounded planar action outputs and separate 64-by-64 policy/value networks. Evaluation uses deterministic inference and frozen normalization statistics. The recorded PPO configuration uses four training workers, 128 rollout steps per worker, learning rate 0.0003, minibatch size 256, five epochs, discount 0.99, GAE lambda 0.95, clip 0.2 and target KL 0.01.

| Policy | Environment seed | Preserved final transitions |
|---|---:|---:|
| 12100 | 14100 | 2,000,484 |
| 12101 | 24100 | 2,000,088 |
| 12102 | 34100 | 2,000,384 |

These checkpoints and normalization pairs were retained, not retrained for the extension. The policies do not constitute identical-protocol independent training replicates: the preserved training for 12100 and 12101 includes reset-contract boundaries, while 12102 does not. Training again with the current runtime would be a new experiment. The final checkpoint pairs, rather than a best-validation checkpoint search, define the evaluated policies.

### Coast and rotation safety model

A translational reference allowance combines empirical displacement uncertainty, response delay and Coulomb stopping distance. The adopted controller further accounts for planar rotation and roll. Let rho=sqrt(2)c, let b_r be the rotation-related speed allowance, and let w_x=[v_x+b_r]_+. The implemented rotation envelope uses

$$
U_x(v,\hat\mu)=\frac{(\|v\|+b_r)w_x}{2\hat\mu g}
+k(\epsilon+\tau_h w_x)+\rho\min(\Theta,2),
$$

$$
h_R=d-\delta-U_x-\tau_{\mathrm{eff}}[v_x]_+.
$$

The stored parameters include delta=5 mm, epsilon=0.29 mm, k=1.5 and effective delay approximately 77.65 ms. The rotation envelope uses an integrated angle budget approximately 0.20387 rad. The scalar command bound is projected into the allowed command set and coupled to the arm QP. Activation requires inferred contact or estimated fingertip–slab gap at most 20 mm. Separation removes asserted object-control authority.

Object and arm constraints use nonnegative slack penalties of 10³ and 10⁶. Slacks are measured explicitly, so a filtered command is not equivalent to hard constraint enforcement. The implementation is in [rotation_filter.py](v1/rotation_filter.py), [coast_envelope.py](v1/coast_envelope.py) and [arm_qp.py](v1/env/arm_qp.py).

## Mathematical foundations and notation

This section explains the mathematical models used to interpret the implementation. Equations marked as implemented correspond to the linked source. Standard reinforcement-learning or barrier-function equations provide background where stated; they do not turn this empirical simulator study into a proof of stochastic optimality or physical safety.

### Reading the symbols

A subscript n denotes a control interval; a subscript h denotes a future planning interval; j indexes a friction-grid point; i indexes a sampled candidate. Bold or vector-valued quantities have more than one component. A hat denotes an estimate, a star denotes a solution or threshold, a superscript minus/plus denotes before/after a measurement update, and a superscript T denotes transpose. The Euclidean norm is ||v||₂=sqrt(sum of squared components). Define [r]₊=max(r,0), indicator 1_A as one when A holds and zero otherwise, clip(r,l,u)=min(max(r,l),u), and E as an expectation or its stated empirical average.

The same letter can mean different things in different mathematical traditions. Here rho_R is a rotation-distance coefficient, rho_epsilon is MPPI's noise correlation, and r_n is PPO's probability ratio. The coast multiplier is k_c, while the control index is n. Epsilon_c is coast-distance allowance, epsilon_pi is PPO clipping width, and epsilon_N is normalization regularization. Lambda_M is MPPI temperature, while lambda_GAE is the advantage parameter. These subscripts keep unrelated quantities separate.

### Physical state, observations and the control problem

Let X_n contain the robot joint configuration q and velocity qdot, the slab's full 3D position/orientation and linear/angular velocity, actuator/servo states, contact state, and task memory such as the success-hold timer. Include the per-scene physical parameters vartheta=(pair friction, mass, centre-of-mass offset). Their values stay fixed within a scene but are hidden from an ordinary controller.

A useful abstraction of one control interval is

$$
X_{n+1}=F_{\Delta_c}(X_n,u_n;\vartheta),
\qquad z_n=\mathcal O(X_n,\nu_n),
\qquad \Delta_c=0.04\ \mathrm{s}.
$$

F is the checked MuJoCo/contact/servo transition, not an analytically solved planar sliding equation. The observation map O includes noisy sensing and causal filtering; nu represents observation noise. Each control interval includes 20 physics steps of 0.002 s. Contacts, the fall latch, terminal events and reset logic give the system discrete as well as continuous structure.

With hidden parameters and noisy observations, the natural conceptual model is a **partially observable Markov decision process (POMDP)**: state X, admissible action set U, transition law T, observation space Z and law O, reward R, and discount gamma. A complete Bayesian belief would describe uncertainty over X and vartheta given the entire available observation/action history. The implementation instead uses a pose-filter point estimate, a separate friction-grid posterior and feedforward policy input. It does not solve a full belief-space POMDP.

For RL, the conceptual objective is

$$
J(\theta)=\mathbb E_{\pi_\theta}\!\left[\sum_{n=0}^{T-1}\gamma^n R_n\right].
$$

Theta denotes policy parameters, pi_theta the policy, T the episode horizon, and R_n the scalar training reward. The expectation is over scenes, observations and stochastic training actions. Deterministic evaluation later uses a fixed action rule. Maximizing this reward is not the same mathematical objective as minimizing the probability of a fall subject to guaranteed placement.

### Geometry, units and action limits

The world +x axis points toward the counter edge, y is lateral, and z is vertical. Joint angles and yaw are in radians. A 3D orientation can be stored as a unit quaternion or rotation matrix; yaw is only its planar heading. Pitch and roll tilt the slab out of the plane. The task's reported overhang uses the specified yaw-based footprint; the planar animations additionally project all eight corners of the actual 3D box.

For half-length a=0.09 m, half-width b=0.06 m, edge x_e=0.8 m and maximum absolute body-frame COM coordinate c=0.03 m,

$$
o(x,\psi)=x+a|\cos\psi|+b|\sin\psi|-x_e,
\qquad
 d(x,\psi)=x_e-x-c(|\cos\psi|+|\sin\psi|).
$$

The COM contribution follows by maximizing the x projection of an offset over |c_x|,|c_y|≤c. Thus d is a conservative clearance for the allowed offset box, rather than the distance to the actual sampled COM. Overhang o and clearance d are different quantities. At zero yaw, o+d=a−c=0.06 m. Positive overhang can coexist with positive conservative clearance.

A nominal physical request u_raw=(u_x,u_y), in m/s, is norm-limited and rate-limited. With V=0.5 m/s and a_max=3 m/s², define

$$
\bar u_n=u_n^{\mathrm{raw}}\min\left(1,\frac{V}{\max(\|u_n^{\mathrm{raw}}\|_2,\varepsilon_0)}\right),
\quad \Delta u_n=\bar u_n-u^{\mathrm{prev}},
$$

$$
u_n^{\mathrm{rate}}=u^{\mathrm{prev}}+
\Delta u_n\min\left(1,\frac{a_{\max}\Delta_c}{\max(\|\Delta u_n\|_2,\varepsilon_0)}\right).
$$

Epsilon_0 is a tiny numerical denominator guard, not a physical uncertainty margin. The nominal command change is at most 0.12 m/s per control interval. For the core's limiter, u_prev is the stored previous rate-limited nominal command, not a filter-overridden physical command. A safety-filter override can bypass this nominal rate limiter to request urgent braking or retreat, but the common speed cap still applies. Requested fingertip velocity, QP-produced fingertip velocity J_xy qdot, and measured actual fingertip velocity need not be identical.

### Causal pose estimation and contact evidence

The pose Kalman filter estimates xi=(x,y,psi,v_x,v_y,omega_z). For sensing step Delta_p, its constant-velocity model uses

$$
F=\begin{bmatrix}I_3&\Delta_p I_3\\0&I_3\end{bmatrix},
\quad H=\begin{bmatrix}I_3&0\end{bmatrix},
\quad Q=\begin{bmatrix}D\Delta_p^3/3&D\Delta_p^2/2\\D\Delta_p^2/2&D\Delta_p\end{bmatrix}.
$$

D is the diagonal acceleration spectral-density matrix; Q is process-noise covariance. The measured pose is y_n=(x_meas,y_meas,psi_meas), distinct from the QP decision y used later. Pose measurement covariance is R_p=diag(sigma_pose²). I_3 is the 3-by-3 identity matrix. The implemented prediction and correction are

$$
\hat\xi^-_n=F\hat\xi^+_{n-1},\quad P^-_n=FP^+_{n-1}F^T+Q,
\quad e_n=y_n-H\hat\xi^-_n,
$$

$$
S_n=HP^-_nH^T+R_p,\quad K_n=P^-_nH^TS_n^{-1},
\quad\hat\xi^+_n=\hat\xi^-_n+K_ne_n,
$$

$$
P^+_n=(I-K_nH)P^-_n(I-K_nH)^T+K_nR_pK_n^T.
$$

P is estimation covariance, e the innovation, S innovation covariance, and K the Kalman gain. The Joseph covariance form above reduces numerical loss of positive semidefiniteness. Yaw innovations and estimates are wrapped across the angle boundary. This filter processes data causally, without future samples or evaluator truth. The code is [perception.py](v1/env/perception.py).

The configured contact detector uses a separate known-robot model with contacts disabled. It compares measured encoder position q_n with the contact-free one-step prediction qhat_n. The acceleration-equivalent residual is approximately

$$
e_n^{\mathrm{robot}}=(q_n-\hat q_n)/\Delta_p^2,
\qquad E_n=\|e_n^{\mathrm{robot}}\|_2.
$$

An innovation threshold and fixed two-sample deceleration-persistence rule turn this evidence into contact inference. The result records both its source timestamp and availability timestamp, with a one-physics-step delay. This evidence is an inferred contact signal, not direct use of simulator contact truth. The safety filter also uses a geometric fingertip–slab gap: its contact guard is true when inferred contact is true **or** estimated gap≤0.02 m. Consequently `contact_true`, inferred contact and `filter_contact_guard` can disagree. See [robot_motion.py](v1/env/robot_motion.py), [contact_detector.py](v1/env/contact_detector.py) and [contact_geometry.py](v1/env/contact_geometry.py).

### MPPI: sampling, objective and receding-horizon action

**Model Predictive Path Integral (MPPI) control** samples future action sequences, simulates them in an approximate model, assigns larger weights to lower-cost sequences and executes the first action of the combined plan. Standard path-integral control supplies theoretical background; the implemented cost-weighted finite-sample controller is defined by the following code-level equations. It does not by itself establish exact stochastic optimality for the contact simulator. [MPPI background](https://arxiv.org/abs/1509.01149).

There are M=128 sampled candidates and H=25 future control intervals. The current plan Ubar is shifted forward for warm starting. Temporally correlated perturbations satisfy

$$
\epsilon_{i,0}\sim\mathcal N(0,\Sigma_u),\qquad
\epsilon_{i,h}=\rho_\epsilon\epsilon_{i,h-1}
+\sqrt{1-\rho_\epsilon^2}\,\zeta_{i,h},
\quad\zeta_{i,h}\sim\mathcal N(0,\Sigma_u),
$$

where rho_epsilon=0.8 and Sigma_u=diag(0.14²,0.025²) in squared velocity units. Candidate actions are U_i=Ubar+epsilon_i before sequential norm/rate limiting. Candidate zero keeps the current plan, and candidate one supplies a zero/braking request before those limits. The approximate model uses a translating pusher, nominal mass 0.8 kg, nominal pair friction 0.35 and zero COM offset.

For predicted step h, let e_o=o_h−o_target, D_e=[delta−d_h]₊, g_h the positive gap from the pusher to the slab's rear, A_h its lateral misalignment, and v_h the predicted slab planar velocity. The implemented stage cost is

$$
\ell_{i,h}=1000e_o^2+20000D_e^2+0.05\|u_{i,h}\|_2^2
+2g_h^2+5A_h^2+2\|v_h\|_2^2.
$$

The episode-independent planning cost is

$$
J_i=\frac1H\sum_h\ell_{i,h}
+4\left(1000e_{o,H}^2+2\|v_H\|_2^2\right)
+1000\,1_{\text{any predicted fall}}.
$$

The use of the **mean stage cost**, terminal multiplier four and one trajectory-level fall penalty follows [mppi.py](v1/mppi.py). It should not be silently replaced with a different textbook sum or an invented importance-correction term. Predicted geometry uses the approximate model's orientation entries and dimensions. Predicted falls penalize the plan; actual task outcomes are still determined by the full checked simulator.

Finite candidates receive weights

$$
w_i=\frac{\exp[-(J_i-J_{\min})/\lambda_M]}
{\sum_{r\in\mathcal V}\exp[-(J_r-J_{\min})/\lambda_M]},
\quad \lambda_M=0.15,
\quad U^*_h=\sum_iw_i u_{i,h}.
$$

V denotes valid finite-cost candidates; invalid rollouts get weight zero. J_min is the minimum valid cost, whose subtraction stabilizes exponentials without changing normalized weights. Lambda_M controls concentration: a small value emphasizes the best candidates. The resulting plan is limited again and its first command is used. The remaining plan is shifted for the next control interval. The diagnostic effective sample size is N_eff,MPPI=1/sum_i w_i²; it describes weight concentration, not independent task-trial coverage. No planner coefficient was tuned in the extension.

### PPO: policy, value, advantage and clipped optimization

**Proximal Policy Optimization (PPO)** trains an actor by limiting the effect of large probability-ratio changes on an empirical policy-gradient surrogate. A critic predicts future reward to reduce the variability of the actor's learning signal. These are training foundations for the preserved checkpoints; the extension does not train or update them. [PPO background](https://arxiv.org/abs/1707.06347).

The 25-component packed observation z includes edge-relative x, lateral y, cos/sin yaw, slab planar/yaw velocity, overhang, fingertip position/velocity, seven joint positions, cabinet height, conservative clearance, link clearance and a slack flag. The contact estimate is supplied to the external filter, not as an extra policy input component. History length zero means current-state input without stacked observation/action rows; it does not mean that the upstream pose filter has no memory.

The saved running normalization applies componentwise

$$
\tilde z_r=\operatorname{clip}\left(
\frac{z_r-m_r}{\sqrt{s_r^2+\epsilon_N}},-10,10\right),
\qquad\epsilon_N=10^{-8}.
$$

Here m_r and s_r² are saved observation mean and variance, and r indexes an observation component. These statistics are frozen in evaluation. The evaluated checkpoints use standard SB3 `ActorCriticPolicy` with an unsquashed diagonal Gaussian during training:

$$
\pi_\theta(a\mid\tilde z)=\mathcal N\!\left(m_\theta(\tilde z),
\operatorname{diag}(\exp(2\ell_\theta))\right).
$$

The actor produces mean m_theta and learned log standard deviations ell_theta. The three actual preserved checkpoints use this standard policy class; the optional `BoundedMeanPolicy` implementation is not the class used by these bundles. Their action distribution is not a tanh-squashed Gaussian. SB3 clips actions to the normalized environment box at execution. Deterministic evaluation requests the distribution mode, then enforces the box bounds and scales to physical velocity:

$$
a^{\mathrm{eval}}=\operatorname{clip}(m_\theta(\tilde z),-1,1),
\qquad u^{\mathrm{raw}}=0.5a^{\mathrm{eval}}\ \mathrm{m/s}.
$$

The norm/rate limits and any safety adapter act afterward. Component bounds alone would allow a diagonal vector with norm greater than 0.5 m/s; the common norm limit is therefore a separate operation. See [ppo_policy.py](v1/ppo_policy.py) and [the observation specification](v1/configs/obs_spec.yaml).

The critic V_phi estimates discounted future reward. For observed reward R_n and bootstrap mask b_n, the temporal-difference residual is

$$
\Delta_n^V=R_n+\gamma b_n V_\phi(\tilde z_{n+1})-V_\phi(\tilde z_n).
$$

Generalized Advantage Estimation combines these residuals with geometrically decreasing weight. Within an episode, the usual unrolled form is

$$
\hat A_n=\sum_{l\ge0}(\gamma\lambda_{\mathrm{GAE}})^l\Delta_{n+l}^V,
\quad \gamma=0.99,\quad\lambda_{\mathrm{GAE}}=0.95.
$$

Recursion stops at reset boundaries. True terminal states have no value bootstrap; time-limit truncations use SB3's terminal-observation/bootstrap handling. An advantage is how much better an action's observed return looks than the critic's baseline, not a safety margin. The return target is Ahat_n+V_old(z_n). SB3 standardizes minibatch advantages using their mean and standard deviation with a small numerical guard. [GAE background](https://arxiv.org/abs/1506.02438).

Let r_n(theta)=pi_theta(a_n|ztilde_n)/pi_old(a_n|ztilde_n), using the stored Gaussian training action/log density. The clipped surrogate is

$$
L_{\mathrm{clip}}(\theta)=\mathbb E_n\!\left[
\min\left(r_n(\theta)\hat A_n,
\operatorname{clip}(r_n(\theta),1-\epsilon_\pi,1+\epsilon_\pi)\hat A_n\right)\right],
\qquad\epsilon_\pi=0.2.
$$

The ratio compares how likely the same sampled action is under the new and collecting policies. Clipping limits one surrogate incentive; it does not guarantee a hard KL bound or bound the probability of physical failure. The implementation minimizes

$$
\mathcal L=-L_{\mathrm{clip}}
+0.5\,\mathbb E_n[(\hat R_n-V_\phi(\tilde z_n))^2]
-0.01\,\mathbb E_n[\mathcal H(\pi_\theta(\cdot\mid\tilde z_n))].
$$

Rhat is the return target and H is Gaussian entropy, which encourages action-distribution spread during training. Value clipping is disabled in the inspected checkpoints. The configured optimizer step size is 0.0003, minibatch size 256, epochs five and maximum gradient norm 0.5. The target KL is 0.01; the installed trainer stops an update sequence when its approximate KL exceeds 1.5 times that target. This is an optimization diagnostic, not a physical risk bound. Evaluation uses neither stochastic action sampling nor optimizer updates.

### Reward construction and terminal handling

Let Phi(z)=−|estimated overhang−target|. For the next observation, Phi is replaced by zero when the core reports a true termination; a timeout truncation retains its observed endpoint potential. The core reward combines

$$
R_n=10(0.99\Phi_{n+1}-\Phi_n)-0.1+0.1\Phi_{n+1}
-2[0.04-\hat d_{n+1}]_+-0.01 I_{\mathrm{slack}},
$$

plus 2(gap_n−gap_(n+1)) while contact has never previously been inferred, a one-time +1 for first inferred contact, +30 for success, −100 for a latched fall and −100 for unexpected robot contact. I_slack flags object/arm slack above 1e-6 or a QP fallback. These are utility weights from [the core](v1/env/core.py) and [configuration](v1/configs/env.yaml), not physical energies.

The expression gamma Phi_next−Phi_current is potential-based progress shaping. Additional penalties, termination logic, noisy partial observations and the other reward terms remain part of the actual objective; a policy-invariance theorem for an ideal shaping term is not asserted for the complete implementation. Training additionally normalizes reward by a running discounted-return standard deviation and clips at ten; evaluation does not update or normalize rewards. In the PPO/GAE training equations, R_n uses that normalized reward when normalization is enabled; the equation in this subsection describes the raw task reward. Reward, success rate, fall rate and QP conflict rate answer different questions.

### Friction estimation as a conditional grid posterior

Under ideal level sliding with constant Coulomb friction, m dv/dt=−mu m g along the direction of motion. Mass cancels in this simplified equation, giving stopping time v_0/(mu g), path length v_0²/(2mu g), and positive x advance ||v_0||[v_x,0]₊/(2mu g) when direction remains fixed. This does not make mass irrelevant to arm contact, impacts, rotation or the full simulator. The observed contact model does not satisfy every ideal constant-deceleration acceptance condition.

The estimator discretizes effective friction at

$$
\mu_j=0.05+0.001j,\quad j=0,\ldots,950,
\qquad p_j^{(0)}=\frac{1-\omega_0}{951}+\omega_0\,1_{j=0},\quad\omega_0=0.2.
$$

The lower atom is additional probability mass at the first grid point, on top of its uniform component. The posterior is reset for every independent episode. It is not shared learning across scene seeds.

Public planar velocity is low-pass filtered with alpha=1−exp(−Delta_t/tau_v), tau_v=0.04 s; spin uses tau_omega=0.1 s. A candidate segment requires inferred contact to be known and false, filtered speed **greater than** 0.06 m/s and absolute filtered spin at most 0.5 rad/s. Contact, unknown contact, speed/spin failure or a sample gap greater than 0.081 s ends a segment. These are gates on public evidence, not on true friction or true contact.

Discard the first 0.12 s of a segment and denote retained sample times/speeds by (t_i,s_i), i=1,...,N. With centred sums S_tt=sum_i(t_i−tbar)², the ordinary least-squares speed slope and residuals are

$$
\hat\beta=\frac{\sum_i(t_i-\bar t)(s_i-\bar s)}{S_{tt}},\quad
 e_i=s_i-[\bar s+\hat\beta(t_i-\bar t)],\quad
 \tilde\mu=-\hat\beta/g.
$$

Beta has acceleration units; mu_tilde is dimensionless. Fit quality is R²=1−sum_i e_i²/sum_i(s_i−sbar)², or zero when the speed scatter is zero. The unchanged acceptance rules require N≥6, retained duration T_fit>0.2 s, −beta≥0.05 m/s², R²≥0.35 and mu_tilde≤1.0. At regular 40 ms sampling, the strict duration gate can require seven fitting samples even though the nominal sample-count minimum is six. A measured coefficient below 0.05 is not separately rejected; the posterior grid remains truncated at 0.05.

To account partially for correlated samples,

$$
N_{\mathrm{eff,fric}}=\max(2,\min(N,T_{\mathrm{fit}}/0.08)),\qquad
\operatorname{Var}(\hat\beta)=\frac{\sum_i e_i^2}{(N-2)S_{tt}}\frac{N}{N_{\mathrm{eff,fric}}},
$$

$$
\sigma_\mu=\sqrt{\operatorname{Var}(\hat\beta)/g^2+0.06^2}.
$$

This effective-sample correction and likelihood floor express modelling choices; they do not certify independence or calibration. Let ell_j=−0.5((mu_j−mu_tilde)/sigma_mu)². The implemented relative likelihood and Bayes update are

$$
L_j=(1-\eta)\exp(\ell_j-\max_r\ell_r)+\eta,\quad\eta=0.05,
\qquad p_j^+=\frac{p_j^-L_j}{\sum_rp_r^-L_r}.
$$

The constant contamination floor is added after rescaling the Gaussian-shaped likelihood. It should not be confused with a separately validated real-world outlier probability. One completed accepted segment contributes one update. The stored posterior mean, standard deviation, information gain and conservative working coefficient are

$$
\bar\mu=\sum_jp_j\mu_j,\quad
\sigma_{\mathrm{post}}=\sqrt{\sum_jp_j(\mu_j-\bar\mu)^2},\quad
D_{\mathrm{KL}}(p\|p^{(0)})=\sum_jp_j\log\frac{p_j}{p_j^{(0)}},
$$

$$
\hat\mu=\min\{\mu_j:\sum_{r\le j}p_r\ge0.05\}.
$$

The fifth percentile is a posterior quantile under the specified grid/model, not a guaranteed physical lower bound. It can remain at 0.05 while the posterior distribution or standard deviation changes. This explains why identical working friction does not imply identical estimator bookkeeping. See [friction_estimator.py](v1/friction_estimator.py).

### From empirical coast allowance to a scalar command bound

Use k_c=1.5, epsilon_c=0.00029 m, tau_h approximately 0.009738 s, delta=0.005 m, g=9.81 m/s² and T_eff approximately 0.07765 s. The rotational quantities are

$$
\rho_R=\sqrt2c,\qquad
\Omega_R=\omega_{\max}+\sin(\theta_{\max})\omega_{\mathrm{roll,max}},\qquad
b_R=\rho_R\Omega_R.
$$

Rho_R has length units, Omega_R is a projected angular-rate allowance and b_R is a velocity allowance. Maximum tilt theta_max=0.05 rad, yaw-spin cap omega_max=0.5 rad/s, roll-rate cap approximately 3.89683 rad/s and integrated angle budget Theta approximately 0.203867 rad come from the stored empirical envelope. Theta is an integrated motion budget, not the current yaw angle.

For public estimated planar velocity v, define s_R=||v||₂+b_R and w_x=[v_x+b_R]₊. The modelled positive-x advance and remaining margin are

$$
U_x(v,\hat\mu)=\frac{s_Rw_x}{2\hat\mu g}
+k_c(\epsilon_c+\tau_hw_x)+\rho_R\min(\Theta,2),
\qquad h_R=d-\delta-U_x-T_{\mathrm{eff}}[v_x]_+.
$$

Every term in h_R has length units. The Coulomb term grows as assumed friction decreases; the other terms reserve clearance for empirical displacement, speed-dependent uncertainty, rotation and response delay. T_eff combines response allowance, a control interval and perception allowance. A nonnegative model margin says that the modelled reserve fits within the estimated clearance. It does not establish the model's assumptions or actual contact authority.

The implemented command calculation conservatively substitutes the speed cap V into the speed-dependent coefficient. Define

$$
K_R=\frac{V+b_R}{2\hat\mu g}+k_c\tau_h,
\qquad C_R=d-\delta-k_c\epsilon_c-\rho_R\min(\Theta,2).
$$

K_R has units of seconds and C_R of metres. Solve

$$
K_R[u_x+b_R]_++T_{\mathrm{eff}}[u_x]_+\le C_R.
$$

When C_R<0 no command satisfies this model inequality. For C_R≥0 the maximum permitted x command is exactly the piecewise expression

$$
B_R(d)=
\begin{cases}
C_R/K_R-b_R,&0\le C_R<K_Rb_R,\\
(C_R-K_Rb_R)/(K_R+T_{\mathrm{eff}}),&C_R\ge K_Rb_R.
\end{cases}
$$

The first branch is a braking/negative-command regime. Positive x commands require C_R>K_R b_R. The implementation marks infeasible states and can return a maximal-retreat fallback rather than claiming that an impossible margin has been restored. See [rotation_rate_bound](v1/rotation_filter.py).

Consequently the positive-push clearance threshold is

$$
d_*=\delta+k_c\epsilon_c+\rho_R\min(\Theta,2)+K_Rb_R.
$$

At zero yaw, o_*=a−c−d_*≈29.58 mm for mu=0.05. Near the positive branch, B_R=(d−d_*)/(K_R+T_eff). If one additionally assumes fixed yaw, useful contact, negligible tracking error and object speed approximately equal to commanded x speed, the margin r=d−d_* would satisfy rdot≈−r/(K_R+T_eff), giving r(t)≈r(0) exp(−t/(K_R+T_eff)). This conditional calculation yields the approximately 0.63 s approach time constant. It is an explanatory local approximation; rotation, coasting, contact loss and slack prevent it from being a proof that the complete task is unreachable.

### Projection, contact authority and barrier-function background

Let the already speed-limited proposal be u_rate and the permitted command set be

$$
\mathcal U_B=\{u:\|u\|_2\le V,\ u_x\le B_R\}.
$$

If B_R<−V this intersection is empty, and the implementation returns (−V,0) with an infeasibility flag. Otherwise, when the proposal's x component exceeds B_R, it sets u_x=B_R and clips its lateral component to ±sqrt(V²−B_R²). The unchanged proposal is retained when no modification is needed. A separated/no-authority guard returns the speed-limited proposal without asserting an object constraint. This is a conditional intervention, not an ability to pull a slab that has lost contact.

For conceptual context, a continuous-time control-affine model Xdot=f(X)+G(X)u can use a control barrier function h and condition L_f h+L_G h u+alpha(h)≥0 to seek forward invariance of {X:h(X)≥0}. L_f h and L_G h are directional derivatives. Such a theorem needs its regularity, feasible-control and model assumptions. The project's contact dynamics, noisy state, empirical reserve, slacks and sampling do not automatically meet those hypotheses. Its rotation bound is the implemented stopping-clearance inequality above, not a globally certified CBF for the entire simulator. [CBF-QP background](https://arxiv.org/abs/1609.06408).

### Arm quadratic program and servo realization

The QP decision is y=(qdot,s_obj,s_arm): seven joint velocities and two nonnegative slacks. J_xy and J_z map joint velocity to planar/vertical fingertip velocity; J_rot maps to angular velocity. The objective is

$$
\begin{aligned}
\min_y\quad &w_{xy}\|J_{xy}\dot q-u_{\mathrm{applied}}\|_2^2
+w_z\|J_z\dot q-k_z(z_{\mathrm{des}}-z)\|_2^2\\
&+w_{\mathrm{rot}}\|J_{\mathrm{rot}}\dot q-k_{\mathrm{rot}}e_{\mathrm{rot}}\|_2^2
+w_{\mathrm{post}}\|\dot q-k_{\mathrm{post}}(q_{\mathrm{post}}-q)\|_2^2\\
&+\lambda_q\|\dot q\|_2^2+w_{\mathrm{obj}}s_{\mathrm{obj}}^2+w_{\mathrm{arm}}s_{\mathrm{arm}}^2.
\end{aligned}
$$

The targets preserve push height, hand orientation and a posture reference while tracking the planar proposal. The regularizer lambda_q=0.0001 discourages unnecessary joint velocity. The configured weights are w_xy=1, w_z=10, w_rot=1, w_post=0.001, w_obj=1000 and w_arm=1,000,000; k_z=k_rot=10 and k_post=1. The algebra is assembled as 0.5 y^T G_Q y−a_Q^T y for the `quadprog` solver. G_Q is a positive-definite cost matrix here, not the control-input matrix G in the conceptual CBF equation.

The optional object constraint is

$$
e_x^T J_{xy}\dot q-s_{\mathrm{obj}}\le B_R,
\qquad e_x=(1,0)^T.
$$

For each active robot collision sphere, let h_i be signed sphere-to-cabinet clearance, J_i its translational Jacobian and grad h_i the distance gradient. The implemented cabinet row is

$$
\nabla h_i^T J_i\dot q+s_{\mathrm{arm}}
\ge-\alpha_c(h_i-d_{\mathrm{cab}}),
\quad\alpha_c=5\ \mathrm{s}^{-1},\quad d_{\mathrm{cab}}=0.02\ \mathrm{m}.
$$

Rows activate when raw h_i<0.3 m. The shared arm slack softens active cabinet constraints. Large weights discourage slack but do not force it to zero. Unlimited nonnegative slacks can make the softened QP feasible even when an ideal zero-slack object-command set is empty; these are different notions of feasibility.

Joint velocity limits also constrain the integrated servo target q_tar. Componentwise, the code sets

$$
l_q=\min\left(0,\max\left[-\dot q_{\max},(q_{\mathrm{lo}}-q_{\mathrm{tar}})/\Delta_c\right]\right),
\quad
u_q=\max\left(0,\min\left[\dot q_{\max},(q_{\mathrm{hi}}-q_{\mathrm{tar}})/\Delta_c\right]\right),
\quad l_q\le\dot q\le u_q.
$$

The outer min/max keeps standing still admissible; q_lo/q_hi already include configured joint margins. The vectors l_q and u_q are joint-velocity bounds, not planar fingertip commands. Solved joint velocities are integrated into target positions and ramped over physics substeps, with gravity/bias and velocity feedforward for the position servos. This does not directly command slab velocity. If the QP fails its feasibility/finite-value checks, a damped least-squares fallback is used; required residual slacks are reported and barriers are not asserted as enforced. See [arm_qp.py](v1/env/arm_qp.py).

## B3 and N3 explained explicitly

B3 and N3 are **experiment/controller identifiers**, not counts, policy seeds or names of different neural-network architectures. A policy seed such as 12102 selects a checkpoint; B3 or N3 selects the safety treatment around that checkpoint. The authoritative factory is [make_safety](v1/eval/trained_ppo.py).

| Property | B3 | N3 |
|---|---|---|
| PPO checkpoint and normalization | Same selected frozen bundle | Same selected frozen bundle |
| Inference | Deterministic clipped Gaussian mode | Same inference rule |
| Public observation specification | Same 25-component packing | Same packing |
| Common speed/rate limits | Present | Present before the explicit filter override |
| Online friction estimator | No estimator used for object control | Causal grid posterior; working value is its fifth percentile |
| Rotation/coast command adapter | Absent | Present when the guard activates |
| Object row supplied to arm QP | Absent | Supplied when the adapter creates it |
| Robot QP, joint/cabinet limits and physics checks | Present | Present |
| Retrained specifically for this method | No | No |

B3 still fills the common diagnostic fields: for example, `mu_hat` is set to the configured nominal 0.35 when no object filter is present. This is a logging placeholder, not a learned or true friction estimate, and a logged barrier scalar does not mean B3 enforces an object row.

At a common observation z, let P_theta(z) denote the same PPO physical request and L the common norm/rate limiter. B3 follows

$$
u^{B3}_{\mathrm{rate}}=L(P_\theta(z)),
\qquad \dot q^{B3}=\operatorname{QP}(u^{B3}_{\mathrm{rate}},\ \text{no object row}).
$$

N3 first updates its friction estimator from public state, then follows

$$
\hat\mu_n=Q_{0.05}(p_n),\qquad
(u^{N3}_{\mathrm{applied}},\mathcal C_{\mathrm{obj}})
=\operatorname{RotationFilter}(z,L(P_\theta(z)),\hat\mu_n),
$$

$$
\dot q^{N3}=\operatorname{QP}(u^{N3}_{\mathrm{applied}},\mathcal C_{\mathrm{obj}}).
$$

C_obj is either the linear object constraint or no row when there is no asserted authority/activation. The same checkpoint would return the same proposal at the same input. However, after a filter changes motion, the next observations can differ, so the two closed-loop PPO proposal sequences need not remain equal. Comparing final outcomes without this feedback distinction would misdescribe the experiment.

N2 is the MPPI counterpart of N3's adaptive object adapter. B1 is the corresponding unfiltered MPPI baseline. B2 and B5 use a distance-only adapter with x-command bound 5(d−delta). N1 uses nominal mapped friction with the rotation adapter. Oracle supplies privileged true mapped friction. Fixed-0.05 uses the same approved adapter with a disabled estimator. The declared fixed-mu variants substitute another listed constant; they are not new PPO networks or retrained policies.

**A concrete matched example:** policy 12102 on ID scene 3021 succeeds under B3 and falls under N3 in the animation gallery. **An aggregate counterexample to a simplistic ranking:** for that policy, B3 and N3 each have ten falls over 80 scenes, while the matched analysis identifies nine prevented and nine introduced falls. The same total can therefore represent different failed scenes. N3's fewer OOD falls across policies does not imply uniformly safer ID behaviour or preserved completion.


## Empirical calibration and validation scope

The physical reference programme compares elliptic and pyramidal friction cones, fits coast allowances and arm response, constructs a rotation budget, and evaluates a privileged release apparatus. These datasets support the implemented empirical model, with important qualifications:

- Elliptic contact reduces measured directional variation substantially relative to pyramidal contact, but neither cone passes the complete constant-deceleration acceptance gate. The effective-friction map is a reference coefficient, not a certified lower bound.
- The preserved coast archive contains 256 fit and 177 validation coasts. All 177 satisfy the recorded linear and constant allowances; the worst underprediction/allowance ratios are approximately 0.658 and 0.662.
- Arm response models pass the specified 0.95 validation R² threshold at the checked speeds. Free-space response validation does not by itself validate contact release.
- Rotation-budget fitting uses 1,202 selected coasts from 1,209 preserved inputs. Seven unselected entries have no archived trajectories or recorded exclusion causes. The fit is not an independent validation on those same inputs.
- Mechanical release tests use privileged preparation, true state and a diagnostic target distinct from the placement task. Their 776 preserved specimens are not 776 successful placement episodes.

These limitations motivate the extension's focus on exact ablation, estimator eligibility, task failures and matched outcome transitions rather than an assertion of formal safety.

## Research extensions implemented

The extension imports the unchanged v1 code through `EDGE_SLIDE_V1`. It subclasses, wraps and substitutes classes inside its own evaluation processes. Original files, checkpoints, scene physics, estimator acceptance thresholds and control objectives are preserved.

| Component | Work performed | Purpose |
|---|---|---|
| Fixed-friction filter | Disabled estimator with effective mu fixed at 0.05; separate factory for declared sensitivity values | Isolate the observed contribution of online estimation |
| Evaluation harness | Reuse manifests, worker initialization, episode runners and executor | Preserve scenes, checkpoints, seeds and outcome contracts |
| Freeze and comparison | Source-hash freezes; reference array digests; exact field-partitioned comparison | Make integrity and behavioural equivalence auditable |
| Estimator diagnostics | Candidate segments, eligibility/fitting windows, rejection reasons and shadow replay | Explain what evidence reaches the unchanged estimator |
| Timeout diagnostics | Endpoint, progress, contact/authority, proposal and filter-exposure summaries | Separate observed timeout patterns |
| Matched accounting | Directional gained/lost successes and introduced/prevented falls | Prevent net totals from hiding opposing changes |
| Bound geometry | Static positive-push threshold over mu and yaw, related to episode endpoints | Quantify a possible completion bottleneck |
| Timing analysis | Per-source compute samples, ECDFs, percentiles and strict 40 ms exceedance | Distinguish host/load conditions |
| Animation verification | Physical 3D replay and full-box planar projection, checked against saved arrays | Connect numerical evidence to visible motion |

The diagnostic trailing-segment check runs on a deep copy. Fixed-run estimator replay is a counterfactual analysis of the recorded public inputs; the fixed controller never uses those replayed estimates. No retraining, estimator redesign, threshold relaxation or parameter selection was performed.

## Experimental cohorts and accounting

The original reference evaluation covers 1,100 baseline runs, 720 trained-policy runs and a separate 45-run PPO validation cohort. The baseline total includes 480 main method-scene runs, 20 B6 subset runs and 600 friction-ratio sweep runs. These counts must not be added to the extension as independent scenes.

| Fresh extension cohort | Episode-runs | Coverage |
|---|---:|---|
| Adaptive versus fixed 0.05 | 640 | 80 MPPI + 240 PPO cells per variant |
| Declared fixed-mu sensitivity | 1,280 | 80 MPPI + 240 PPO cells at each of four settings |
| Serial timing | 160 | 20 MPPI + 60 PPO cells per variant |
| Fresh B3 comparison | 240 | All three policies on the same 80 scenes |
| Total fresh experimental episode-runs | 2,320 | Complete declared coverage |

All 2,320 declared runs are present, with zero execution errors and zero missing trajectories. Task failures remain in the tables. The 80 full-cohort scenes comprise 50 ID and 30 OOD scenes. PPO evaluates the same scenes and perception seeds under three policies, so per-policy results are primary and pooled rows are descriptive only. No pooled confidence interval, bootstrap interval or significance claim is made.

Matching uses family, split, scene seed and training seed. Missing or execution-error cases remain in denominators. Placement error includes recorded failure endpoints and discloses the endpoint count. Exposure rates use summed intervention/conflict counts divided by summed control intervals, multiplied by 1,000. A filter intervention uses the original elementwise tolerance of 1e-12; object and arm conflict exposure uses slack greater than 1e-6.

## Original fixed-cohort results

The following table summarizes preserved reference outcomes. S/F/T/C denote success, fall, timeout and link collision. The PPO rows combine dependent policies descriptively; B6 uses its smaller subset.

| Method | n | S | F | T | C | Mean endpoint error (mm) |
|---|---|---|---|---|---|---|
| S0 | 80 | 24 | 31 | 25 | 0 | 34.24 |
| B1 | 80 | 49 | 23 | 8 | 0 | 23.36 |
| B2 | 80 | 49 | 15 | 16 | 0 | 19.76 |
| B6 (subset) | 20 | 16 | 3 | 1 | 0 | 11.62 |
| N1 | 80 | 49 | 18 | 13 | 0 | 22.35 |
| N2 | 80 | 15 | 0 | 65 | 0 | 12.59 |
| Oracle | 80 | 75 | 0 | 5 | 0 | 5.33 |
| B3 | 240 | 134 | 20 | 86 | 0 | 20.75 |
| B5 | 240 | 129 | 19 | 92 | 0 | 24.02 |
| N3 | 240 | 54 | 11 | 175 | 0 | 51.79 |

Nominal MPPI performs well on ID scenes but poorly under the low-friction shift. B1 records 48/50 ID successes and 1/30 OOD successes, with 22/30 OOD falls. Distance filtering B2 reduces OOD falls to 15/30 but has no OOD successes. N2 has no observed falls on these 80 scenes, while recording 65 timeouts. Oracle records 75 successes with no observed falls, using privileged mapped friction.

PPO also shows a completion/fall tradeoff. B3 records 134 successes and 20 falls across the 240 dependent policy-scene cells; N3 records 54 successes and 11 falls. On ID, B3 has no falls while N3 has eight. On OOD, B3 has 20 falls while N3 has three. The aggregate fall decrease therefore conceals introduced failures on a different split.

![Original controller outcomes](v1/media/trained_comparison.png)

The original figure's PPO range bars show the full policy-seed range, not a confidence interval. Per-policy results, rather than a claim of independent pooled replication, govern interpretation here.

### Original planner-assumption sweep

The original 600-run sweep changes a hypothesized effective coefficient using ratios 0.50, 0.75, 1.00, 1.50 and 2.00 relative to mapped reference friction. The effect is method-specific: the planner receives the hypothesis, B2/N1 also use it in the filter, N2 retains its own estimator, and Oracle retains its privileged friction channel. Actual scene physics stays unchanged. This is distinct from the extension's fixed-filter-mu experiment.

| Method | 0.50 | 0.75 | 1.00 | 1.50 | 2.00 |
|---|---|---|---|---|---|
| B1 | 20/20 | 20/20 | 20/20 | 19/20 | 18/20 |
| B2 | 20/20 | 20/20 | 20/20 | 20/20 | 20/20 |
| B6 | 20/20 | 20/20 | 20/20 | 20/20 | 20/20 |
| N1 | 20/20 | 20/20 | 20/20 | 20/20 | 20/20 |
| N2 | 6/20 | 4/20 | 6/20 | 3/20 | 5/20 |
| Oracle | 20/20 | 20/20 | 20/20 | 20/20 | 20/20 |

Each cell is successful placements out of 20 fixed ID scenes. All 600 original ratio-sweep runs have zero recorded falls; other outcomes are timeouts. The result does not address OOD fall suppression. It also does not imply that changing every method's friction hypothesis produces an equivalent ablation.

### Robot-level and intervention measurements

In the original references, N2 modifies commands in 10,392 of 14,496 control intervals, approximately 716.9 interventions per 1,000 controls. N3 modifies 16,464 of 41,913 controls, approximately 392.8 per 1,000. Both have zero recorded object-slack exceedances, but this does not imply successful placement or uniformly better tracking. N3 exceeds the 3 mm fingertip-height criterion in 61/240 episodes, compared with B3's 26/240. All original main/subset methods record zero arm-slack exceedances, link-collision terminations and execution errors; the new fixed-mu sensitivity has its separately reported collision outcomes.

These metrics separate object completion, object fall, QP conflict, robot tracking and unexpected contact. One measurement cannot substitute for the others.

## Adaptive versus fixed-friction ablation

The fixed-0.05 filter retains the approved rotation envelope, contact guard, scalar bound, projection and QP coupling, while removing estimation. Its effective friction is a declared modelling constant equal to the adaptive estimator grid floor and initial posterior fifth percentile. It is not the true friction of every scene.

| Family | Matched pairs | Adaptive S/F/T | Fixed 0.05 S/F/T | Gained/lost successes | Prevented/introduced falls |
|---|---:|---:|---:|---:|---:|
| MPPI N2 | 80 | 15 / 0 / 65 | 15 / 0 / 65 | 0 / 0 | 0 / 0 |
| PPO N3, descriptive across policies | 240 | 54 / 11 / 175 | 54 / 11 / 175 | 0 / 0 | 0 / 0 |

All 320 pairs are physically identical under the explicit comparison partition. Posterior standard deviation differs in all pairs, and accepted-segment bookkeeping differs in one MPPI episode and 15 PPO episodes. These differences do not change the applied actions, physical trajectories or task outcomes in this cohort.

Fresh adaptive N2 and N3 also reproduce the archived references in 80/80 and 240/240 cases, including all scientific trajectory digests. Fresh B3 reproduces its reference in 240/240 cases, giving 560/560 reference-validation passes across these three checks.

Variant comparisons use exact elementwise equality, with atol=rtol=0 and equal NaNs. Timing fields are excluded. `mu_post_std` and `friction_segments` are estimator bookkeeping; identifiers are separate; mu-dependent barrier/bound fields are reported separately; remaining non-timing fields form the physical/action/event partition. This partition prevents a posterior bookkeeping change from being mistaken for a changed motion trajectory.

![Matched adaptive and fixed outcomes](extensions/results/outcome_matched.png)

## Estimator and timeout diagnostics

### Estimator eligibility

The causal estimator uses a grid from 0.05 to 1.0 with 951 points and a 20% prior atom at the lower boundary. Candidate coasts require speed greater than 0.06 m/s, spin at most 0.5 rad/s, sufficient samples, acceptable deceleration fit and uninterrupted eligibility. A 120 ms transient is discarded, followed by a fitting-duration requirement greater than 200 ms and at least six samples. An eligible segment therefore needs more than approximately 320 ms before the duration gate can be satisfied.

The effective estimate used by the adaptive filter remains exactly 0.05 throughout all 320 adaptive episodes. Only 1/80 MPPI and 15/240 PPO episodes have accepted segments. Of 8,755 rejected candidate segments, 8,748 are classified as insufficient duration or sample count. Rejection evidence therefore points primarily to an eligibility-window bottleneck before the later fitting/likelihood stages. It does not establish estimator accuracy at high friction.

Offline replay of the unchanged estimator on the recorded public observation streams agrees with the live diagnostics in 320/320 adaptive cases. Fixed-run replay is explicitly counterfactual. Candidate segments are not independent experimental outcomes and must not be counted as extra task trials.

![Candidate segment durations](extensions/results/segment_eligible_durations.png)

### Timeout patterns

Timeout labels describe co-occurring observations over the final 50 control intervals. The deterministic first-match rules distinguish endpoints beyond or inside the band, filter-capped approaches, separation without authority, proposals that do not advance, and other short-of-band stops. They are diagnostic labels, not causal attributions.

| Controller/policy | Timeouts | Filter-capped approach | Separated/no authority | Proposal not advancing | Other |
|---|---:|---:|---:|---:|---:|
| MPPI N2 | 65 | 31 | 34 | 0 | 0 |
| PPO N3 policy 12100 | 37 | 27 | 5 | 1 | 4 |
| PPO N3 policy 12101 | 68 | 7 | 53 | 4 | 4 |
| PPO N3 policy 12102 | 70 | 35 | 31 | 3 | 1 |

The labels are mutually exclusive under the specified first-match rule. A separate flag can identify filter capping over much of an episode. Different policies show different mixes of contact loss, command limitation and lack of forward proposal; a single explanation for all timeouts would overstate the evidence.

Representative diagnostic traces use the lowest-scene-seed timeout and success in each family/split, with the lowest available PPO policy seed. The full label rules and all aggregate rows are retained in the selected results.

## Static band-reachability calculation

The geometric analysis evaluates the original rotation-rate bound without changing it. At effective mu=0.05 and yaw=0, positive pushing is permitted only up to approximately 29.58 mm leading-edge overhang, just short of the 30 mm lower edge of the placement band. Required conservative clearance is approximately 30.42 mm:

| Contribution | Clearance allowance |
|---|---:|
| Geometric delta | 5.00 mm |
| k times epsilon | 0.435 mm |
| Integrated rotation allowance | 8.65 mm |
| Rotation-related speed reserve | 16.34 mm |
| Total | 30.42 mm |

Near this threshold, the implemented bound has slope about 1.58/s, corresponding to an approximately 0.63 s approach time constant if that bound alone governs forward motion. MPPI timeouts end at a median 26.84 mm overhang and median absolute yaw approximately 0.052 rad, with a median yaw-adjusted threshold gap about 4.05 mm. Successful MPPI endpoints have a larger median absolute yaw, approximately 0.341 rad, which changes leading-edge geometry.

This is a static constraint calculation, not a simulated success guarantee or proof of timeout causation. It omits lateral motion, post-release coast, perception error and QP slack. Other PPO policies often stop much farther below the threshold. The endpoint distributions and complete mu/yaw grid are retained for inspection.

## Declared fixed-friction sensitivity

The extension evaluates effective mu in {0.06,0.08,0.10,0.20}, alongside the original adaptive and fixed-0.05 conditions. This changes the declared safety-filter friction assumption while preserving scenes, actual physics, proposal settings, policy checkpoints, random streams and all other controller parameters. It is a sensitivity study, with no tuning, threshold relaxation or method selection.

The table reports S/F/T/C counts over the 80 ID+OOD scenes per column. Each PPO policy remains separate. Adaptive results equal the fixed-0.05 row exactly.

| Declared mu / method | MPPI N2 S/F/T/C | PPO 12100 S/F/T/C | PPO 12101 S/F/T/C | PPO 12102 S/F/T/C |
|---|---|---|---|---|
| 0.05 | 15 / 0 / 65 / 0 | 42 / 1 / 37 / 0 | 12 / 0 / 68 / 0 | 0 / 10 / 70 / 0 |
| 0.06 | 47 / 0 / 33 / 0 | 57 / 1 / 22 / 0 | 17 / 0 / 63 / 0 | 0 / 6 / 74 / 0 |
| 0.08 | 78 / 0 / 2 / 0 | 74 / 0 / 6 / 0 | 13 / 0 / 67 / 0 | 5 / 1 / 74 / 0 |
| 0.10 | 76 / 1 / 3 / 0 | 71 / 0 / 9 / 0 | 13 / 1 / 66 / 0 | 11 / 2 / 67 / 0 |
| 0.20 | 53 / 8 / 17 / 2 | 61 / 4 / 15 / 0 | 33 / 6 / 41 / 0 | 21 / 6 / 53 / 0 |
| Archived Oracle, separate method | 75 / 0 / 5 / 0 | — | — | — |

At mu=0.08, MPPI records 78 successes and no falls in the declared cohort. That observation does not make the setting a certified or selected controller. Increasing to 0.10 produces a fall; at 0.20 there are eight falls and two link collisions. PPO responses differ substantially across policies. Policy 12101 has little completion change at the intermediate assumptions, while policy 12102 remains poor on ID even when some OOD placements improve. The separately labelled Oracle row uses privileged true mapped friction and cannot be interpreted as another fixed-mu point.

All sweep pairs differ in the physical/action/event partition relative to their adaptive counterpart. Changes in final outcomes occur in 36, 63, 64 and 54 MPPI pairs, and in 48, 60, 77 and 112 PPO pairs, respectively for the four settings. Exact comparison reports retain the first divergence step and every transition. A net success total can hide both gained and lost successes, just as a net fall decrease can hide introduced falls.

![Declared fixed-friction sensitivity by split and policy](extensions/results/sensitivity.png)

## Matched B3-to-N3 fall analysis

The B3-to-N3 comparison uses the same trained policy, scene and perception stream within each pair. It reports event transitions rather than attributing every change to a particular physical mechanism. A success-to-fall pair has both a lost-success flag and an introduced-fall flag; the primary transition class gives falls precedence for display.

| PPO policy | B3 S/F/T | N3 S/F/T | Falls introduced | Falls prevented | Successes gained | Successes lost |
|---|---|---|---|---|---|---|
| 12100 | 52 / 4 / 24 | 42 / 1 / 37 | 1 | 4 | 13 | 23 |
| 12101 | 33 / 6 / 41 | 12 / 0 / 68 | 0 | 6 | 4 | 25 |
| 12102 | 49 / 10 / 21 | 0 / 10 / 70 | 9 | 9 | 0 | 49 |

Across the dependent policy-scene cells, N3 introduces eight ID falls among 150 evaluations: one under policy 12100 and seven under 12102. All eight were B3 successes. It introduces two more OOD falls, both under 12102, while preventing 19 of B3's 20 OOD falls; one OOD fall is shared. Across ID+OOD, nine introduced falls were B3 successes and one was a B3 timeout.

All 240 declared pairs remain in the matched table. There are 133 outcome-changing pairs, including 29 fall-change pairs: ten introduced and 19 prevented. Net totals conceal these opposing directions. Policy 12102 has ten falls under each method, yet nine particular falls are prevented and nine different falls are introduced.

For all ten introduced-fall pairs, applied commands first differ and the N3 filter first modifies the command at control-record times 0.12–0.16 s. First recorded state differences occur in those same control records. Every final N3 coast-safe record has `contact_true=False`. These are observed event sequences, not continuous-time causality estimates. They show why a logged barrier value must be interpreted together with the information and contact assumptions supporting it.

Detailed evidence includes the first command/state difference, command modification, release timing, true-contact history, filter status/guard history, final yaw, overhang and speed. Event times have 40 ms control-record resolution. The introduced-fall trace figures include all ten cases, grouped by policy, rather than a visually selected subset.

## Controller-compute timing

Controller compute is planning or policy inference plus the object filter plus the arm QP. It excludes reset, physics, rendering, sensing and communication. A control exceeds the budget only when its compute is strictly greater than 40 ms. Percentiles use NumPy's linear interpolation over individual control samples.

| MPPI source | Variant | Controls | Controls >40 ms | Exceedance | p50 (ms) | p95 (ms) |
|---|---|---|---|---|---|---|
| Fresh concurrent | adaptive | 14,496 | 13,632 | 94.04% | 51.31 | 63.95 |
| Fresh concurrent | fixed005 | 14,496 | 13,811 | 95.27% | 50.98 | 63.62 |
| Fresh serial | adaptive | 3,470 | 82 | 2.36% | 27.12 | 35.00 |
| Fresh serial | fixed005 | 3,470 | 53 | 1.53% | 26.37 | 32.09 |
| Archived | archived_original | 14,496 | 13,860 | 95.61% | 51.70 | 64.70 |

The concurrent MPPI runs spend approximately 96% of controller compute in planning. The large difference between concurrent and serial measurements demonstrates host/load sensitivity. The serial cohort uses the first ten ID and first ten OOD scenes, with all three PPO policies, one worker and no live diagnostics. Single-threaded coordinator post-processing overlapped the first part of the serial adaptive MPPI run, which limits an interpretation of that source as perfectly isolated.

Archived N3 compute has p95 approximately 1.43 ms; fresh concurrent N3 p95 is around 4 ms and fresh serial p95 around 1.1 ms. The fresh concurrent fixed-PPO run contains one approximately 94 ms control, despite its very small overall exceedance fraction. Per-policy samples and extremes remain in the timing table.

Archived host/configuration information is incomplete. Archived, concurrent and serial sources remain separate; their controls are never pooled into a cross-host timing distribution. The new animation runs deliberately include rendering overhead and are not added to the timing comparison. Fast offline computation does not establish safe real-time execution on a robot.

![Compute-time distributions, kept separate by source](extensions/results/timing_ecdf.png)

## Verified animation gallery

The gallery contains six matched comparisons, each shown as a perspective 3D simulation and a top-down planar motion view. Each predicate is explicit and then selects the smallest eligible scene seed. The demonstrations are chosen after observing outcomes and are illustrations, not an unbiased sample or a new evaluation cohort. The selection file records every predicate and its eligible-pair count.

The 3D view is rendered from a deterministic replay of the actual articulated-arm and free-body simulation. The planar view projects all eight physical slab-box corners into x-y coordinates, retaining the effect of roll and pitch rather than assuming the object stays flat. It marks true centre of mass, fingertip and the object-centre trail. Both panels in a comparison use the same planar scale. The green stripe marks the desired leading-edge position, not a target for the slab centre.

Frames share a simulation-time axis. Display sampling is 80 ms, both terminal instants are retained, shorter episodes hold their last state with an explicit label, and the final image is held for one second. Playback is 1x simulation time; browser playback and GIF rendering are not real-time controller measurements.

Before accepting a rendered case, the tool checks the scientific episode fields and all non-timing trajectory arrays against the selected recorded run. Array verification includes dtype, shape and raw-content digests. Timing and transport/provenance fields are excluded under the documented original rules. Rendering never advances the simulator and evaluator-only visualization data do not enter the controller.

### Animation 1: Adaptive and fixed 0.05: the same timeout

Scene **3000**, **eval_id**. Ordered outcomes: **timeout → timeout**. The smallest matching scene seed is selected from **40** eligible pairs under the stated predicate.

The identical short-of-band motion illustrates the exact adaptive/fixed-0.05 equivalence. This single example accompanies, rather than substitutes for, the full 320-pair check.

**Perspective 3D simulation**

![Adaptive and fixed 0.05: the same timeout — 3D](media/results/mppi_identical_timeout_3d.gif)

**Top-down planar object motion**

![Adaptive and fixed 0.05: the same timeout — planar](media/results/mppi_identical_timeout_planar.gif)

### Animation 2: Declared friction sensitivity: timeout to success

Scene **3000**, **eval_id**. Ordered outcomes: **timeout → success**. The smallest matching scene seed is selected from **40** eligible pairs under the stated predicate.

The same ID scene times out under adaptive N2 and succeeds under the declared fixed-0.08 assumption. This is one of the reported sensitivity transitions, not a selected coefficient recommendation.

**Perspective 3D simulation**

![Declared friction sensitivity: timeout to success — 3D](media/results/mppi_sensitivity_completion_3d.gif)

**Top-down planar object motion**

![Declared friction sensitivity: timeout to success — planar](media/results/mppi_sensitivity_completion_planar.gif)

### Animation 3: OOD friction sensitivity: success and fall

Scene **4002**, **eval_ood**. Ordered outcomes: **success → fall**. The smallest matching scene seed is selected from **6** eligible pairs under the stated predicate.

A low-friction OOD scene succeeds at the declared 0.08 assumption and falls at 0.20. This illustrates why the completion changes must be considered together with introduced failure modes.

**Perspective 3D simulation**

![OOD friction sensitivity: success and fall — 3D](media/results/mppi_ood_fall_3d.gif)

**Top-down planar object motion**

![OOD friction sensitivity: success and fall — planar](media/results/mppi_ood_fall_planar.gif)

### Animation 4: Matched PPO: a fall introduced under N3

Scene **3021**, **eval_id**; policy **12102**. Ordered outcomes: **success → fall**. The smallest matching scene seed is selected from **7** eligible pairs under the stated predicate.

The same preserved PPO policy places the slab successfully as B3 and falls as N3. The trace is one of the seven introduced ID falls for policy 12102, not evidence that all filters or all scenes behave this way.

**Perspective 3D simulation**

![Matched PPO: a fall introduced under N3 — 3D](media/results/ppo_introduced_id_fall_3d.gif)

**Top-down planar object motion**

![Matched PPO: a fall introduced under N3 — planar](media/results/ppo_introduced_id_fall_planar.gif)

### Animation 5: Matched PPO: fall prevented, placement unfinished

Scene **4002**, **eval_ood**; policy **12100**. Ordered outcomes: **fall → timeout**. The smallest matching scene seed is selected from **3** eligible pairs under the stated predicate.

B3 falls while N3 avoids a fall but times out. The observed fall prevention does not amount to successful placement.

**Perspective 3D simulation**

![Matched PPO: fall prevented, placement unfinished — 3D](media/results/ppo_prevented_ood_fall_3d.gif)

**Top-down planar object motion**

![Matched PPO: fall prevented, placement unfinished — planar](media/results/ppo_prevented_ood_fall_planar.gif)

### Animation 6: PPO friction sensitivity: timeout to success

Scene **3001**, **eval_id**; policy **12100**. Ordered outcomes: **timeout → success**. The smallest matching scene seed is selected from **21** eligible pairs under the stated predicate.

For policy 12100, this ID case changes from an adaptive-N3 timeout to a fixed-0.08 success. Other policies and OOD scenes retain the different outcomes reported in the full sensitivity table.

**Perspective 3D simulation**

![PPO friction sensitivity: timeout to success — 3D](media/results/ppo_sensitivity_completion_3d.gif)

**Top-down planar object motion**

![PPO friction sensitivity: timeout to success — planar](media/results/ppo_sensitivity_completion_planar.gif)

The gallery contains **12 GIFs**, representing **12 panel replays** and **11 distinct run/case combinations**. One adaptive MPPI case appears in two comparisons. All displayed replay rows and **732 non-timing trajectory-array digests** match their recorded sources exactly. These are verification replays of existing episodes and do not increase the experimental cohort or provide independent replications. Selection, playback metadata, media hashes and per-case verification records accompany the GIFs in `media/results/`.

## Reproducibility and project organization

| Path | Contents |
|---|---|
| `v1/` | Original simulation, controllers, estimator, calibrations, scene manifests, policies, references, media and tests |
| `extensions/edgeslide_ext/` | Fixed-friction runner, diagnostics, comparisons, matched analysis, timing, bound geometry, figures and verified animations |
| `extensions/tests/` | Extension tests, including deterministic selection, playback timing, box projection and exact replay-rejection checks |
| `extensions/results/` | Selected numerical tables and static figures |
| `runs/` | Raw measured episodes, analysis outputs and immutable historical source freezes |
| `media/results/` | Paired 3D/planar GIFs, selection predicates and per-comparison verification records |
| `working/` | Portable environment, evaluation/post-processing scripts, test runner and integrity checker |
| `provenance/` | Historical audits and validation records |

### Environment and analysis

A compatible Python 3.11 environment needs MuJoCo, NumPy, SciPy, quadprog, CPU Torch, Stable-Baselines3, Pillow, Matplotlib, PyYAML and pytest. Pinned requirements are included. An EGL/OpenGL implementation is needed for the documented headless 3D renderer. Source setup before running Python, and run from the working directory:

```bash
# Start from the combined project root with a compatible environment active.
export PY=python
source working/env.sh
cd "$W/working"
./run_tests.sh
./verify_preservation.sh
```

To reproduce the animation selection and gallery into fresh output files:

```bash
"$PY" -m edgeslide_ext.animations --project-root "$W" \
  --selection "$W/outputs/replay_selection.json" --select-only
"$PY" -m edgeslide_ext.freeze \
  --output "$W/outputs/replay_freeze.json" --label verified_media
"$PY" -m edgeslide_ext.animations --project-root "$W" \
  --selection "$W/outputs/replay_selection.json" --output "$W/outputs/replayed_gifs" \
  --freeze "$W/outputs/replay_freeze.json"
```

The selected case rows and raw inputs remain unchanged. Use `--only` with a gallery group name to render a subset. The renderer runs centrally, one episode at a time, with four MPPI rollout threads when MPPI is involved. It remains below the 16-thread compute limit.

The main ablation and sensitivity use the same extension runner:

```bash
"$PY" -m edgeslide_ext.freeze --output "$W/outputs/evaluation_freeze.json" --label evaluation
"$PY" -m edgeslide_ext.ablation --family mppi --variant adaptive \
  --workers 2 --diagnostics --freeze "$W/outputs/evaluation_freeze.json" \
  --output "$W/outputs/mppi_adaptive"
"$PY" -m edgeslide_ext.ablation --family mppi --variant fixed005 \
  --workers 2 --diagnostics --freeze "$W/outputs/evaluation_freeze.json" \
  --output "$W/outputs/mppi_fixed005"
"$PY" -m edgeslide_ext.ablation --family ppo --variant fixedmu --fixed-mu 0.08 \
  --workers 2 --freeze "$W/outputs/evaluation_freeze.json" \
  --output "$W/outputs/ppo_mu008"
```

The last command demonstrates how to reproduce one declared sensitivity cell family; it is not a selected setting. The complete experiment reproduces every declared mu for both families. Existing output directories are not overwritten. Do not edit extension source during a frozen compute batch.

Matched, diagnostic, sensitivity, attribution, geometric and timing commands are documented in the project README and exposed by their modules' CLI help. Analysis can use the bundled raw evidence without rerunning the full evaluations. Timing remeasurement must be kept as a new source rather than merged into an existing host/configuration source.

The report itself is reproducible from the bundled template, measured tables, verification records and test log:

```bash
"$PY" build_project_report.py --project-root "$W" \
  --template "$W/working/project_report_template.md" \
  --test-log "$W/provenance/report_media/tests_passed.log"
```

### Validation and integrity

The full extension suite passes **70 tests**, including four animation-specific checks. The original focused suite passes **40 tests**. Both complete without failed tests; the reported warnings are dependency deprecations. The preserved B3 and adaptive runs pass **560/560** reference checks. The animation gallery additionally passes exact scientific checks for every displayed replay.

The mathematical explanation was also checked against the unchanged source and actual policy bundles. A separate arithmetic audit checks 50 piecewise rotation-bound cases, five analytic geometry thresholds, MPPI cost weighting, a full synthetic accepted-segment friction update, and Gaussian log density/deterministic clipping for each of the three checkpoints. This audit changes no source parameters and performs no training or new task evaluation. It can be reproduced with:

```bash
"$PY" audit_math_foundations.py \
  --output "$W/outputs/math_validation.json"
```

The corresponding record is [mathematical-foundations validation](provenance/mathematical_foundations/validation.json).

The original protected v1 tree is checked against its 227-file baseline, with no byte changes or added/removed files. The combined distribution retains those same v1 bytes. Source freezes, per-run protocols and exact reference comparisons provide complementary checks; a freeze records which implementation produced a batch, while matched comparisons establish which scientific outputs agree.

The repository-level checksum manifest covers the distributed source and evidence. Runtime caches and new outputs live outside the immutable source directories. The GIF selection and verification JSON files provide exact scene/policy identifiers, event transitions, scientific verification counts and media digests. Modal was not used. Evaluation compute ran locally on CPU with centrally controlled threading; rendering used the local EGL/OpenGL backend.

## Limitations and interpretation

1. **Simulator and cohort scope.** Results apply to the specified scenes, friction shift, robot geometry, checkpoints and finite horizon. They do not establish broad physical robustness, long-duration stability or hardware safety.
2. **Empirical model scope.** Coulomb-based coast reasoning is supplemented by fitted allowances. Complete constant-deceleration acceptance fails, rotation fitting uses selected inputs with missing exclusion causes, and privileged release tests differ from ordinary task control.
3. **Estimator scope.** Remaining at the grid floor and rejecting short coasts does not validate friction estimation at other values. Accepted-segment counts alone do not show a useful change in the posterior tail used by the controller.
4. **Dependent policies and scenes.** PPO policies share scenes and perception streams and have differing preserved training protocols. Pooled totals are descriptive. No independent-seed significance or pooled confidence-interval claim follows from these runs.
5. **Mechanism versus association.** Timeout labels, threshold/end-point relations, release records and command/state sequences describe observed behaviour. They do not isolate a single cause or prove that a different estimator would fix the failures.
6. **Sensitivity versus selection.** Every declared fixed-mu result is retained. High completion on one setting and cohort is not a validated selection rule, and higher assumptions can introduce falls and collisions.
7. **Timing scope.** Compute distributions depend on host load, worker count, threading, diagnostics and concurrent work. They omit parts of the real sensing/actuation pipeline. Animation timing is display timing, not a controller deadline test.
8. **Visual selection.** The GIFs illustrate explicit transition classes using reproducible smallest-seed rules. Their frequency and visual prominence do not estimate population failure probabilities. Planar projection shows motion in x-y and therefore cannot by itself convey vertical clearance or support loss; the paired 3D view supplies that context.
9. **Exactness scope.** Exact scientific replay establishes agreement with the recorded simulator execution. It is evidence of reproducibility, not evidence that the simulator or empirical envelope is correct in all physical conditions.

## Glossary of project terms and symbols

This glossary covers the terms used in the report's methods, mathematical derivations, tables, diagnostic labels and animation captions. Definitions are specific to this project where applicable. Complete low-level parameter inventories remain in the linked configuration files; a glossary entry does not add a new algorithm or acceptance rule.

### Controller labels

| Label | Meaning |
|---|---|
| AIMLRA | Repository/project identifier. It is not a mathematical variable or a physical assumption. |
| S0 | Scripted object-push baseline; uses the shared robot controller and physics checks. |
| B1 | MPPI proposal without an object-safety adapter. |
| B2 | MPPI proposal with the distance-only object adapter. |
| B3 | Frozen PPO proposal without an object-safety adapter; robot-level QP constraints remain. |
| B5 | The same PPO checkpoint with the distance-only adapter. |
| B6 | MPPI proposal with a 25-candidate withdrawal-to-rest check, evaluated on a smaller task subset. |
| N1 | MPPI with the empirical whole-coast rotation adapter and nominal mapped friction. |
| N2 | MPPI with that adapter and the causal posterior fifth-percentile friction estimate. |
| N3 | Frozen PPO with the same adaptive object-adapter principle as N2. It is not a separately trained PPO policy. |
| Oracle | MPPI with evaluator-supplied true mapped effective friction in the filter; explicitly privileged. |
| Fixed 0.05 / `fixed005` | Rotation adapter with estimator disabled and effective friction held at 0.05. |
| `fixedmu` | The same fixed-friction construction at one declared sensitivity coefficient. |
| Policy 12100, 12101 or 12102 | An identifier selecting a preserved checkpoint/normalization pair, independent of the method label B3/B5/N3. |

### Physical system and geometry

| Term | Meaning |
|---|---|
| Manipulator / arm | The articulated seven-joint Panda robot that realizes fingertip motion through joint commands. |
| End effector / fingertip | The controlled hand/finger location used to push the slab. It is not the slab's COM. |
| Slab | Free rigid rectangular object whose placement, contact and fall determine task outcomes. |
| Counter / edge | Supporting surface and its x boundary, x_e=0.8 m. |
| Cabinet | Scene obstacle constrained by robot collision-sphere clearance. |
| COM | Centre of mass. The sampled offset changes mass distribution; conservative geometry instead uses the allowed offset bound. |
| Half-size | Half of a box's physical extent on an axis; slab planar half-sizes are 0.09 and 0.06 m. |
| Pose | Position plus orientation. A planar pose contains x, y and yaw; it is not the complete 3D pose. |
| Yaw | Rotation about the vertical axis, changing the slab's heading in the counter plane. |
| Pitch / roll / tilt | Out-of-plane orientation changes. These matter to support loss and 3D projection. |
| Quaternion | Four-number unit-norm representation of 3D rotation used in the simulator's free-joint state. |
| Rotation matrix | Orthogonal 3-by-3 matrix mapping body-frame vectors into world coordinates. |
| Overhang | Signed leading-edge extension beyond the counter under the task's yaw-based geometry. Negative values are before the edge. |
| Conservative clearance | Edge distance after subtracting the worst allowed COM projection. It differs from overhang and actual COM distance. |
| Placement band | Acceptable overhang interval, 30–50 mm; it is not a permissible slab-centre interval. |
| Target overhang | The 40 mm reference used for placement error and shaping. Success allows the full band. |
| Linear / angular velocity | Translation rate in m/s / orientation rate in rad/s. Planar speed is the norm of slab x-y velocity. |
| Friction coefficient | Dimensionless coefficient relating an ideal tangential friction bound to normal load. |
| Pair friction | The physical slab–counter coefficient configured for a scene. |
| Effective / mapped friction | Empirical deceleration-reference coefficient derived from pair friction through the adopted map. |
| Nominal physics | Fixed modelling assumptions used by an ordinary approximate planner, rather than sampled hidden truth. |
| Coulomb stopping model | Ideal constant-friction deceleration model used as a reference term, with empirical corrections in this project. |
| Friction cone | Admissible relation between normal and tangential contact force. Elliptic and pyramidal approximations can have different directional behaviour. |
| Coasting | Continued object motion after pushing/contact no longer provides useful control authority. |
| Release / separation | End of finger–slab contact or loss of useful proximity/contact authority; true and inferred definitions must be distinguished. |
| Contact truth | Evaluator's simulator contact measurement. It is not an ordinary controller input. |
| Inferred contact | Causal contact estimate from public robot-motion evidence, with explicit latency. |
| Contact guard | Filter activation condition combining inferred contact with estimated geometric proximity. It is not a proof of true contact. |
| Contact gap | Geometric fingertip-to-slab separation estimated from public geometry, in metres. |
| Persistence / hysteresis | Rules retaining an inference over multiple samples rather than switching solely on a single instantaneous measurement. |
| Source / availability time | Physical interval associated with evidence / instant when that evidence can first be used. |
| Joint configuration q | Seven robot joint angles for arm-control calculations; the full simulator also stores free-body and finger coordinates. |
| Kinematics | Mapping between joint coordinates/velocities and geometric positions/orientations/velocities. |
| Dynamics | Evolution determined by inertia, forces, contacts, actuation and integration. |
| Jacobian | Local derivative mapping joint velocity to a task-space velocity; it is not a complete dynamics model. |
| Servo / PD control | Actuator tracking of target positions using position and velocity feedback. |
| Feedforward | Added command based on known bias/gravity or target velocity, alongside feedback. |
| Physics step / control interval | 2 ms integration/check step / 40 ms interval between controller decisions. |

### Learning, planning and inference

| Term | Meaning |
|---|---|
| MDP / POMDP | Markov decision process / partially observable version with hidden state and observations. |
| Markov state | State containing enough information to determine the next-state law given the action; a noisy pose alone need not have this property. |
| Observation | Information actually supplied to the decision process, distinct from complete simulator truth. |
| Public-information contract | Enforced prohibition on feeding hidden physical parameters or evaluator truth to ordinary policies/filters. |
| Belief | Conditional uncertainty distribution over hidden quantities given available history. The friction posterior is only one component of a possible full belief. |
| Policy / actor | Rule or neural network mapping observations to an action distribution or deterministic evaluation action. |
| Critic / value function | Predictor of discounted future reward used to construct learning targets/baselines. It is not a safety certificate. |
| Neural network / hidden layer | Parameterized nonlinear function / intermediate transformation. The preserved actor and critic use two hidden widths of 64. |
| Tanh | Saturating nonlinear function with range (−1,1). A hidden-layer activation does not imply that the final Gaussian action distribution is tanh-squashed. |
| Gaussian / diagonal covariance | Normal action density / covariance with no cross-component entries in the policy distribution. |
| Mean / standard deviation / log standard deviation | Distribution location / spread / its logarithmic parameterization. A Gaussian mean can be unbounded even when execution later clips the action. |
| Deterministic inference | Evaluation using the policy's mode plus prescribed clipping/scaling rather than drawing a random training action. |
| Normalization | Scaling observations using stored running mean and variance; training reward normalization is a separate operation. |
| Frozen statistics | Saved normalization values that are not updated during evaluation. |
| Reward | Scalar utility used by the training objective; it is not identical to success probability or a physical safety margin. |
| Return | Discounted sum of future rewards, or the specified estimator/target for that sum. |
| Potential shaping | Progress term gamma Phi_next−Phi_current. Extra terms and actual termination rules remain part of the reward. |
| Discount gamma | Relative weight on later reward; 0.99 in the preserved PPO configuration. |
| TD residual | One-step reward-plus-bootstrap discrepancy relative to the critic's current prediction. |
| Advantage | Estimated return relative to a value baseline; positive advantage favours increasing the sampled action's density. |
| GAE | Generalized Advantage Estimation: discounted combination of TD residuals with lambda_GAE=0.95. |
| Bootstrap | Using an estimated value for unfinished future return, with correct terminal/truncation handling. |
| PPO | Proximal Policy Optimization, using a clipped probability/density-ratio surrogate and actor–critic training. |
| Density ratio | New policy density divided by collecting-policy density at the same stored continuous training action. |
| Surrogate objective | Tractable optimization objective used to update policy parameters rather than directly differentiating an entire true expected return. |
| PPO clipping | Restriction inside the surrogate at ratios 1±0.2; it is not a hard physical-action or failure-probability constraint. |
| Entropy | Measure of action-distribution spread used as a training regularizer. Differential entropy is not the same as a task success rate. |
| KL divergence | Nonnegative measure of distribution change. PPO's update diagnostic and estimator information gain refer to different distributions. |
| Learning rate | Optimizer step-size coefficient, configured as 0.0003. |
| Gradient / gradient norm | Derivative of loss with respect to trainable parameters / its vector magnitude. |
| Gradient clipping | Rescaling an excessive gradient norm before an optimizer step; distinct from action clipping and PPO ratio clipping. |
| Minibatch / epoch | Subset of collected transitions used for an update / a pass through the collected training data. |
| Training transition | One environment control decision and resulting transition, not one 2 ms physics substep. |
| Checkpoint / bundle | Saved model weights / checked collection containing weights, normalization and metadata. |
| Seed | Identifier for a pseudorandom stream or recorded trained policy; different seed roles are not interchangeable. |
| MPPI / MPC | Model Predictive Path Integral control / Model Predictive Control. Both plan over a moving finite horizon. |
| Candidate / rollout | Proposed future command sequence / predicted evolution under that sequence. A rollout is not an additional measured task episode. |
| Horizon | Number of future planning decisions; MPPI uses 25 intervals, about one second. |
| Warm start | Initializing the next plan from the shifted previous plan. |
| Receding horizon | Replan repeatedly while executing only the current first action. |
| Correlated noise | Perturbations with temporal dependence, controlled by rho_epsilon=0.8. |
| MPPI temperature | Cost-weight concentration parameter lambda_M=0.15, unrelated to physical temperature. |
| Effective sample size | Weight-concentration diagnostic for MPPI, or correlation-adjusted sample count for friction fits; these are different quantities. |
| CPU / worker / thread | Processor execution resource / evaluation process / concurrent execution unit. Counts determine compute load, not statistical independence. |

### Estimation, optimization and safety terminology

| Term | Meaning |
|---|---|
| Prior / posterior | Distribution before / after incorporating the available modelled evidence. |
| Probability mass function | Probabilities assigned to discrete grid points; they sum to one. A continuous probability density has a different mathematical interpretation. |
| Lower atom | Additional prior probability at effective friction 0.05, beyond the uniform grid component. |
| Likelihood | Relative compatibility of a candidate friction with one accepted deceleration fit. |
| Contamination floor | Added positive relative-likelihood floor that limits concentration from one segment; not a validated outlier frequency. |
| Causal | Uses only evidence available at the current decision, with no future samples or hidden-truth assistance. |
| Eligible segment | Contiguous interval passing the public contact, speed, spin and cadence gates. |
| Transient discard | Initial 120 ms removed before the deceleration fit. |
| Accepted / rejected segment | Completed candidate that passes / fails unchanged fitting and measurement criteria. Acceptance is not a task success. |
| OLS / residual / R² | Ordinary least-squares straight-line fit / observed minus fitted speed / explained fraction of speed variation under that fit. |
| Correlation time | 0.08 s scale used to limit the effective amount of fit evidence. |
| Quantile / percentile | Grid value where cumulative posterior mass first reaches the specified probability; percentile expresses that probability out of 100. |
| Fifth percentile / `mu_hat` | Working friction coefficient from the posterior's lower 5% quantile. It is neither posterior mean nor true scene friction. |
| Posterior mean / `mu_post_std` | Average coefficient / distribution spread under the posterior; either can change while the fifth percentile stays at the floor. |
| Credible range | Posterior-quantile range conditional on the estimator's assumed model. It is not a calibrated frequentist guarantee. |
| Confidence interval | Repeated-sampling coverage construction. No naive pooled PPO confidence interval is computed here. |
| Information gain | KL divergence of updated friction posterior from its prior, rather than a task-performance or calibration certificate. |
| Shadow replay | Offline estimator processing of saved public observations. For fixed runs this is counterfactual and cannot affect saved motion. |
| Counterfactual diagnostic | Calculation describing what the unchanged estimator would output on a fixed recorded stream; it is not a new closed-loop experiment. |
| Object-safety adapter | Layer modifying a proposal and possibly supplying an object row to the arm QP. |
| Barrier margin | Modelled remaining clearance after subtracting specified reserves; h_R has units of length. |
| Safety reserve / envelope | Empirical allowance added for effects omitted by ideal stopping distance. Its assumptions require validation. |
| CBF / forward invariance | Control barrier function / property that trajectories starting in an admissible set remain there under a suitable law and its assumptions. This global property is not established here. |
| Contact authority | Assumed ability of fingertip motion to influence slab motion; it is not asserted for a separated slab. |
| Halfspace | Set satisfying one linear inequality, such as u_x≤B_R. |
| Speed ball | Set of planar commands with Euclidean norm at most V. |
| Projection / clipping | Mapping a proposal into the implemented command limits / limiting a component or scalar range. Their roles depend on the particular layer. |
| Feasible / infeasible | At least one / no command satisfies the stated constraints. Feasibility of a mathematical set does not establish physical correctness of the model. |
| QP | Quadratic program: quadratic cost with the stated linear inequalities. |
| Slack | Nonnegative relaxation of a constraint. Object/arm slacks here have velocity units; large penalty weights discourage rather than prohibit them. |
| QP conflict | Logged control interval with the relevant slack greater than 1e-6; not necessarily a collision event. |
| Regularization | Penalty discouraging large joint velocities and improving the numerical conditioning of the cost matrix. |
| Active-set solver | Solver that determines which inequalities bind the solution; `quadprog` is used for the small dense arm QP. |
| Damped least-squares fallback | Alternative velocity calculation used if the QP fails checks; it does not claim to enforce the barrier rows. |
| Object row | Optional inequality linking permissible fingertip x velocity to J_xy qdot and object slack. |
| Cabinet row | Inequality using collision-sphere clearance rate, a 20 mm margin and arm slack. |
| Signed distance | Positive outside an obstacle and negative inside under the adopted geometric convention. |
| Model adoption | Explicit selection/hash checking of the empirical envelope used by the controller; not a certification of all its assumptions. |
| Nominal rate limiter | Common bound on requested-command changes, distinct from a safety-filter override. |
| Infeasibility / no-authority flags | Explicit reports that the assumed command set is empty or the object is not asserted controllable; they are not automatic recovery guarantees. |

### Outcomes, statistics, diagnostics and media

| Term | Meaning |
|---|---|
| ID / OOD | In-distribution evaluation friction / lower-friction out-of-distribution evaluation. Other sampled quantities retain their declared ranges. |
| Cohort / manifest | Declared set of evaluation cases / file listing those cases before execution. |
| Scene seed / training seed | Identifier for scene and observation randomness / identifier for a preserved trained checkpoint. |
| Policy-scene cell / episode-run | One policy/method evaluated on one declared scene / one execution of such a case. Repeated executions do not become independent scenes. |
| Matched pair | Two methods/variants joined on family, split, scene seed and training seed. |
| Pooled descriptive row | Summary across dependent policies or repeated cells, without an independence-based inferential claim. |
| Independent replicate | Trial with an appropriate independent sampling unit and comparable protocol; shared scenes and mixed training protocols prevent a naive interpretation here. |
| S / success | Task's true band, speed and hold conditions satisfied with higher-priority failures absent. |
| F / fall | Latched true COM-height or edge-crossing failure under the declared thresholds. |
| T / timeout | Horizon exhausted without another terminal event. It is unfinished placement, not automatically a fall. |
| C / link collision | Unexpected robot contact causing termination. It is distinct from ordinary finger–slab or slab–counter contact. |
| Failure | Complement of success in the declared denominator; includes timeouts, falls, collisions and retained execution errors/missing cases where relevant. |
| Execution error / missing | Runner exception / declared case lacking a result. Both are retained in accounting, rather than silently discarded. |
| Terminated / truncated | Task ended by success/fall/collision / stopped at a time limit. This distinction matters to value bootstrapping. |
| Success hold | At least 0.20 s continuously inside the band below the speed limit; one transient crossing is insufficient. |
| Success gained / lost | Success under b but not a / under a but not b in the declared a→b comparison. |
| Fall introduced / prevented | Fall under b but not a / under a but not b. A success-to-fall pair also carries a lost-success flag. |
| Net change | Aggregate difference after opposing directional transitions cancel. It does not identify which scenes changed. |
| Denominator | All declared cases for the method/cohort; sample exclusions or missing rows must be disclosed rather than changing it silently. |
| Placement error | Absolute final overhang minus target, averaged over disclosed endpoints including failures. |
| Intervention | Applied planar command differs from the nominal rate-limited command by more than 1e-12 elementwise. |
| Exposure rate | Summed event count divided by summed control intervals, multiplied by 1,000. Longer episodes contribute more control exposure. |
| Height exceedance | An episode's sampled fingertip height error exceeds 3 mm; not automatically a robot collision. |
| Progress / stall | Overhang advancement / elapsed interval after the last ratcheted advance of more than 1 mm. These are diagnostic definitions. |
| Timeout label | First matching observed-pattern category, not a cause proven by the label name. |
| Filter-capped approach | Final-window active fraction at least 0.5 and active-step mean forward command reduction greater than 0.01 m/s, after endpoint rules. |
| Separated/no authority | Final-window fraction of false contact guards at least 0.5, after earlier timeout-label rules. |
| Proposal not advancing | Final-window mean proposed x velocity at most 0.01 m/s, after the preceding rules. |
| Last coast-safe record | Last logged controller barrier value at least zero. It can have false true-contact and is not an observed guarantee of physical safety. |
| Deadline / compute budget | The 40 ms control period used as a strict threshold for controller-compute measurements. |
| Controller compute | Planner/inference plus filter plus arm-QP compute, excluding reset, physics, sensing, communication and rendering. |
| ECDF | Empirical cumulative distribution: fraction of measured control times at or below a given value. |
| p50 / p95 / p99 | Median / 95th / 99th percentile of individual control times under the stated interpolation rule. |
| Host/configuration source | Separately recorded CPU/load/worker/thread/diagnostic condition. Samples from different sources are not combined into one timing distribution. |
| Offline timing | Timing measured while running simulated evaluation, not a real-time hardware guarantee. |
| Ablation | Controlled replacement removing one component while keeping the stated evaluation conditions fixed. |
| Sensitivity sweep | Evaluation of all predeclared parameter hypotheses; not a best-setting search or new policy training. |
| Oracle privilege | Evaluator-supplied true mapped friction unavailable to ordinary methods. |
| Replay / rendering | Re-execution of a recorded case / drawing its physical state without advancing it. Neither adds independent cohort evidence. |
| 3D / planar view | Perspective physical scene / orthographic x-y projection of the actual slab box. The planar view alone cannot show vertical support loss. |
| Final frame held / 1x | Shorter panel visibly keeps its terminal state / display time advances at simulation-time rate, apart from the documented terminal hold. |
| Deterministic selection rule | Explicit transition/split/policy predicate followed by the smallest scene seed. Reproducible selection is not unbiased sampling. |
| Exact scientific comparison | Equality of the declared scientific rows/arrays with timing excluded; no relaxed trajectory tolerance. |
| Array digest / SHA-256 | Hash including an array's type, shape and raw values / cryptographic file/content fingerprint. Reproducibility of content does not prove physical validity. |
| Source freeze | Recorded hashes identifying the implementation used by a batch; historical freezes are not rewritten to match later documentation. |
| Provenance | Evidence describing inputs, code, checkpoints, cohort, execution conditions and verification. |
| CPU-only evaluation / EGL | Evaluation calculations run on the local CPU / graphics backend used for local offscreen rendering. Neither implies cloud execution. |

### Symbol and parameter reference

| Symbol or code name | Meaning and units / configured value |
|---|---|
| X_n, vartheta, z_n | Full physical/task state; hidden per-scene parameters; public observation. Their components have mixed physical units. |
| Delta_p, Delta_c | Physics/sensor cadence 0.002 s; control interval 0.04 s. The approximate planner integrates at 0.01 s. |
| q, qdot, q_tar | Joint angle (rad), solved joint velocity (rad/s), integrated servo angle target (rad). |
| p, v, omega | Position (m), linear velocity (m/s), angular velocity (rad/s), with frame/components stated locally. |
| a, b, c, x_e | Slab half-length 0.09 m, half-width 0.06 m, COM coordinate bound 0.03 m, edge location 0.8 m. |
| o, d, delta | Signed overhang (m), conservative clearance (m), fixed safety offset 0.005 m. |
| mu_pair, mu_ref, muhat, mu_assumed | Physical pair coefficient, empirical mapped coefficient, posterior fifth percentile, declared modelling coefficient; all dimensionless. |
| g | Gravity acceleration 9.81 m/s². It differs from a contact gap g_h used inside the planner's cost notation. |
| V, a_max | Fingertip speed cap 0.5 m/s; nominal rate-change acceleration cap 3 m/s². |
| H, M, lambda_M | MPPI horizon 25 intervals, 128 candidate plans, weighting temperature 0.15. H also denotes the Kalman observation matrix where explicitly stated. |
| Sigma_u, rho_epsilon | MPPI noise covariance diag(0.14²,0.025²) in squared velocity; temporal correlation 0.8. |
| J_i, ell_i,h, w_i | Candidate cost, stage cost and normalized candidate weight; numerical utility and dimensionless weight. |
| theta, phi, gamma | Actor parameters, critic parameters, reward discount 0.99; distinct from slab angular budgets. |
| epsilon_pi, lambda_GAE | PPO ratio clip width 0.2; GAE weighting parameter 0.95. |
| V_phi, Ahat_n, Rhat_n | Critic value, advantage estimate and return target, in the training reward scale. |
| m_theta, ell_theta | Actor Gaussian mean and log standard deviation; distinct from MPPI stage cost ell_i,h. |
| epsilon_N | Observation-normalization guard 1e-8. It is not PPO clip width or coast uncertainty. |
| P, Q, R_p, K_n | Pose-estimation covariance, process covariance, measurement covariance and Kalman gain. Their entries follow component units. |
| mu_j, p_j, L_j | Friction grid value, posterior probability mass and relative segment likelihood. |
| omega_0, eta | Extra lower-grid prior atom 0.2; relative-likelihood contamination floor 0.05. |
| beta, sigma_mu, R² | Speed-versus-time slope (m/s²), likelihood coefficient spread, and dimensionless linear-fit quality. |
| N_eff,fric, N_eff,MPPI | Correlation-adjusted fit count / MPPI weight-concentration diagnostic; neither is independent task-scene count. |
| epsilon_c, tau_h, k_c | Coast position allowance 0.00029 m, speed-dependent allowance coefficient about 0.009738 s, multiplier 1.5. |
| T_eff | Effective delay allowance about 0.07765 s; includes response, sampling and perception reserves. |
| rho_R, Omega_R, b_R | Rotation radius sqrt(2)c (m), projected rate allowance (rad/s), induced velocity allowance (m/s). |
| theta_max, omega_max, omega_roll,max | Tilt cap 0.05 rad, spin cap 0.5 rad/s, roll-rate cap about 3.89683 rad/s. |
| Theta | Integrated rotation budget about 0.203867 rad, distinct from current yaw psi and policy parameters theta. |
| U_x, h_R | Modelled forward advance reserve / remaining model margin, both in metres. |
| K_R, C_R, B_R | Rotation-bound time coefficient (s), available clearance budget (m), permitted x command (m/s). |
| d_*, o_* | Positive-push clearance threshold / corresponding zero-yaw overhang threshold, in metres. |
| J_xy, J_z, J_rot, J_i | Robot task-space and collision-point Jacobians, not the planner objective J_i in its separate context. |
| e_rot, z_des, q_post | Orientation error, desired fingertip height and posture reference. Scalar z height differs from observation vector z_n. |
| s_obj, s_arm | Object and arm/cabinet inequality slacks, in m/s for these velocity constraints. |
| w_obj, w_arm, lambda_q | QP slack weights 1,000 and 1,000,000; velocity regularization 0.0001. |
| alpha_c, d_cab | Cabinet clearance-rate gain 5/s; cabinet margin 0.02 m. |
| G_Q, a_Q | Matrix/vector of the QP quadratic objective; distinct from the conceptual dynamics input matrix G. |
| l_q, u_q | Lower and upper joint-velocity box bounds derived from joint/servo-target limits. |
| e_x, grad h_i | Unit positive-x normal / gradient of signed collision-sphere clearance. |
| [r]_+, 1_A, clip | Positive-part operator, event indicator and range-clipping operation. |

### Metric equations and interpretation of uncertainty

For a declared cohort D of size N, success and fall fractions are N⁻¹ sum_{e in D} 1_(event_e=success) and N⁻¹ sum 1_(event_e=fall). Directional matched counts include

$$
N_{\mathrm{intro}}=\sum_e1_{(b_e=\mathrm{fall})\land(a_e\ne\mathrm{fall})},\qquad
N_{\mathrm{prevent}}=\sum_e1_{(a_e=\mathrm{fall})\land(b_e\ne\mathrm{fall})}.
$$

Gained/lost successes use the corresponding success indicators. These flags can overlap across event categories. Net fall change equals introduced minus prevented, while net success change equals gained minus lost.

Mean endpoint error is the mean of |o_final−0.04| over the disclosed recorded endpoints, multiplied by 1,000 for millimetres. Intervention exposure is 1,000 times summed interventions divided by summed controls. For control times t_i, F_N(t)=N⁻¹ sum_i 1_(t_i≤t) is the ECDF and deadline exceedance is N⁻¹ sum_i 1_(t_i>40 ms). NumPy's linear percentile sorts samples, uses h=(N−1)p, and interpolates between the adjacent zero-based order statistics at floor(h) and ceil(h).

Posterior uncertainty conditions on a likelihood/model. A seed range describes between-policy variation. A repeated-sampling confidence interval concerns a sampling procedure. A failure probability requires its own population/conditioning assumptions. These four concepts are not interchangeable. The report therefore retains descriptive paired counts and per-policy results without constructing a naive pooled PPO interval or significance claim.

### Theory references and implementation authority

The following sources provide background for the standard algorithmic ideas. The linked local code and preserved checkpoint/configuration contents remain authoritative for what this project actually executes. References are listed without calendar metadata.

- [Model Predictive Path Integral Control using Covariance Variable Importance Sampling](https://arxiv.org/abs/1509.01149).
- [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347).
- [High-Dimensional Continuous Control Using Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438).
- [Control Barrier Function Based Quadratic Programs for Safety Critical Systems](https://arxiv.org/abs/1609.06408).


## Main conclusions

The project provides a reproducible manipulation comparison and a detailed account of where completion, estimated friction, contact authority and conservative stopping geometry interact. The fixed-0.05 ablation shows that online estimation does not change observed motion or outcomes in the tested adaptive cohort. The diagnostic evidence identifies a strong duration/sample bottleneck in estimator input segments. Static geometry explains why some near-edge approaches can slow short of the target band, while policy-dependent contact and proposal patterns require additional explanations.

The sensitivity study demonstrates that a different declared friction assumption can materially alter completion and failure modes, without establishing a universally preferred coefficient. Matched PPO accounting shows why lower aggregate OOD falls must be weighed against lost placements and newly introduced ID failures. Source-separated timing and verified paired animations make those findings inspectable without presenting simulation success, exact replay or fast compute as a hardware safety guarantee.
