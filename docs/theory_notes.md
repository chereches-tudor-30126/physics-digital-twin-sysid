# Mathematical Theory, First-Principles Derivations, and Resolved Errata

This document records the continuous-time physical modeling, numerical integration, frequency-sweep analysis, and system identification theory underlying `physics-digital-twin-sysid`, together with the mathematical and unit errata audited and corrected from the original course reference notes.

---

## 1. Adaptive Bogacki–Shampine RK2(3) Integrator (`ode23_solver.hpp`)

Given a general nonlinear dynamical plant implementing `IDynamicalPlant`:

$$\dot{\mathbf{x}}(t) = \mathbf{f}(t, \mathbf{x}(t), \mathbf{u}(t)), \qquad \mathbf{y}(t) = \mathbf{g}(t, \mathbf{x}(t), \mathbf{u}(t)), \qquad \mathbf{x}(t_0) = \mathbf{x}_0$$

`ODE23Solver` implements the 3-stage, 4-evaluation **Bogacki–Shampine (1989)** embedded Runge–Kutta pair matching MATLAB's `ode23` Butcher tableau:

$$\begin{aligned}
\mathbf{k}_1 &= \mathbf{f}(t_n, \mathbf{x}_n, \mathbf{u}(t_n)) && \text{(reused from } \mathbf{k}_4 \text{ of previous accepted step via FSAL)} \\
\mathbf{k}_2 &= \mathbf{f}\left(t_n + \tfrac{1}{2}h, \, \mathbf{x}_n + \tfrac{1}{2}h\mathbf{k}_1, \, \mathbf{u}(t_n + \tfrac{1}{2}h)\right) \\
\mathbf{k}_3 &= \mathbf{f}\left(t_n + \tfrac{3}{4}h, \, \mathbf{x}_n + \tfrac{3}{4}h\mathbf{k}_2, \, \mathbf{u}(t_n + \tfrac{3}{4}h)\right) \\
\mathbf{x}_{n+1} &= \mathbf{x}_n + h\left(\tfrac{2}{9}\mathbf{k}_1 + \tfrac{1}{3}\mathbf{k}_2 + \tfrac{4}{9}\mathbf{k}_3\right) && \text{(3rd-order propagated solution)} \\
\mathbf{k}_4 &= \mathbf{f}(t_n + h, \mathbf{x}_{n+1}, \mathbf{u}(t_n + h)) \\
\mathbf{z}_{n+1} &= \mathbf{x}_n + h\left(\tfrac{7}{24}\mathbf{k}_1 + \tfrac{1}{4}\mathbf{k}_2 + \tfrac{1}{3}\mathbf{k}_3 + \tfrac{1}{8}\mathbf{k}_4\right) && \text{(2nd-order embedded error reference)}
\end{aligned}$$

### FSAL Evaluation Invariant & Step Control
Because $\mathbf{k}_4$ is reused as $\mathbf{k}_1$ on the next step (and $\mathbf{k}_1$ remains valid across rejected step shrinkages), every integration run satisfies the exact invariant:

$$N_{\text{RHS}} = 1 + 3 \cdot \left(N_{\text{accepted}} + N_{\text{rejected}}\right)$$

Step acceptance uses the componentwise scaled RMS local error norm:

$$e_{\text{rms}} = \sqrt{\frac{1}{n} \sum_{i=1}^{n} \left( \frac{|x_{n+1,i} - z_{n+1,i}|}{\text{AbsTol} + \text{RelTol} \cdot \max(|x_{n,i}|, |x_{n+1,i}|)} \right)^2}$$

When $e_{\text{rms}} \le 1$, the step is accepted and $h_{\text{next}} = h \cdot \text{clamp}\!\left(0.9 \, e_{\text{rms}}^{-1/3}, \, s_{\min}, \, s_{\max}\right)$ (with immediate post-rejection step growth suppressed to prevent accept/reject chattering).

### $C^1$ Cubic Hermite Dense Output
For uniform grid resampling (`sample_uniform`), each adaptive interval $[t_k, t_{k+1}]$ of width $h_k = t_{k+1} - t_k$ uses normalized coordinate $\theta = (t - t_k)/h_k \in [0, 1]$:

$$\mathbf{x}(t) = H_{00}(\theta)\mathbf{x}_k + H_{10}(\theta) h_k \dot{\mathbf{x}}_k + H_{01}(\theta)\mathbf{x}_{k+1} + H_{11}(\theta) h_k \dot{\mathbf{x}}_{k+1}$$

where $H_{00} = 2\theta^3 - 3\theta^2 + 1$, $H_{10} = \theta^3 - 2\theta^2 + \theta$, $H_{01} = -2\theta^3 + 3\theta^2$, and $H_{11} = \theta^3 - \theta^2$. For plants with nonzero direct feedthrough ($D \ne 0$) or rapidly varying inputs (chirps), the plant-aware overload re-evaluates $\mathbf{u}(t)$ and $\mathbf{y}(t) = \mathbf{g}(t, \mathbf{x}(t), \mathbf{u}(t))$ directly on the uniform grid.

---

## 2. Multi-Domain Physical Plants & Resolved Errata (`plants.hpp`)

### 2.1 Series RLC High-Pass Filter (`SeriesRLCHighPass`)
With states $\mathbf{x} = [i_L, \, v_C]^T$, input $u$, and inductor-voltage output $y = v_L = u - R i_L - v_C$:

$$\begin{bmatrix} \dot{i}_L \\ \dot{v}_C \end{bmatrix} = \begin{bmatrix} -R/L & -1/L \\ 1/C & 0 \end{bmatrix} \begin{bmatrix} i_L \\ v_C \end{bmatrix} + \begin{bmatrix} 1/L \\ 0 \end{bmatrix} u, \qquad H(s) = \frac{LC s^2}{LC s^2 + RC s + 1}$$

Because relative degree is zero ($D = 1$), $y(0^+) = u(0^+)$, providing an exact analytical underdamped step benchmark $v_L(t) = V_0 e^{-\alpha t}\left(\cos(\omega_d t) - \frac{\alpha}{\omega_d}\sin(\omega_d t)\right)$ used to verify the $O(h^3)$ global convergence order of `ODE23Solver`.

### 2.2 Sallen-Key Active Low-Pass Filter (`SallenKeyLowPass`)
Using capacitor voltages $\mathbf{x} = [v_{C1}, \, v_{C2}]^T$ with unity-gain op-amp output $y = v_{C2}$:

$$A = \begin{bmatrix} -\frac{1}{C_1}\left(\frac{1}{R_1} + \frac{1}{R_2}\right) & -\frac{1}{R_1 C_1} \\ \frac{1}{R_2 C_2} & 0 \end{bmatrix}, \qquad B = \begin{bmatrix} \frac{1}{R_1 C_1} \\ 0 \end{bmatrix}, \qquad H(s) = \frac{1}{R_1 R_2 C_1 C_2 s^2 + (R_1 + R_2)C_2 s + 1}$$

For $R_1 = 3.9\text{ k}\Omega$, $R_2 = 6.8\text{ k}\Omega$, $C_1 = 22\text{ nF}$, $C_2 = 10\text{ nF}$: $f_0 \approx 2083.69\text{ Hz}$, $\zeta \approx 0.70043$ (near-maximally-flat Butterworth), and $f_{-3\text{dB}} \approx 2103.3\text{ Hz}$.

### 2.3 Active Twin-T Notch Filter (`TwinTNotchFilter`) — Erratum 1 Resolved
Let capacitor voltages be $x_1 = u - v_1$, $x_2 = v_1 - v_3$, and $x_3 = v_2 - v_{fb}$, where $v_3 = u - x_1 - x_2$ is the non-inverting op-amp input and $y = A v_3$ with $A = 1 + R_4 / R_5$.

> **Erratum Corrected (`Tema3.pdf`):** Legacy notes wrote $A_{33} = +\left(\frac{1}{R_1 C_3} - \frac{1}{R_2 C_3}\right)$, which falsely vanishes when $R_1 = R_2$ and violates passive RC node stability. Applying Kirchhoff's Current Law (KCL) directly at midpoint node $N_2$:
>
> $$C_3 \dot{v}_2 = \frac{u - v_2}{R_1} + \frac{v_3 - v_2}{R_2} \implies A_{33} = -\frac{1}{C_3}\left(\frac{1}{R_1} + \frac{1}{R_2}\right) < 0$$

- **E12 Component Residual:** Choosing standard E12 resistor $R_3 = 6.8\text{ k}\Omega$ instead of ideal $R/2 = 7.5\text{ k}\Omega$ (with $R_1 = R_2 = 15\text{ k}\Omega, C_1 = C_2 = 10\text{ nF}, C_3 = 20\text{ nF}$) shifts the zeros slightly off the $j\omega$-axis, explaining the finite normalized residual magnitude $\approx 0.017\text{--}0.04$ at $f_0 = 1061.03\text{ Hz}$.
- **`OutputGain` vs. `ActiveFeedback` (Q-Enhancement):** Grounding $C_3$ ($v_{fb} = 0$) and scaling $y = A v_3$ yields `OutputGain` ($Q = 1/4$). Bootstrapping $C_3$ to the op-amp output ($v_{fb} = A v_3$) while keeping $R_3$ grounded preserves the exact notch numerator $s^2/\omega_0^2 + 1$ while modifying the pole denominator to $s^2/\omega_0^2 + 2(2 - A)s/\omega_0 + 1$, raising quality factor $Q = \frac{1}{2(2 - A)}$ and remaining strictly stable for $A < 2$.

### 2.4 4th-Order RLC / 2-DOF Quarter-Car Suspension (`QuarterCarRLC4thOrder`) — Erratum 2 Resolved
Using the force-current / velocity-voltage analogy ($M_1 = C_1$, $M_2 = C_2$, $K_1 = 1/L_1$, $K_2 = 1/L_2$, $D_2 = 1/R_2$) with states $\mathbf{x} = [i_{L1}, \, v_{C1}, \, i_{L2}, \, v_{C2}]^T$ (tire spring force, unsprung velocity, suspension spring force, sprung body velocity):

> **Erratum Corrected (`Tema4.pdf`):** Reconstructing the state-space representation strictly from the scalar differential equations yields the exact matrix pair:
>
> $$A = \begin{bmatrix} 0 & -\frac{1}{L_1} & 0 & 0 \\ \frac{1}{C_1} & -\frac{1}{C_1 R_2} & -\frac{1}{C_1} & \frac{1}{C_1 R_2} \\ 0 & \frac{1}{L_2} & 0 & -\frac{1}{L_2} \\ 0 & \frac{1}{C_2 R_2} & \frac{1}{C_2} & -\frac{1}{C_2 R_2} \end{bmatrix}, \quad B = \begin{bmatrix} \frac{1}{L_1} \\ 0 \\ 0 \\ 0 \end{bmatrix}, \quad C = \begin{bmatrix} 0 & 0 & 0 & 1 \end{bmatrix}, \quad D = 0$$

With calibrated quarter-car parameters $M_1 = 25.5\text{ kg}$, $M_2 = 250.0\text{ kg}$, $K_1 = 17535.1\text{ N/m}$, $K_2 = 23283.3\text{ N/m}$, $D_2 = 167.83\text{ N}\cdot\text{s/m}$, the Bode magnitude exhibits the sprung resonance at $f_1 \approx 0.99\text{ Hz}$ ($\approx 35.1\text{ dB}$, $\approx 56.9\times$) and the wheel-hop resonance at $f_2 \approx 6.28\text{ Hz}$ ($\approx 0.14\times$).

### 2.5 MIMO DC Motor (`DCMotorMIMO`) — Erratum 3 Resolved
State $\mathbf{x} = [i_a, \, \omega]^T$, exogenous input $\mathbf{u} = [u_a, \, T_{ld}]^T$:

$$\frac{di_a}{dt} = \frac{-R i_a - K_e \omega + u_a}{L}, \qquad \frac{d\omega}{dt} = \frac{K_t i_a - D \omega - T_{ld}}{J}$$

> **Erratum Corrected (`Tema5.pdf`):** Rotor moment of inertia $J$ carries SI units $\text{kg}\cdot\text{m}^2$ (not $\text{kg}\cdot\text{m}^2/\text{s}^2$), derived from Newton's second law for rotation $J\dot{\omega} = \sum \tau$. Exact unrounded steady states for $R = 1\,\Omega, L = 2\text{ mH}, K_e = K_t = 0.3, D = 1.4\times 10^{-3}\text{ N}\cdot\text{m}\cdot\text{s/rad}, J = 3.5\times 10^{-4}\text{ kg}\cdot\text{m}^2, u_a = 6\text{ V}$ are:
> - $T_{ld} = 0\text{ N}\cdot\text{m} \implies \omega_{ss} = 19.69365\text{ rad/s}, \; i_{ss} = 0.09190\text{ A}$
> - $T_{ld} = 0.1\text{ N}\cdot\text{m} \implies \omega_{ss} = 18.59956\text{ rad/s}, \; i_{ss} = 0.42013\text{ A}$

### 2.6 Coupled Hydraulic Tanks (`CoupledTanksHydraulic`)
For interacting tanks with cross-sectional areas $C_1, C_2$ [$\text{m}^2$] and resistances $R_1, R_2$ [$\text{h/m}^2$]:

$$C_1 \dot{h}_1 = q_{\text{in}} - q_1, \qquad C_2 \dot{h}_2 = q_1 - q_2$$

- **Linearized mode:** $q_1 = (h_1 - h_2)/R_1$, $q_2 = h_2 / R_2$. Because $h_2(t) = R_2 q_2(t)$ holds algebraically at all times, linear regression of $h_2(q_2)$ yields $R^2 = 1.000000$, whereas $h_1(t) = R_1 q_1(t) + h_2(t)$ couples dynamically to $h_2(t)$ across the transient, creating slight curvature captured by degree-3 polynomial regression ($R^2 > 0.9999$).
- **Nonlinear Torricelli mode:** $q_1 = k_1 \operatorname{sign}(h_1 - h_2)\sqrt{|h_1 - h_2|}$, $q_2 = k_2 \sqrt{\max(h_2, 0)}$, retaining exact steady-state parity $[h_1, h_2, q_1, q_2]^T = [2, 1, 1, 1]^T$ for $q_{\text{in}} = 1\text{ m}^3/\text{h}, k_1 = k_2 = 1$.

---

## 3. Quadratic-Phase Chirp & Sweep-Rate Limit (`chirp_analyzer.hpp`)

A linear frequency sweep from $f_i$ to $f_f$ over $T_{\text{sim}}$ ($k = (f_f - f_i)/T_{\text{sim}}$) has instantaneous frequency $f(t) = f_i + kt$ and quadratic phase:

$$\phi(t) = 2\pi \left(f_i t + \frac{1}{2}k t^2\right) + \phi_0, \qquad u(t) = A\sin(\phi(t))$$

For a lightly damped mode with resonance frequency $f_r$, damping ratio $\zeta$, $-3\text{ dB}$ bandwidth $\text{BW} = 2\zeta f_r$, and ring-up time constant $\tau_r = (\pi \cdot \text{BW})^{-1}$, quasi-steady-state response requires dwelling at least $N_{\text{dwell}}$ time constants inside $\text{BW}$:

$$T_{\text{dwell}} = \frac{\text{BW}}{|k|} \ge N_{\text{dwell}} \tau_r \iff |k| \le \frac{\pi \cdot \text{BW}^2}{N_{\text{dwell}}} = \frac{4\pi \zeta^2 f_r^2}{N_{\text{dwell}}}$$

`ChirpAnalyzer::check_sweep_rate` evaluates this bound explicitly and flags expected ringing/attenuation when violated (e.g., fast sweeps across the $35.1\text{ dB}$, $\zeta \approx 0.0088$ mode at $f_1 = 0.99\text{ Hz}$).

---

## 4. Batch QR Regression & Stabilized Online RLS (`sysid.hpp`)

### 4.1 Normal Equations vs. Pivoted Householder QR
Normal equations $(\mathbf{X}^T\mathbf{X})\boldsymbol{\theta} = \mathbf{X}^T\mathbf{y}$ square the Vandermonde design matrix condition number ($\kappa(\mathbf{X}^T\mathbf{X}) = \kappa(\mathbf{X})^2$). `fit_polynomial_qr` solves directly via `Eigen::ColPivHouseholderQR` and reports $\kappa(\mathbf{X}) = \sigma_{\max}(\mathbf{X}) / \sigma_{\min}(\mathbf{X})$ via `JacobiSVD`.

### 4.2 Joseph-Form RLS with Anti-Windup & State-Variable Filtering
To prevent covariance asymmetry or loss of positive-definiteness during long online runs, `RLSEstimator` uses the exact **Joseph-stabilized covariance update** with forgetting factor $\lambda \in (0, 1]$:

$$\mathbf{k}_k = \frac{\mathbf{P}_{k-1}\boldsymbol{\phi}_k}{\lambda + \boldsymbol{\phi}_k^T \mathbf{P}_{k-1} \boldsymbol{\phi}_k}, \qquad \mathbf{M}_k = \mathbf{I} - \mathbf{k}_k \boldsymbol{\phi}_k^T$$
$$\mathbf{P}_k = \frac{1}{\lambda}\left(\mathbf{M}_k \mathbf{P}_{k-1} \mathbf{M}_k^T + \lambda \mathbf{k}_k \mathbf{k}_k^T\right), \qquad \mathbf{P}_k \leftarrow \frac{1}{2}\left(\mathbf{P}_k + \mathbf{P}_k^T\right)$$

Anti-windup protection combines an excitation gate ($\|\boldsymbol{\phi}_k\|_2^2 \ge \epsilon_{\text{min}}$) with a bounded-trace cap ($\operatorname{tr}(\mathbf{P}_k) \le \text{max\_cov\_trace}$). All scratch buffers are preallocated in the constructor for zero heap allocations inside `update()`.

To estimate $T_{ld}(t)$ and $R_a(t)$ from noisy DC motor measurements without differentiating measurement noise, signals pass through a continuous-time **State-Variable Filter** $F(s) = \frac{1}{\tau_f s + 1}$ whose derivative output is purely algebraic: $(\dot{z})_f = (z - z_f)/\tau_f$.
