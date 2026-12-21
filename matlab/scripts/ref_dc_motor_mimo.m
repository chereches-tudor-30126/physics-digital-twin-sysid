%% ref_dc_motor_mimo.m
% Validates DC Motor MIMO electromechanical dynamics (Tema5.pdf, strict SI units)
% under no-load (0 -> 0.2 s) and step load torque T_ld = 0.1 N*m (0.2 -> 0.4 s).

clearvars; clc;
fprintf('=== MATLAB DC Motor MIMO Parity Validation ===\n');

R = 1.0;        % [Ohm]
L = 2.0e-3;     % [H]
Ke = 0.3;       % [V*s/rad]
Kt = 0.3;       % [N*m/A]
D = 1.4e-3;     % [N*m*s/rad]
J = 3.5e-4;     % [kg*m^2]
ua = 6.0;       % [V]

tld_fn = @(t) 0.1 * double(t >= 0.2);
motor_rhs = @(t, x) [
    (-R * x(1) - Ke * x(2) + ua) / L;
    (Kt * x(1) - D * x(2) - tld_fn(t)) / J
];

opts = odeset('RelTol', 1e-6, 'AbsTol', 1e-8, 'MaxStep', 1e-3);
sol1 = ode23(motor_rhs, [0, 0.2], [0; 0], opts);
sol2 = ode23(motor_rhs, [0.2, 0.4], sol1.y(:, end), opts);

i_noload = sol1.y(1, end);
w_noload = sol1.y(2, end);
i_loaded = sol2.y(1, end);
w_loaded = sol2.y(2, end);

fprintf('[No-Load t=0.2s] i_ss = %.5f A (ref: 0.09190), omega_ss = %.5f rad/s (ref: 19.69365)\n', ...
    i_noload, w_noload);
fprintf('[Loaded  t=0.4s] i_ss = %.5f A (ref: 0.42013), omega_ss = %.5f rad/s (ref: 18.59956)\n', ...
    i_loaded, w_loaded);

assert(abs(i_noload - 0.09190) < 1e-3 && abs(w_noload - 19.69365) < 1e-3);
assert(abs(i_loaded - 0.42013) < 1e-3 && abs(w_loaded - 18.59956) < 1e-3);

fprintf('ref_dc_motor_mimo: ALL CHECKS PASSED.\n');
