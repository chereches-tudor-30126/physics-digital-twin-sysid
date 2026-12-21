%% ref_tanks_regression.m
% Validates Coupled Hydraulic Tanks (Tema6.pdf: linearized + nonlinear Torricelli)
% and polynomial regression parity (h2(q2) R^2 = 1.000000, h1(q1) R^2 > 0.9995).

clearvars; clc;
fprintf('=== MATLAB Coupled Tanks & Regression Parity Validation ===\n');

C1 = 1.0; C2 = 1.0;
R1 = 1.0; R2 = 1.0;
qin = 1.0;

lin_rhs = @(~, h) [(qin - (h(1) - h(2)) / R1) / C1; ((h(1) - h(2)) / R1 - h(2) / R2) / C2];
nl_rhs = @(~, h) [
    (qin - sign(max(h(1), 0) - max(h(2), 0)) * sqrt(abs(max(h(1), 0) - max(h(2), 0)))) / C1;
    (sign(max(h(1), 0) - max(h(2), 0)) * sqrt(abs(max(h(1), 0) - max(h(2), 0))) - sqrt(max(h(2), 0))) / C2
];

opts = odeset('RelTol', 1e-6, 'AbsTol', 1e-8, 'MaxStep', 0.05);
sol_lin = ode23(lin_rhs, [0, 20.0], [0; 0], opts);
sol_nl = ode23(nl_rhs, [0, 50.0], [0; 0], opts);

t_grid = (0:0.1:20.0).';
h_lin = deval(sol_lin, t_grid).';
q1_lin = (h_lin(:, 1) - h_lin(:, 2)) / R1;
q2_lin = h_lin(:, 2) / R2;

% Degree-1 regression for h2(q2)
p_h2 = polyfit(q2_lin, h_lin(:, 2), 1);
h2_hat = polyval(p_h2, q2_lin);
mse_h2 = mean((h_lin(:, 2) - h2_hat).^2);
r2_h2 = 1 - sum((h_lin(:, 2) - h2_hat).^2) / sum((h_lin(:, 2) - mean(h_lin(:, 2))).^2);

% Degree-3 regression for h1(q1)
p_h1 = polyfit(q1_lin, h_lin(:, 1), 3);
h1_hat = polyval(p_h1, q1_lin);
mse_h1 = mean((h_lin(:, 1) - h1_hat).^2);
r2_h1 = 1 - sum((h_lin(:, 1) - h1_hat).^2) / sum((h_lin(:, 1) - mean(h_lin(:, 1))).^2);

fprintf('[Linearized h2(q2) deg-1] R2 = %.6f, MSE = %.6e\n', r2_h2, mse_h2);
fprintf('[Linearized h1(q1) deg-3] R2 = %.6f, MSE = %.6f\n', r2_h1, mse_h1);
fprintf('[Torricelli t=50h] h1 = %.4f m, h2 = %.4f m (target 2.0, 1.0)\n', ...
    sol_nl.y(1, end), sol_nl.y(2, end));

assert(abs(r2_h2 - 1.0) < 1e-6);
assert(r2_h1 > 0.9995 && mse_h1 < 2e-4);
assert(abs(sol_nl.y(1, end) - 2.0) < 1e-3 && abs(sol_nl.y(2, end) - 1.0) < 1e-3);

%% Cross-check against C++ coupled_tanks_trajectories.csv if present
script_dir = fileparts(mfilename('fullpath'));
repo_root = fileparts(fileparts(script_dir));
csv_tanks = fullfile(repo_root, 'build', 'benchmark_test_out', 'coupled_tanks_trajectories.csv');
if isfile(csv_tanks)
    Tc = readtable(csv_tanks);
    max_h1_diff = max(abs(Tc.h1_lin_m - h_lin(:, 1)));
    max_h2_diff = max(abs(Tc.h2_lin_m - h_lin(:, 2)));
    fprintf('[C++ vs MATLAB CoupledTanks] max |dh1| = %.3e m, max |dh2| = %.3e m\n', ...
        max_h1_diff, max_h2_diff);
    assert(max_h1_diff < 1e-4 && max_h2_diff < 1e-4);
end

fprintf('ref_tanks_regression: ALL CHECKS PASSED.\n');
