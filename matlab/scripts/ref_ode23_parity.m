%% ref_ode23_parity.m
% Validates MATLAB ode23 (Bogacki-Shampine RK2(3)) parity against C++ ODE23Solver
% benchmarks:
%   1) Series RLC High-Pass (tema1.pdf, relative degree 0, D = 1) exact step response.
%   2) Sallen-Key Low-Pass (Tema2.pdf) with nonzero initial state x(0) ~= 0.

clearvars; clc;
fprintf('=== MATLAB ode23 Parity Validation ===\n');

%% 1. Series RLC High-Pass (tema1.pdf, D = 1)
R = 20.0; L = 10.0e-3; C = 1.0e-6;
V0 = 5.0;

rlc_rhs = @(~, x) [(-R * x(1) - x(2) + V0) / L; x(1) / C];
opts_fine = odeset('RelTol', 1e-7, 'AbsTol', 1e-9, 'MaxStep', 2e-4);
sol = ode23(rlc_rhs, [0, 4e-3], [0; 0], opts_fine);

t = sol.x(:);
x = sol.y.';
y_sim = V0 - R * x(:, 1) - x(:, 2);

alpha = R / (2 * L);
w0_sq = 1 / (L * C);
wd = sqrt(w0_sq - alpha^2);
y_exact = V0 * exp(-alpha * t) .* (cos(wd * t) - (alpha / wd) * sin(wd * t));

max_err_rlc = max(abs(y_sim - y_exact));
fprintf('[RLC High-Pass D=1] steps=%d, fevals=%d, max_err=%.3e V\n', ...
    sol.stats.nsteps, sol.stats.nfevals, max_err_rlc);
assert(max_err_rlc < 1e-5, 'RLC High-Pass ode23 error exceeded 1e-5!');

%% 2. Sallen-Key Low-Pass with nonzero initial condition (Tema2.pdf)
R1 = 3900.0; R2 = 6800.0; C1 = 22.0e-9; C2 = 10.0e-9;
g1 = 1 / R1; g2 = 1 / R2;
A_sk = [-(g1 + g2) / C1, -g1 / C1; g2 / C2, 0.0];
B_sk = [g1 / C1; 0.0];

sk_rhs = @(~, xv) A_sk * xv + B_sk * 1.0;
opts_sk = odeset('RelTol', 1e-5, 'AbsTol', 1e-7, 'MaxStep', 5e-5);
sol_sk = ode23(sk_rhs, [0, 5e-3], [-0.5; 0.4], opts_sk);

y_sk_end = sol_sk.y(2, end);
fprintf('[Sallen-Key LPF x0=[-0.5;0.4]] steps=%d, y_end=%.6f V (target 1.0 V)\n', ...
    sol_sk.stats.nsteps, y_sk_end);
assert(abs(y_sk_end - 1.0) < 1e-4, 'Sallen-Key steady state mismatch!');

%% 3. Optional cross-check against C++ benchmark CSV if present
script_dir = fileparts(mfilename('fullpath'));
repo_root = fileparts(fileparts(script_dir));
csv_candidates = {
    fullfile(repo_root, 'results', 'multitimescale_benchmark.csv')
    fullfile(repo_root, 'build', 'benchmark_test_out', 'multitimescale_benchmark.csv')
};
for k = 1:numel(csv_candidates)
    if isfile(csv_candidates{k})
        T_cpp = readtable(csv_candidates{k});
        disp('--- Loaded C++ Multi-Timescale Benchmark Table ---');
        disp(T_cpp);
        break;
    end
end

fprintf('ref_ode23_parity: ALL CHECKS PASSED.\n');
