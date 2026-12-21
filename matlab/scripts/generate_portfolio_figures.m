%% generate_portfolio_figures.m
% Generates the 4 publication-quality 300-DPI PNG figures in docs/figures/
% directly from the C++ `twin_benchmark` CSV outputs (matching scripts/plot_twin_results.py).

clearvars; clc;

script_dir = fileparts(mfilename('fullpath'));
repo_root = fileparts(fileparts(script_dir));
fig_dir = fullfile(repo_root, 'docs', 'figures');
if ~isfolder(fig_dir)
    mkdir(fig_dir);
end

csv_dir = fullfile(repo_root, 'results');
if ~isfile(fullfile(csv_dir, 'multitimescale_benchmark.csv'))
    csv_dir = fullfile(repo_root, 'build', 'benchmark_test_out');
end
assert(isfile(fullfile(csv_dir, 'multitimescale_benchmark.csv')), ...
    'Benchmark CSVs not found. Run twin_benchmark first.');

%% 1. solver_multitimescale.png
Tm = readtable(fullfile(csv_dir, 'multitimescale_benchmark.csv'));
scenarios = unique(Tm.scenario, 'stable');
n_sc = numel(scenarios);
ode23_evals = zeros(n_sc, 1);
rk4_evals = zeros(n_sc, 1);
for i = 1:n_sc
    idx23 = strcmp(Tm.scenario, scenarios{i}) & strcmp(Tm.solver, 'ODE23');
    idxrk = strcmp(Tm.scenario, scenarios{i}) & strcmp(Tm.solver, 'RK4_fixed');
    ode23_evals(i) = Tm.rhs_evals(idx23);
    rk4_evals(i) = Tm.rhs_evals(idxrk);
end

f1 = figure('Visible', 'off', 'Position', [100, 100, 1200, 460], 'Color', 'w');
tiledlayout(1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
labels_short = {'Twin-T Notch (1.06 kHz)', 'Quarter-Car (0.99 Hz)', 'Coupled Tanks (Slow)', 'Pulse+Decay (2ms-10s)'};

nexttile;
b = bar([ode23_evals, rk4_evals], 'grouped');
b(1).FaceColor = [0.12, 0.47, 0.71];
b(2).FaceColor = [0.84, 0.15, 0.16];
set(gca, 'YScale', 'log', 'XTick', 1:n_sc, 'XTickLabel', labels_short, 'XTickLabelRotation', 12, 'GridAlpha', 0.3);
grid on;
ylabel('RHS Evaluations (log scale)');
title('Multi-Timescale Solver Efficiency: ODE23 vs. RK4');
legend({'Adaptive ODE23 (FSAL)', 'Fixed-Step RK4'}, 'Location', 'northwest');
for i = 1:n_sc
    text(b(1).XEndPoints(i), ode23_evals(i) * 1.25, sprintf('%d', ode23_evals(i)), 'HorizontalAlignment', 'center', 'FontSize', 8);
    text(b(2).XEndPoints(i), rk4_evals(i) * 1.25, sprintf('%d', rk4_evals(i)), 'HorizontalAlignment', 'center', 'FontSize', 8);
end
ylim([10, max(rk4_evals) * 4]);

nexttile;
speedups = rk4_evals ./ max(ode23_evals, 1);
bs = bar(speedups, 0.55);
bs.FaceColor = [0.17, 0.63, 0.17];
set(gca, 'YScale', 'log', 'XTick', 1:n_sc, 'XTickLabel', labels_short, 'XTickLabelRotation', 12, 'GridAlpha', 0.3);
grid on;
ylabel('RHS Reduction Factor (RK4 / ODE23)');
title('Adaptive Step-Size Advantage Across 5 Orders of Magnitude');
for i = 1:n_sc
    text(i, speedups(i) * 1.25, sprintf('%.1fx', speedups(i)), 'HorizontalAlignment', 'center', 'FontWeight', 'bold', 'FontSize', 9);
end
ylim([1, max(speedups) * 4]);

exportgraphics(f1, fullfile(fig_dir, 'solver_multitimescale.png'), 'Resolution', 300);
close(f1);

%% 2. chirp_notch_and_quartercar.png
Tn = readtable(fullfile(csv_dir, 'chirp_notch.csv'));
Tqc = readtable(fullfile(csv_dir, 'chirp_quartercar_f1.csv'));
Tqb = readtable(fullfile(csv_dir, 'bode_quartercar.csv'));

f2 = figure('Visible', 'off', 'Position', [100, 100, 1220, 460], 'Color', 'w');
tiledlayout(1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

nexttile;
plot(Tn.freq_hz, Tn.bode_mag, 'k-', 'LineWidth', 1.8); hold on;
plot(Tn.freq_hz, Tn.chirp_mag, 'b--', 'LineWidth', 1.5);
[~, idx_min] = min(Tn.chirp_mag);
scatter(Tn.freq_hz(idx_min), Tn.chirp_mag(idx_min), 50, 'r', 'filled');
xline(1061.03, ':', 'Color', [0.17, 0.63, 0.17], 'LineWidth', 1.3);
grid on;
xlabel('Frequency [Hz]');
ylabel('Linear Gain Magnitude |H(f)|');
title('Active Twin-T Notch (E12 R_3 = 6.8 k\Omega, A = 1.5)');
legend({'Analytical Bode |H(j\omega)|', 'Chirp Envelope Ratio', ...
    sprintf('Detected Notch: %.1f Hz', Tn.freq_hz(idx_min)), 'Nominal f_0 = 1061.0 Hz'}, 'Location', 'southeast');

nexttile;
semilogx(Tqb.freq_hz, Tqb.bode_db, 'k-', 'LineWidth', 1.8); hold on;
semilogx(Tqc.freq_hz, Tqc.chirp_db, 'Color', [1.0, 0.5, 0.05], 'LineWidth', 1.8);
xline(0.99, ':', 'Color', [0.84, 0.15, 0.16], 'LineWidth', 1.3);
xline(6.28, ':', 'Color', [0.17, 0.63, 0.17], 'LineWidth', 1.3);
grid on;
xlabel('Frequency [Hz] (log scale)');
ylabel('Magnitude [dB]');
title('Quarter-Car 4th-Order RLC / 2-DOF Suspension Bode & Chirp');
legend({'Analytical 4th-Order Bode [dB]', 'Slow Chirp Sweep (0.75-1.25 Hz)', ...
    'f_1 = 0.99 Hz (35.1 dB)', 'f_2 = 6.28 Hz (0.14x)'}, 'Location', 'northeast');

exportgraphics(f2, fullfile(fig_dir, 'chirp_notch_and_quartercar.png'), 'Resolution', 300);
close(f2);

%% 3. dc_motor_mimo_rls.png
Tdc = readtable(fullfile(csv_dir, 'dc_motor_rls.csv'));
f3 = figure('Visible', 'off', 'Position', [100, 100, 1220, 700], 'Color', 'w');
tiledlayout(2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

nexttile;
plot(Tdc.t_s, Tdc.i_a_noisy_a, 'Color', [0.68, 0.78, 0.91], 'LineWidth', 0.7); hold on;
plot(Tdc.t_s, Tdc.i_a_clean_a, 'Color', [0.12, 0.47, 0.71], 'LineWidth', 1.6);
grid on;
ylabel('Armature Current i_a [A]');
title('DC Motor Armature Current Response');
legend({'Measured i_a (noisy)', 'Clean i_a [A]'}, 'Location', 'northwest');

nexttile;
plot(Tdc.t_s, Tdc.omega_noisy_rad_s, 'Color', [1.0, 0.73, 0.47], 'LineWidth', 0.7); hold on;
plot(Tdc.t_s, Tdc.omega_clean_rad_s, 'Color', [1.0, 0.50, 0.05], 'LineWidth', 1.6);
grid on;
ylabel('Angular Velocity \omega [rad/s]');
title('DC Motor Rotor Speed Response');
legend({'Measured \omega (noisy)', 'Clean \omega [rad/s]'}, 'Location', 'southeast');

nexttile;
plot(Tdc.t_s, Tdc.t_ld_true_nm, 'k--', 'LineWidth', 1.6); hold on;
plot(Tdc.t_s, Tdc.t_ld_est_nm, 'Color', [0.17, 0.63, 0.17], 'LineWidth', 1.6);
xline(0.2, ':', 'Color', [0.5, 0.5, 0.5]);
grid on;
xlabel('Time [s]');
ylabel('Load Torque T_{ld} [N\cdotm]');
title('Online RLS Load Torque Tracking (Step at t_1 = 0.2 s)');
legend({'True T_{ld} [N\cdotm]', 'Online RLS Estimate'}, 'Location', 'southeast');

nexttile;
plot(Tdc.t_s, Tdc.r_a_true_ohm, 'k--', 'LineWidth', 1.6); hold on;
plot(Tdc.t_s, Tdc.r_a_est_ohm, 'Color', [0.84, 0.15, 0.16], 'LineWidth', 1.6);
xline(0.4, ':', 'Color', [0.5, 0.5, 0.5]);
grid on;
xlabel('Time [s]');
ylabel('Armature Resistance R_a [\Omega]');
title('Online RLS Resistance Drift Tracking (Step at t_2 = 0.4 s)');
ylim([0.7, 1.8]);
legend({'True R_a [\Omega]', 'Online RLS Estimate'}, 'Location', 'southeast');

exportgraphics(f3, fullfile(fig_dir, 'dc_motor_mimo_rls.png'), 'Resolution', 300);
close(f3);

%% 4. coupled_tanks_sysid.png
Ttr = readtable(fullfile(csv_dir, 'coupled_tanks_trajectories.csv'));
Trg = readtable(fullfile(csv_dir, 'coupled_tanks_regression.csv'));

f4 = figure('Visible', 'off', 'Position', [100, 100, 1400, 440], 'Color', 'w');
tiledlayout(1, 3, 'TileSpacing', 'compact', 'Padding', 'compact');

nexttile;
plot(Ttr.t_h, Ttr.h1_lin_m, 'Color', [0.12, 0.47, 0.71], 'LineWidth', 1.7); hold on;
plot(Ttr.t_h, Ttr.h2_lin_m, 'Color', [1.0, 0.50, 0.05], 'LineWidth', 1.7);
plot(Ttr.t_h, Ttr.h1_nl_m, '--', 'Color', [0.12, 0.47, 0.71], 'LineWidth', 1.4);
plot(Ttr.t_h, Ttr.h2_nl_m, '--', 'Color', [1.0, 0.50, 0.05], 'LineWidth', 1.4);
grid on;
xlabel('Time [h]');
ylabel('Tank Level [m]');
title('Coupled Tanks: Linearized vs. Torricelli');
legend({'h_1 Linearized', 'h_2 Linearized', 'h_1 Torricelli', 'h_2 Torricelli'}, 'Location', 'southeast');

nexttile;
plot(Trg.q1_m3h, Trg.h1_true_m, 'Color', [0.12, 0.47, 0.71], 'LineWidth', 2.0); hold on;
plot(Trg.q1_m3h, Trg.h1_pred_m, 'r--', 'LineWidth', 1.5);
plot(Trg.q2_m3h, Trg.h2_true_m, 'Color', [0.17, 0.63, 0.17], 'LineWidth', 2.0);
plot(Trg.q2_m3h, Trg.h2_pred_m, 'k:', 'LineWidth', 1.6);
grid on;
xlabel('Flow Rate q [m^3/h]');
ylabel('Tank Level h [m]');
title('Batch Polynomial SysID (QR Decomposition)');
legend({'Simulated h_1(q_1)', 'QR Deg-3 Fit', 'Simulated h_2(q_2)', 'QR Deg-1 Fit (R^2=1.0)'}, 'Location', 'northwest');

nexttile;
plot(Trg.q1_m3h, (Trg.h1_true_m - Trg.h1_pred_m) * 1e3, 'Color', [0.84, 0.15, 0.16], 'LineWidth', 1.5); hold on;
plot(Trg.q2_m3h, (Trg.h2_true_m - Trg.h2_pred_m) * 1e3, 'Color', [0.17, 0.63, 0.17], 'LineWidth', 1.5);
yline(0.0, 'k:');
grid on;
xlabel('Flow Rate q [m^3/h]');
ylabel('Regression Residual [mm]');
title('Identification Residuals');
legend({'h_1 Residual [mm]', 'h_2 Residual [mm]'}, 'Location', 'northeast');

exportgraphics(f4, fullfile(fig_dir, 'coupled_tanks_sysid.png'), 'Resolution', 300);
close(f4);

fprintf('Generated all 4 portfolio figures (300 DPI) in %s\n', fig_dir);
