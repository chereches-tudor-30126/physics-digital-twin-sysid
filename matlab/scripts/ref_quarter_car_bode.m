%% ref_quarter_car_bode.m
% Validates frequency responses of Sallen-Key LPF, Active Twin-T Notch (corrected
% A33), and 4th-order RLC / 2-DOF Quarter-Car Suspension against C++ plants.hpp.

clearvars; clc;
fprintf('=== MATLAB Frequency-Response & Bode Parity Validation ===\n');

%% 1. Sallen-Key LPF (Tema2.pdf)
R1 = 3900.0; R2 = 6800.0; C1 = 22.0e-9; C2 = 10.0e-9;
f0_sk = 1.0 / (2 * pi * sqrt(R1 * R2 * C1 * C2));
zeta_sk = 0.5 * (2 * pi * f0_sk) * (R1 + R2) * C2;
fprintf('[Sallen-Key] f0 = %.2f Hz, zeta = %.5f\n', f0_sk, zeta_sk);
assert(abs(f0_sk - 2083.69) < 1.0 && abs(zeta_sk - 0.7004) < 1e-3);

%% 2. Active Twin-T Notch Filter (Tema3.pdf - corrected A33)
Rn1 = 15000.0; Rn2 = 15000.0; Rn3 = 6800.0;
Cn1 = 10.0e-9; Cn2 = 10.0e-9; Cn3 = 20.0e-9;
R4 = 5000.0; R5 = 10000.0;
Gain = 1.0 + R4 / R5;  % 1.5

A_tt = [
    -(1 / (Rn2 * Cn1) + 1 / (Rn3 * Cn1)), -1 / (Rn2 * Cn1), -1 / (Rn2 * Cn1);
    -1 / (Rn2 * Cn2),                     -1 / (Rn2 * Cn2), -1 / (Rn2 * Cn2);
    -1 / (Rn2 * Cn3),                     -1 / (Rn2 * Cn3), -(1 / (Rn1 * Cn3) + 1 / (Rn2 * Cn3))
];
B_tt = [1 / (Rn2 * Cn1) + 1 / (Rn3 * Cn1); 1 / (Rn2 * Cn2); 1 / (Rn1 * Cn3) + 1 / (Rn2 * Cn3)];
C_tt = [-Gain, -Gain, 0.0];
D_tt = Gain;

f0_tt = 1.0 / (2 * pi * sqrt(Rn1 * Rn2 * Cn1 * Cn2));
jw0 = 1i * 2 * pi * f0_tt;
H_tt_f0 = C_tt * ((jw0 * eye(3) - A_tt) \ B_tt) + D_tt;
norm_res = abs(H_tt_f0) / Gain;
fprintf('[Twin-T Notch] f0 = %.2f Hz, A = %.2f, A33 = %.1f, norm_residual = %.5f\n', ...
    f0_tt, Gain, A_tt(3, 3), norm_res);
assert(A_tt(3, 3) < -1000.0, 'Twin-T A33 must be strictly negative!');
assert(norm_res > 0.005 && norm_res < 0.05, 'Twin-T E12 residual out of expected range!');

%% 3. 4th-Order RLC / 2-DOF Quarter-Car Suspension (Tema4.pdf - corrected A, B)
M1 = 25.5; M2 = 250.0;
K1 = 17535.1; K2 = 23283.3; D2 = 167.83;
L1 = 1 / K1; L2 = 1 / K2; Cq1 = M1; Cq2 = M2; Rq2 = 1 / D2;

A_qc = [
    0.0,      -1 / L1,         0.0,      0.0;
    1 / Cq1,  -1 / (Cq1 * Rq2), -1 / Cq1, 1 / (Cq1 * Rq2);
    0.0,       1 / L2,         0.0,     -1 / L2;
    0.0,       1 / (Cq2 * Rq2), 1 / Cq2, -1 / (Cq2 * Rq2)
];
B_qc = [1 / L1; 0.0; 0.0; 0.0];
C_qc = [0.0, 0.0, 0.0, 1.0];

freqs1 = 0.5:0.002:2.0;
mags1 = arrayfun(@(f) abs(C_qc * ((1i * 2 * pi * f * eye(4) - A_qc) \ B_qc)), freqs1);
[pk1_mag, idx1] = max(mags1);
pk1_freq = freqs1(idx1);
pk1_db = 20 * log10(pk1_mag);

freqs2 = 4.5:0.01:10.0;
mags2 = arrayfun(@(f) abs(C_qc * ((1i * 2 * pi * f * eye(4) - A_qc) \ B_qc)), freqs2);
[pk2_mag, idx2] = max(mags2);
pk2_freq = freqs2(idx2);

fprintf('[Quarter-Car RLC4] f1 = %.3f Hz (%.2f dB), f2 = %.3f Hz (%.4fx)\n', ...
    pk1_freq, pk1_db, pk2_freq, pk2_mag);
assert(abs(pk1_freq - 0.99) < 0.02 && abs(pk1_db - 35.1) < 0.7);
assert(abs(pk2_freq - 6.28) < 0.15 && abs(pk2_mag - 0.14) < 0.02);

%% 4. Cross-check against C++ bode_quartercar.csv if present
script_dir = fileparts(mfilename('fullpath'));
repo_root = fileparts(fileparts(script_dir));
csv_bode = fullfile(repo_root, 'build', 'benchmark_test_out', 'bode_quartercar.csv');
if isfile(csv_bode)
    Tb = readtable(csv_bode);
    mags_m = arrayfun(@(f) abs(C_qc * ((1i * 2 * pi * f * eye(4) - A_qc) \ B_qc)), Tb.freq_hz);
    max_bode_diff = max(abs(mags_m - Tb.bode_mag));
    fprintf('[C++ vs MATLAB Bode Parity] max |H_matlab - H_cpp| = %.3e\n', max_bode_diff);
    assert(max_bode_diff < 1e-4);  % 6-digit default CSV precision (< 1e-6 relative)
end

fprintf('ref_quarter_car_bode: ALL CHECKS PASSED.\n');
