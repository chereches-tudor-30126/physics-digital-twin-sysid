%% digital_twin_benchmarks.m
% Programmatically constructs, configures (ode23), saves (.slx), and simulates
% Simulink models for the core physical plants:
%   1. twin_series_rlc_highpass.slx  (D = 1 analytical benchmark)
%   2. twin_twint_notch.slx          (3rd-order corrected A33, A = 1.5)
%   3. twin_quarter_car_rlc4.slx     (4th-order corrected A, B)
%   4. twin_dc_motor_mimo.slx        (MIMO with step load torque at t1 = 0.2 s)

clearvars; clc;
fprintf('=== Simulink Programmatic Model Builder & Benchmark Runner ===\n');

sim_dir = fileparts(mfilename('fullpath'));
if ~license('test', 'Simulink')
    error('Simulink license is required to build and simulate .slx models.');
end

load_system('simulink');

%% Helper to initialize clean Simulink model with ode23 solver
    function setup_model(out_dir, mdl_name, stop_time_str, max_step_str)
        if bdIsLoaded(mdl_name)
            close_system(mdl_name, 0);
        end
        slx_file = fullfile(out_dir, [mdl_name '.slx']);
        if isfile(slx_file)
            delete(slx_file);
        end
        new_system(mdl_name);
        set_param(mdl_name, ...
            'SolverType', 'Variable-step', ...
            'Solver', 'ode23', ...
            'RelTol', '1e-5', ...
            'AbsTol', '1e-7', ...
            'MaxStep', max_step_str, ...
            'StopTime', stop_time_str, ...
            'SaveTime', 'on', ...
            'SaveOutput', 'on', ...
            'ReturnWorkspaceOutputs', 'on');
    end

%% 1. Series RLC High-Pass (D = 1)
mdl1 = 'twin_series_rlc_highpass';
setup_model(sim_dir, mdl1, '0.004', '2e-4');
set_param(mdl1, 'RelTol', '1e-7', 'AbsTol', '1e-9');
R = 20.0; L = 10.0e-3; C = 1.0e-6;
A1 = [-R/L, -1/L; 1/C, 0];
B1 = [1/L; 0];
C1 = [-R, -1];
D1 = 1;

add_block('simulink/Sources/Constant', [mdl1 '/u_step'], 'Value', '5.0', 'Position', [50, 90, 90, 120]);
add_block('simulink/Continuous/State-Space', [mdl1 '/RLC_HighPass'], ...
    'A', mat2str(A1, 15), 'B', mat2str(B1, 15), 'C', mat2str(C1, 15), 'D', mat2str(D1, 15), ...
    'X0', '[0; 0]', 'Position', [180, 80, 290, 130]);
add_block('simulink/Sinks/Out1', [mdl1 '/v_L'], 'Position', [370, 95, 400, 115]);
add_line(mdl1, 'u_step/1', 'RLC_HighPass/1');
add_line(mdl1, 'RLC_HighPass/1', 'v_L/1');
save_system(mdl1, fullfile(sim_dir, [mdl1 '.slx']));

simOut1 = sim(mdl1);
t1 = simOut1.tout;
y1 = simOut1.yout.getElement(1).Values.Data;
alpha = R / (2 * L);
wd = sqrt(1 / (L * C) - alpha^2);
y1_exact = 5.0 * exp(-alpha * t1) .* (cos(wd * t1) - (alpha / wd) * sin(wd * t1));
err1 = max(abs(y1 - y1_exact));
fprintf('[Simulink %s] max error vs analytical = %.3e V\n', mdl1, err1);
assert(err1 < 1e-4);
close_system(mdl1, 0);

%% 2. Active Twin-T Notch Filter (corrected A33)
mdl2 = 'twin_twint_notch';
setup_model(sim_dir, mdl2, '0.01', '5e-5');
Rn1 = 15000.0; Rn2 = 15000.0; Rn3 = 6800.0;
Cn1 = 10.0e-9; Cn2 = 10.0e-9; Cn3 = 20.0e-9;
Gain = 1.5;
A2 = [
    -(1/(Rn2*Cn1) + 1/(Rn3*Cn1)), -1/(Rn2*Cn1), -1/(Rn2*Cn1);
    -1/(Rn2*Cn2),                 -1/(Rn2*Cn2), -1/(Rn2*Cn2);
    -1/(Rn2*Cn3),                 -1/(Rn2*Cn3), -(1/(Rn1*Cn3) + 1/(Rn2*Cn3))
];
B2 = [1/(Rn2*Cn1) + 1/(Rn3*Cn1); 1/(Rn2*Cn2); 1/(Rn1*Cn3) + 1/(Rn2*Cn3)];
C2 = [-Gain, -Gain, 0];
D2 = Gain;

add_block('simulink/Sources/Constant', [mdl2 '/u_in'], 'Value', '1.0', 'Position', [50, 90, 90, 120]);
add_block('simulink/Continuous/State-Space', [mdl2 '/TwinT_Notch'], ...
    'A', mat2str(A2, 15), 'B', mat2str(B2, 15), 'C', mat2str(C2, 15), 'D', mat2str(D2, 15), ...
    'X0', '[0; 0; 0]', 'Position', [180, 80, 290, 130]);
add_block('simulink/Sinks/Out1', [mdl2 '/v_out'], 'Position', [370, 95, 400, 115]);
add_line(mdl2, 'u_in/1', 'TwinT_Notch/1');
add_line(mdl2, 'TwinT_Notch/1', 'v_out/1');
save_system(mdl2, fullfile(sim_dir, [mdl2 '.slx']));

simOut2 = sim(mdl2);
y2 = simOut2.yout.getElement(1).Values.Data;
fprintf('[Simulink %s] y(0)=%.3f V, y_end=%.4f V (gain A=%.2f)\n', mdl2, y2(1), y2(end), Gain);
assert(abs(y2(1) - Gain) < 1e-6 && abs(y2(end) - Gain) < 1e-2);
close_system(mdl2, 0);

%% 3. 4th-Order Quarter-Car RLC
mdl3 = 'twin_quarter_car_rlc4';
setup_model(sim_dir, mdl3, '120.0', '0.02');
M1 = 25.5; M2 = 250.0; K1 = 17535.1; K2 = 23283.3; Dm = 167.83;
L1 = 1/K1; L2 = 1/K2; Cq1 = M1; Cq2 = M2; Rq2 = 1/Dm;
A3 = [
    0, -1/L1, 0, 0;
    1/Cq1, -1/(Cq1*Rq2), -1/Cq1, 1/(Cq1*Rq2);
    0, 1/L2, 0, -1/L2;
    0, 1/(Cq2*Rq2), 1/Cq2, -1/(Cq2*Rq2)
];
B3 = [1/L1; 0; 0; 0];
C3 = [0, 0, 0, 1];
D3 = 0;

add_block('simulink/Sources/Constant', [mdl3 '/road_vel'], 'Value', '1.0', 'Position', [50, 90, 90, 120]);
add_block('simulink/Continuous/State-Space', [mdl3 '/QuarterCar_RLC4'], ...
    'A', mat2str(A3, 15), 'B', mat2str(B3, 15), 'C', mat2str(C3, 15), 'D', mat2str(D3, 15), ...
    'X0', '[0; 0; 0; 0]', 'Position', [180, 80, 290, 130]);
add_block('simulink/Sinks/Out1', [mdl3 '/v_sprung'], 'Position', [370, 95, 400, 115]);
add_line(mdl3, 'road_vel/1', 'QuarterCar_RLC4/1');
add_line(mdl3, 'QuarterCar_RLC4/1', 'v_sprung/1');
save_system(mdl3, fullfile(sim_dir, [mdl3 '.slx']));

simOut3 = sim(mdl3);
y3 = simOut3.yout.getElement(1).Values.Data;
fprintf('[Simulink %s] steady sprung velocity = %.5f (target 1.0)\n', mdl3, y3(end));
assert(abs(y3(end) - 1.0) < 0.02);
close_system(mdl3, 0);

%% 4. DC Motor MIMO with Step Load Torque at t1 = 0.2 s
mdl4 = 'twin_dc_motor_mimo';
setup_model(sim_dir, mdl4, '0.4', '2e-3');
Rm = 1.0; Lm = 2.0e-3; Ke = 0.3; Kt = 0.3; Dm_rot = 1.4e-3; Jm = 3.5e-4;
A4 = [-Rm/Lm, -Ke/Lm; Kt/Jm, -Dm_rot/Jm];
B4 = [1/Lm, 0; 0, -1/Jm];
C4 = eye(2);
D4 = zeros(2, 2);

add_block('simulink/Sources/Constant', [mdl4 '/u_a'], 'Value', '6.0', 'Position', [40, 60, 80, 90]);
add_block('simulink/Sources/Step', [mdl4 '/T_ld'], 'Time', '0.2', 'Before', '0.0', 'After', '0.1', ...
    'Position', [40, 130, 80, 160]);
add_block('simulink/Signal Routing/Mux', [mdl4 '/Mux'], 'Inputs', '2', 'Position', [130, 80, 140, 140]);
add_block('simulink/Continuous/State-Space', [mdl4 '/DCMotor_MIMO'], ...
    'A', mat2str(A4, 15), 'B', mat2str(B4, 15), 'C', mat2str(C4, 15), 'D', mat2str(D4, 15), ...
    'X0', '[0; 0]', 'Position', [200, 85, 310, 135]);
add_block('simulink/Sinks/Out1', [mdl4 '/y_mimo'], 'Position', [380, 100, 410, 120]);

add_line(mdl4, 'u_a/1', 'Mux/1');
add_line(mdl4, 'T_ld/1', 'Mux/2');
add_line(mdl4, 'Mux/1', 'DCMotor_MIMO/1');
add_line(mdl4, 'DCMotor_MIMO/1', 'y_mimo/1');
save_system(mdl4, fullfile(sim_dir, [mdl4 '.slx']));

simOut4 = sim(mdl4);
t4 = simOut4.tout;
y4 = simOut4.yout.getElement(1).Values.Data;
idx_pre = find(t4 <= 0.199, 1, 'last');
fprintf('[Simulink %s] t<0.2s: i=%.5f A, w=%.5f rad/s | t=0.4s: i=%.5f A, w=%.5f rad/s\n', ...
    mdl4, y4(idx_pre, 1), y4(idx_pre, 2), y4(end, 1), y4(end, 2));
assert(abs(y4(idx_pre, 1) - 0.09190) < 1e-3 && abs(y4(idx_pre, 2) - 19.69365) < 1e-3);
assert(abs(y4(end, 1) - 0.42013) < 1e-3 && abs(y4(end, 2) - 18.59956) < 1e-3);
close_system(mdl4, 0);

fprintf('digital_twin_benchmarks: ALL 4 SIMULINK MODELS BUILT, SAVED, AND VALIDATED.\n');
