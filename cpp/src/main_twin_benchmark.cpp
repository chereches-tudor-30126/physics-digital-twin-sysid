#include "twin/chirp_analyzer.hpp"
#include "twin/ode23_solver.hpp"
#include "twin/plants.hpp"
#include "twin/sysid.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;

void write_multitimescale_csv(const fs::path& out_dir) {
    // Compare adaptive ODE23 vs fixed-step RK4 on 3 timescales:
    //   1) Fast (Twin-T Notch 1.06 kHz), 2) Medium (Quarter-Car 0.99 Hz),
    //   3) Multi-timescale pulse+relaxation (2 ms transient -> 10 s horizon)
    std::ofstream f(out_dir / "multitimescale_benchmark.csv");
    f << "scenario,solver,duration_s,accepted_steps,rejected_steps,rhs_evals,max_dt_s,min_dt_s\n";

    const twin::SolverConfig cfg{1.0e-7, 1.0e-5, 0.0, 1.0e-12, 0.5, 0.9, 0.2, 5.0, 1000000};
    const twin::ODE23Solver ode23(cfg);

    // 1. Twin-T Notch (step input, 0 -> 10 ms)
    {
        const twin::TwinTNotchFilter notch;
        const twin::InputFunction u = [](double /*t*/) { return twin::Vec::Constant(1, 1.0); };
        const auto t23 = ode23.integrate(notch, u, twin::Vec::Zero(3), 0.0, 0.01);
        const auto trk = twin::RK4Solver::integrate(notch, u, twin::Vec::Zero(3), 0.0, 0.01, 2.0e-5);
        f << "TwinTNotch_1.06kHz,ODE23,0.01," << t23.stats.accepted_steps << ","
          << t23.stats.rejected_steps << "," << t23.stats.rhs_evals << ","
          << t23.stats.max_dt << "," << t23.stats.min_dt << "\n";
        f << "TwinTNotch_1.06kHz,RK4_fixed,0.01," << trk.stats.accepted_steps << ","
          << trk.stats.rejected_steps << "," << trk.stats.rhs_evals << ","
          << trk.stats.max_dt << "," << trk.stats.min_dt << "\n";
    }

    // 2. Quarter-Car 4th-order RLC (step input, 0 -> 15 s)
    {
        const twin::QuarterCarRLC4thOrder qc;
        const twin::InputFunction u = [](double /*t*/) { return twin::Vec::Constant(1, 1.0); };
        const auto t23 = ode23.integrate(qc, u, twin::Vec::Zero(4), 0.0, 15.0);
        const auto trk = twin::RK4Solver::integrate(qc, u, twin::Vec::Zero(4), 0.0, 15.0, 2.0e-3);
        f << "QuarterCar_0.99Hz,ODE23,15.0," << t23.stats.accepted_steps << ","
          << t23.stats.rejected_steps << "," << t23.stats.rhs_evals << ","
          << t23.stats.max_dt << "," << t23.stats.min_dt << "\n";
        f << "QuarterCar_0.99Hz,RK4_fixed,15.0," << trk.stats.accepted_steps << ","
          << trk.stats.rejected_steps << "," << trk.stats.rhs_evals << ","
          << trk.stats.max_dt << "," << trk.stats.min_dt << "\n";
    }

    // 3. Coupled Tanks Linear (step input, 0 -> 25 h)
    {
        const twin::CoupledTanksLinear tanks;
        const twin::InputFunction u = [](double /*t*/) { return twin::Vec::Constant(1, 1.0); };
        const auto t23 = ode23.integrate(tanks, u, twin::Vec::Zero(2), 0.0, 25.0);
        const auto trk = twin::RK4Solver::integrate(tanks, u, twin::Vec::Zero(2), 0.0, 25.0, 2.0e-2);
        f << "CoupledTanks_Slow,ODE23,25.0," << t23.stats.accepted_steps << ","
          << t23.stats.rejected_steps << "," << t23.stats.rhs_evals << ","
          << t23.stats.max_dt << "," << t23.stats.min_dt << "\n";
        f << "CoupledTanks_Slow,RK4_fixed,25.0," << trk.stats.accepted_steps << ","
          << trk.stats.rejected_steps << "," << trk.stats.rhs_evals << ","
          << trk.stats.max_dt << "," << trk.stats.min_dt << "\n";
    }

    // 4. Multi-timescale pulse + slow decay (2 ms transient -> 10 s horizon)
    class PulseSlowPlant final : public twin::IDynamicalPlant {
    public:
        [[nodiscard]] int state_dim() const override { return 1; }
        [[nodiscard]] int input_dim() const override { return 1; }
        [[nodiscard]] int output_dim() const override { return 1; }
        [[nodiscard]] twin::Vec rhs(double /*t*/, const twin::Vec& x, const twin::Vec& u) const override {
            twin::Vec dx(1);
            dx(0) = -x(0) + u(0);
            return dx;
        }
        [[nodiscard]] twin::Vec output(double /*t*/, const twin::Vec& x, const twin::Vec& /*u*/) const override {
            return x;
        }
    };
    {
        const PulseSlowPlant plant;
        const twin::InputFunction u = [](double t) {
            return twin::Vec::Constant(1, std::exp(-t / 0.002) + 0.2);
        };
        twin::SolverConfig pulse_cfg = cfg;
        pulse_cfg.initial_step = 1.0e-4;
        const twin::ODE23Solver pulse_ode23(pulse_cfg);
        const auto t23 = pulse_ode23.integrate(plant, u, twin::Vec::Zero(1), 0.0, 10.0);
        const auto trk = twin::RK4Solver::integrate(plant, u, twin::Vec::Zero(1), 0.0, 10.0, 5.0e-4);
        f << "MultiTimescale_2ms_10s,ODE23,10.0," << t23.stats.accepted_steps << ","
          << t23.stats.rejected_steps << "," << t23.stats.rhs_evals << ","
          << t23.stats.max_dt << "," << t23.stats.min_dt << "\n";
        f << "MultiTimescale_2ms_10s,RK4_fixed,10.0," << trk.stats.accepted_steps << ","
          << trk.stats.rejected_steps << "," << trk.stats.rhs_evals << ","
          << trk.stats.max_dt << "," << trk.stats.min_dt << "\n";
    }
}

void write_chirp_csvs(const fs::path& out_dir) {
    // 1. Twin-T Notch Chirp (200 -> 2500 Hz, 0.2 s)
    {
        const twin::TwinTNotchFilter notch;
        const twin::LinearChirp chirp({1.0, 200.0, 2500.0, 0.20, 0.0});
        twin::SolverConfig cfg;
        cfg.abs_tol = 1.0e-7;
        cfg.rel_tol = 1.0e-5;
        cfg.max_step = 5.0e-5;
        const twin::ODE23Solver solver(cfg);

        const auto adaptive = solver.integrate(
            notch, chirp.as_input_function(), twin::Vec::Zero(3), 0.0, 0.20);
        const auto uniform = twin::ODE23Solver::sample_uniform(
            adaptive, 2.0e-5, notch, chirp.as_input_function());
        const auto frd = twin::ChirpAnalyzer::extract_frequency_response(uniform, chirp, 6.0);

        std::ofstream f(out_dir / "chirp_notch.csv");
        f << "freq_hz,chirp_mag,chirp_db,bode_mag,bode_db\n";
        for (std::size_t i = 0; i < frd.freq_hz.size(); ++i) {
            const double bm = notch.eval_bode_mag(frd.freq_hz[i]);
            f << frd.freq_hz[i] << "," << frd.mag_linear[i] << "," << frd.mag_db[i] << ","
              << bm << "," << twin::constants::mag_to_db(bm) << "\n";
        }
        const auto det = twin::ChirpAnalyzer::detect_notch_frequency(
            uniform.t,
            [&]() {
                std::vector<double> y(uniform.size());
                for (std::size_t i = 0; i < uniform.size(); ++i) {
                    y[i] = uniform.y[i](0);
                }
                return y;
            }(),
            chirp, 6.0);
        std::cout << "[Chirp Twin-T Notch] detected f0 = " << det.freq_hz
                  << " Hz (exact: " << notch.notch_freq_hz()
                  << " Hz), mag = " << det.mag_linear << "\n";
    }

    // 2. Quarter-Car RLC4 Chirp (0.75 -> 1.25 Hz over 800 s + analytical Bode 0.3 -> 10 Hz)
    {
        const twin::QuarterCarRLC4thOrder qc;
        const twin::LinearChirp chirp1({1.0, 0.75, 1.25, 800.0, 0.0});
        twin::SolverConfig cfg;
        cfg.abs_tol = 1.0e-6;
        cfg.rel_tol = 1.0e-4;
        cfg.max_step = 0.01;
        const twin::ODE23Solver solver(cfg);

        const auto adaptive = solver.integrate(
            qc, chirp1.as_input_function(), twin::Vec::Zero(4), 0.0, 800.0);
        const auto uniform = twin::ODE23Solver::sample_uniform(
            adaptive, 0.05, qc, chirp1.as_input_function());
        const auto frd = twin::ChirpAnalyzer::extract_frequency_response(uniform, chirp1, 4.0);

        std::ofstream f(out_dir / "chirp_quartercar_f1.csv");
        f << "freq_hz,chirp_mag,chirp_db,bode_mag,bode_db\n";
        for (std::size_t i = 0; i < frd.freq_hz.size(); ++i) {
            const double bm = qc.eval_bode_mag(frd.freq_hz[i]);
            f << frd.freq_hz[i] << "," << frd.mag_linear[i] << "," << frd.mag_db[i] << ","
              << bm << "," << twin::constants::mag_to_db(bm) << "\n";
        }

        std::ofstream fb(out_dir / "bode_quartercar.csv");
        fb << "freq_hz,bode_mag,bode_db\n";
        for (double fq = 0.3; fq <= 10.0; fq += 0.01) {
            const double bm = qc.eval_bode_mag(fq);
            fb << fq << "," << bm << "," << twin::constants::mag_to_db(bm) << "\n";
        }

        std::vector<double> u_s(uniform.size()), y_s(uniform.size());
        for (std::size_t i = 0; i < uniform.size(); ++i) {
            u_s[i] = uniform.u[i](0);
            y_s[i] = uniform.y[i](0);
        }
        const auto pk1 = twin::ChirpAnalyzer::detect_resonance_peak(
            uniform.t, u_s, y_s, chirp1, 0.80, 1.20, 4.0, 0.0088);
        std::cout << "[Chirp QuarterCar f1] detected f1 = " << pk1.freq_hz
                  << " Hz, peak = " << pk1.mag_db << " dB\n";
    }
}

void write_dc_motor_rls_csv(const fs::path& out_dir) {
    // Nonlinear time-varying DC motor scenario:
    //   - t in [0, 0.6 s], u_a = 6.0 V
    //   - Load torque step T_ld: 0 -> 0.1 N*m at t1 = 0.2 s
    //   - Thermal armature resistance drift R_a: 1.0 Ohm -> 1.35 Ohm at t2 = 0.4 s
    //   - Gaussian measurement noise on i_a and omega
    class TimeVaryingDCMotor final : public twin::IDynamicalPlant {
    public:
        [[nodiscard]] int state_dim() const override { return 2; }
        [[nodiscard]] int input_dim() const override { return 2; }
        [[nodiscard]] int output_dim() const override { return 2; }

        [[nodiscard]] static double true_ra(double t) noexcept {
            return (t >= 0.4) ? 1.35 : 1.0;
        }

        [[nodiscard]] twin::Vec rhs(double t, const twin::Vec& x, const twin::Vec& u) const override {
            const double ra = true_ra(t);
            twin::Vec dx(2);
            dx(0) = (-ra * x(0) - params_.ke_v_s_per_rad * x(1) + u(0)) / params_.l_h;
            dx(1) = (params_.kt_n_m_per_a * x(0) - params_.d_n_m_s * x(1) - u(1)) / params_.j_kg_m2;
            return dx;
        }

        [[nodiscard]] twin::Vec output(double /*t*/, const twin::Vec& x, const twin::Vec& /*u*/) const override {
            return x;
        }

        [[nodiscard]] const twin::DCMotorMIMO::Params& params() const noexcept { return params_; }

    private:
        twin::DCMotorMIMO::Params params_{};
    };

    const TimeVaryingDCMotor motor;
    const twin::InputFunction u_fn = [](double t) {
        twin::Vec u(2);
        u(0) = 6.0;
        u(1) = (t >= 0.2) ? 0.1 : 0.0;
        return u;
    };

    twin::SolverConfig cfg;
    cfg.abs_tol = 1.0e-7;
    cfg.rel_tol = 1.0e-5;
    cfg.max_step = 5.0e-4;

    const twin::ODE23Solver solver(cfg);
    const auto adaptive = solver.integrate(motor, u_fn, twin::Vec::Zero(2), 0.0, 0.6);
    const double dt = 5.0e-4;
    const auto uniform = twin::ODE23Solver::sample_uniform(adaptive, dt, motor, u_fn);

    std::mt19937 rng(42);
    std::normal_distribution<double> noise_i(0.0, 2.0e-3);
    std::normal_distribution<double> noise_w(0.0, 0.04);

    const double tau_f = 0.004;
    twin::StateVariableFilter svf_u(tau_f), svf_i(tau_f), svf_w(tau_f);

    twin::RLSConfig rls_cfg_tld;
    rls_cfg_tld.num_params = 1;
    rls_cfg_tld.forgetting_factor = 0.96;
    rls_cfg_tld.initial_cov_scale = 100.0;
    twin::RLSEstimator rls_tld(rls_cfg_tld);

    twin::RLSConfig rls_cfg_ra;
    rls_cfg_ra.num_params = 1;
    rls_cfg_ra.forgetting_factor = 0.97;
    rls_cfg_ra.initial_cov_scale = 100.0;
    twin::RLSEstimator rls_ra(rls_cfg_ra);
    rls_ra.reset(twin::Vec::Constant(1, 1.0));

    std::ofstream f(out_dir / "dc_motor_rls.csv");
    f << "t_s,u_a_v,t_ld_true_nm,r_a_true_ohm,i_a_clean_a,omega_clean_rad_s,"
         "i_a_noisy_a,omega_noisy_rad_s,t_ld_est_nm,r_a_est_ohm\n";

    const auto& mp = motor.params();
    twin::Vec phi_tld(1);
    twin::Vec phi_ra(1);

    for (std::size_t k = 0; k < uniform.size(); ++k) {
        const double t = uniform.t[k];
        const double u_a = uniform.u[k](0);
        const double t_ld_true = uniform.u[k](1);
        const double r_a_true = TimeVaryingDCMotor::true_ra(t);
        const double i_clean = uniform.y[k](0);
        const double w_clean = uniform.y[k](1);
        const double i_noisy = i_clean + noise_i(rng);
        const double w_noisy = w_clean + noise_w(rng);

        const double step_dt = (k == 0) ? 0.0 : dt;
        const auto uf = svf_u.step(u_a, step_dt);
        const auto i_f = svf_i.step(i_noisy, step_dt);
        const auto w_f = svf_w.step(w_noisy, step_dt);

        if (k > 0U) {
            const double y_tld = mp.kt_n_m_per_a * i_f.value - mp.d_n_m_s * w_f.value -
                                 mp.j_kg_m2 * w_f.derivative;
            phi_tld(0) = 1.0;
            static_cast<void>(rls_tld.update(phi_tld, y_tld));

            const double y_ra = uf.value - mp.ke_v_s_per_rad * w_f.value -
                                mp.l_h * i_f.derivative;
            phi_ra(0) = i_f.value;
            static_cast<void>(rls_ra.update(phi_ra, y_ra));
        }

        f << t << "," << u_a << "," << t_ld_true << "," << r_a_true << ","
          << i_clean << "," << w_clean << "," << i_noisy << "," << w_noisy << ","
          << rls_tld.theta()(0) << "," << rls_ra.theta()(0) << "\n";
    }

    std::cout << "[RLS DC Motor] final T_ld_est = " << rls_tld.theta()(0)
              << " N*m (true: 0.1), R_a_est = " << rls_ra.theta()(0)
              << " Ohm (true: 1.35)\n";
}

void write_coupled_tanks_csvs(const fs::path& out_dir) {
    const twin::CoupledTanksLinear tanks_lin;
    const twin::CoupledTanksNonlinear tanks_nl;
    const twin::InputFunction step_q = [](double /*t*/) { return twin::Vec::Constant(1, 1.0); };

    twin::SolverConfig cfg;
    cfg.abs_tol = 1.0e-7;
    cfg.rel_tol = 1.0e-5;
    cfg.max_step = 0.05;
    const twin::ODE23Solver solver(cfg);

    const auto adap_lin = solver.integrate(tanks_lin, step_q, twin::Vec::Zero(2), 0.0, 20.0);
    const auto adap_nl = solver.integrate(tanks_nl, step_q, twin::Vec::Zero(2), 0.0, 20.0);

    const auto unif_lin = twin::ODE23Solver::sample_uniform(adap_lin, 0.1, tanks_lin, step_q);
    const auto unif_nl = twin::ODE23Solver::sample_uniform(adap_nl, 0.1, tanks_nl, step_q);

    std::ofstream f_traj(out_dir / "coupled_tanks_trajectories.csv");
    f_traj << "t_h,h1_lin_m,h2_lin_m,q1_lin_m3h,q2_lin_m3h,h1_nl_m,h2_nl_m,q1_nl_m3h,q2_nl_m3h\n";

    const Eigen::Index n = static_cast<Eigen::Index>(unif_lin.size());
    twin::Vec q1_vec(n), h1_vec(n), q2_vec(n), h2_vec(n);

    for (Eigen::Index i = 0; i < n; ++i) {
        const std::size_t idx = static_cast<std::size_t>(i);
        h1_vec(i) = unif_lin.y[idx](0);
        h2_vec(i) = unif_lin.y[idx](1);
        q1_vec(i) = unif_lin.y[idx](2);
        q2_vec(i) = unif_lin.y[idx](3);

        f_traj << unif_lin.t[idx] << ","
               << unif_lin.y[idx](0) << "," << unif_lin.y[idx](1) << ","
               << unif_lin.y[idx](2) << "," << unif_lin.y[idx](3) << ","
               << unif_nl.y[idx](0) << "," << unif_nl.y[idx](1) << ","
               << unif_nl.y[idx](2) << "," << unif_nl.y[idx](3) << "\n";
    }

    const auto fit_h2 = twin::fit_polynomial_qr(q2_vec, h2_vec, 1);
    const auto fit_h1 = twin::fit_polynomial_qr(q1_vec, h1_vec, 3);
    const twin::Vec h2_pred = twin::evaluate_polynomial(fit_h2.coefficients, q2_vec);
    const twin::Vec h1_pred = twin::evaluate_polynomial(fit_h1.coefficients, q1_vec);

    std::ofstream f_reg(out_dir / "coupled_tanks_regression.csv");
    f_reg << "q1_m3h,h1_true_m,h1_pred_m,q2_m3h,h2_true_m,h2_pred_m\n";
    for (Eigen::Index i = 0; i < n; ++i) {
        f_reg << q1_vec(i) << "," << h1_vec(i) << "," << h1_pred(i) << ","
              << q2_vec(i) << "," << h2_vec(i) << "," << h2_pred(i) << "\n";
    }

    std::cout << std::fixed << std::setprecision(6)
              << "[Coupled Tanks SysID] h2(q2) deg-1 R2 = " << fit_h2.r2
              << ", MSE = " << fit_h2.mse
              << " | h1(q1) deg-3 R2 = " << fit_h1.r2
              << ", MSE = " << fit_h1.mse << "\n";
}

}  // namespace

int main(int argc, char* argv[]) {
    try {
        fs::path out_dir = "results";
        if (argc >= 2) {
            out_dir = fs::path(argv[1]);
        }
        fs::create_directories(out_dir);

        std::cout << "Running physics-digital-twin-sysid benchmark suite...\n"
                  << "Output directory: " << out_dir.string() << "\n";

        write_multitimescale_csv(out_dir);
        write_chirp_csvs(out_dir);
        write_dc_motor_rls_csv(out_dir);
        write_coupled_tanks_csvs(out_dir);

        std::cout << "Benchmark suite completed successfully.\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "Benchmark error: " << ex.what() << "\n";
        return 1;
    }
}
