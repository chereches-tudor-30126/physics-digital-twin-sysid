#include "twin/ode23_solver.hpp"
#include "twin/plants.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

TEST(PlantsTest, SeriesRLCHighPassMatchesExactStepAndHighPassBode) {
    const twin::SeriesRLCHighPass plant;
    const double v0 = 5.0;
    const twin::InputFunction step_u = [v0](double /*t*/) { return twin::Vec::Constant(1, v0); };

    twin::SolverConfig cfg;
    cfg.abs_tol = 1.0e-9;
    cfg.rel_tol = 1.0e-7;
    cfg.max_step = 2.0e-4;

    const twin::ODE23Solver solver(cfg);
    const auto traj = solver.integrate(plant, step_u, twin::Vec::Zero(2), 0.0, 4.0e-3);

    double max_err = 0.0;
    for (std::size_t k = 0; k < traj.size(); ++k) {
        max_err = std::max(max_err, std::abs(traj.y[k](0) - plant.exact_step_response(traj.t[k], v0)));
    }
    EXPECT_LT(max_err, 1.0e-5);
    EXPECT_NEAR(traj.y.front()(0), v0, 1.0e-12);  // Direct feedthrough D = 1 at t = 0+

    // High-pass Bode check: DC attenuated, f >> f0 approaches 0 dB
    EXPECT_LT(plant.eval_bode_mag(10.0), 1.0e-4);
    EXPECT_NEAR(plant.eval_bode_mag(1.0e6), 1.0, 1.0e-3);
}

TEST(PlantsTest, SallenKeyLowPassMatchesButterworthCutoffAndDamping) {
    const twin::SallenKeyLowPass plant;
    EXPECT_NEAR(plant.cutoff_freq_hz(), 2083.6887, 0.5);
    EXPECT_NEAR(plant.damping_ratio(), 0.70043, 1.0e-3);
    EXPECT_NEAR(plant.minus_3db_freq_hz(), 2103.3, 10.0);

    // DC gain = 0 dB, -3 dB at minus_3db_freq_hz, -40 dB/dec roll-off
    EXPECT_NEAR(plant.eval_bode_mag(1.0), 1.0, 1.0e-4);
    EXPECT_NEAR(plant.eval_bode_mag_db(plant.minus_3db_freq_hz()), -3.0103, 0.05);
    EXPECT_LT(plant.eval_bode_mag_db(20.0 * plant.cutoff_freq_hz()), -50.0);

    // Time-domain step response with nonzero initial state settles to 1.0 V
    const twin::ODE23Solver solver;
    const twin::InputFunction step_u = [](double /*t*/) { return twin::Vec::Constant(1, 1.0); };
    twin::Vec x0(2);
    x0 << -0.5, 0.4;
    const auto traj = solver.integrate(plant, step_u, x0, 0.0, 5.0e-3);
    EXPECT_NEAR(traj.y.back()(0), 1.0, 1.0e-4);
}

TEST(PlantsTest, TwinTNotchHasCorrectedA33AndMatches1061HzNotchAndGain) {
    const twin::TwinTNotchFilter plant_out;
    EXPECT_NEAR(plant_out.notch_freq_hz(), 1061.033, 0.5);
    EXPECT_NEAR(plant_out.gain(), 1.5, 1.0e-12);

    // Verify corrected A33 = -(1/C3)*(1/R1 + 1/R2) < 0 (previously had erroneous minus sign)
    const twin::Mat A = plant_out.state_matrix();
    const double expected_a33 =
        -(1.0 / plant_out.params().c3_f) *
        (1.0 / plant_out.params().r1_ohm + 1.0 / plant_out.params().r2_ohm);
    EXPECT_NEAR(A(2, 2), expected_a33, 1.0e-9);
    EXPECT_LT(A(2, 2), -1000.0);

    // Passband gain at DC and high frequency equals A = 1.5
    EXPECT_NEAR(plant_out.eval_bode_mag(1.0), 1.5, 1.0e-3);
    EXPECT_NEAR(plant_out.eval_bode_mag(1.0e5), 1.5, 1.0e-2);

    // With E12 R3 = 6.8 kOhm (vs ideal 7.5 kOhm), residual normalized amplitude at f0 is ~0.02-0.04
    const double min_mag = plant_out.eval_bode_mag(plant_out.notch_freq_hz());
    const double normalized_residual = min_mag / plant_out.gain();
    EXPECT_GT(normalized_residual, 0.005);
    EXPECT_LT(normalized_residual, 0.05);

    // Ideal R3 = 7.5 kOhm produces near-zero notch depth
    twin::TwinTNotchFilter::Params ideal_p = plant_out.params();
    ideal_p.r3_ohm = 7500.0;
    const twin::TwinTNotchFilter plant_ideal(ideal_p);
    EXPECT_LT(plant_ideal.eval_bode_mag(plant_ideal.notch_freq_hz()), 1.0e-6);

    // ActiveFeedback mode (Q-enhancement) must be stable for A = 1.5 < 2 and sharper at off-notch
    twin::TwinTNotchFilter::Params fb_p = plant_out.params();
    fb_p.gain_mode = twin::TwinTNotchFilter::GainMode::ActiveFeedback;
    const twin::TwinTNotchFilter plant_fb(fb_p);
    EXPECT_GT(plant_fb.eval_bode_mag(0.5 * plant_fb.notch_freq_hz()),
              plant_out.eval_bode_mag(0.5 * plant_out.notch_freq_hz()));

    // Unstable ActiveFeedback (A >= 2.0) must be rejected
    fb_p.r4_ohm = 10000.0;  // A = 2.0
    EXPECT_THROW(static_cast<void>(twin::TwinTNotchFilter(fb_p)), std::invalid_argument);
}

TEST(PlantsTest, QuarterCarRLC4ReproducesTwoDOFResonancesAndAttenuation) {
    const twin::QuarterCarRLC4thOrder plant;

    // Verify matrix structure matches corrected scalar equations
    const twin::Mat A = plant.state_matrix();
    const twin::Vec B = plant.input_matrix();
    const auto& ep = plant.electrical_params();
    EXPECT_DOUBLE_EQ(A(0, 1), -1.0 / ep.l1_h);
    EXPECT_DOUBLE_EQ(A(1, 0), 1.0 / ep.c1_f);
    EXPECT_DOUBLE_EQ(A(1, 2), -1.0 / ep.c1_f);
    EXPECT_DOUBLE_EQ(A(2, 1), 1.0 / ep.l2_h);
    EXPECT_DOUBLE_EQ(A(3, 2), 1.0 / ep.c2_f);
    EXPECT_DOUBLE_EQ(B(0), 1.0 / ep.l1_h);

    // Sweep Bode around f1 ~ 0.99 Hz and f2 ~ 6.28 Hz
    double peak1_freq = 0.0;
    double peak1_db = -1000.0;
    for (double f = 0.5; f <= 2.0; f += 0.002) {
        const double db = plant.eval_bode_mag_db(f);
        if (db > peak1_db) {
            peak1_db = db;
            peak1_freq = f;
        }
    }

    double peak2_freq = 0.0;
    double peak2_mag = 0.0;
    for (double f = 4.5; f <= 10.0; f += 0.01) {
        const double mag = plant.eval_bode_mag(f);
        if (mag > peak2_mag) {
            peak2_mag = mag;
            peak2_freq = f;
        }
    }

    EXPECT_NEAR(peak1_freq, 0.99, 0.02);
    EXPECT_NEAR(peak1_db, 35.1, 0.7);
    EXPECT_NEAR(peak2_freq, 6.28, 0.15);
    EXPECT_NEAR(peak2_mag, 0.14, 0.02);
    // Confirm peak2 is a true local resonance above the ~4.5 Hz inter-modal valley
    EXPECT_GT(peak2_mag, plant.eval_bode_mag(4.5));
}

TEST(PlantsTest, DCMotorMIMOMatchesSteadyStateNoLoadLoadAndStepTorque) {
    const twin::DCMotorMIMO motor;
    const double u_a = 6.0;

    // Analytical steady states (Tema5.pdf corrected precision)
    const twin::Vec ss_noload = motor.steady_state(u_a, 0.0);
    EXPECT_NEAR(ss_noload(0), 0.09190, 1.0e-4);
    EXPECT_NEAR(ss_noload(1), 19.69365, 1.0e-4);

    const twin::Vec ss_loaded = motor.steady_state(u_a, 0.1);
    EXPECT_NEAR(ss_loaded(0), 0.42013, 1.0e-4);
    EXPECT_NEAR(ss_loaded(1), 18.59956, 1.0e-4);

    // Dynamic simulation: step load torque 0 -> 0.1 N*m at t1 = 0.2 s
    const twin::InputFunction u_fn = [u_a](double t) {
        twin::Vec u(2);
        u(0) = u_a;
        u(1) = (t >= 0.2) ? 0.1 : 0.0;
        return u;
    };

    twin::SolverConfig cfg;
    cfg.abs_tol = 1.0e-7;
    cfg.rel_tol = 1.0e-5;
    cfg.max_step = 5.0e-3;

    const twin::ODE23Solver solver(cfg);
    const auto traj = solver.integrate(motor, u_fn, twin::Vec::Zero(2), 0.0, 0.4);

    // Find state just before t1 = 0.2 s (must match no-load steady state)
    std::size_t idx_pre = 0;
    for (std::size_t k = 0; k < traj.size(); ++k) {
        if (traj.t[k] <= 0.199) {
            idx_pre = k;
        }
    }
    EXPECT_NEAR(traj.y[idx_pre](0), 0.09190, 1.0e-3);
    EXPECT_NEAR(traj.y[idx_pre](1), 19.69365, 1.0e-3);

    // Final state at t = 0.4 s must match loaded steady state
    EXPECT_NEAR(traj.y.back()(0), 0.42013, 1.0e-3);
    EXPECT_NEAR(traj.y.back()(1), 18.59956, 1.0e-3);
}

TEST(PlantsTest, CoupledTanksLinearAndNonlinearMatchSteadyStateAndOrdering) {
    const twin::CoupledTanksLinear linear_tanks;
    const twin::CoupledTanksNonlinear nonlinear_tanks;
    const twin::InputFunction step_q = [](double /*t*/) { return twin::Vec::Constant(1, 1.0); };

    twin::SolverConfig cfg;
    cfg.abs_tol = 1.0e-7;
    cfg.rel_tol = 1.0e-5;
    cfg.max_step = 0.05;

    const twin::ODE23Solver solver(cfg);
    const auto traj_lin = solver.integrate(linear_tanks, step_q, twin::Vec::Zero(2), 0.0, 25.0);
    const auto traj_nl = solver.integrate(nonlinear_tanks, step_q, twin::Vec::Zero(2), 0.0, 50.0);

    const twin::Vec ss_lin = linear_tanks.steady_state(1.0);
    EXPECT_NEAR(ss_lin(0), 2.0, 1.0e-12);
    EXPECT_NEAR(ss_lin(1), 1.0, 1.0e-12);
    EXPECT_NEAR(traj_lin.y.back()(0), 2.0, 1.0e-3);
    EXPECT_NEAR(traj_lin.y.back()(1), 1.0, 1.0e-3);
    EXPECT_NEAR(traj_lin.y.back()(2), 1.0, 1.0e-3);
    EXPECT_NEAR(traj_lin.y.back()(3), 1.0, 1.0e-3);

    // In linearized interacting tanks, h2 = R2 * q2 identically at every sample
    for (std::size_t k = 0; k < traj_lin.size(); ++k) {
        EXPECT_NEAR(traj_lin.y[k](1), linear_tanks.params().r2_h_per_m2 * traj_lin.y[k](3), 1.0e-12);
    }

    // Nonlinear Torricelli steady state for q_in = 1, k1 = k2 = 1 is also h1 = 2, h2 = 1
    const twin::Vec ss_nl = nonlinear_tanks.steady_state(1.0);
    EXPECT_NEAR(ss_nl(0), 2.0, 1.0e-12);
    EXPECT_NEAR(ss_nl(1), 1.0, 1.0e-12);
    EXPECT_NEAR(traj_nl.y.back()(0), 2.0, 1.0e-3);
    EXPECT_NEAR(traj_nl.y.back()(1), 1.0, 1.0e-3);
}

}  // namespace
