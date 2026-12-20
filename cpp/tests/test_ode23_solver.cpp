#include "twin/ode23_solver.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>
#include <vector>

namespace {

// Series RLC high-pass filter (tema1.pdf) with direct feedthrough D = 1:
//   x = [i_L, v_C]^T,  y = v_L = u - R*i_L - v_C.
class SeriesRLCHighPassBenchmark final : public twin::IDynamicalPlant {
public:
    SeriesRLCHighPassBenchmark(double r_ohm, double l_h, double c_f)
        : r_(r_ohm), l_(l_h), c_(c_f) {}

    [[nodiscard]] int state_dim() const override { return 2; }
    [[nodiscard]] int input_dim() const override { return 1; }
    [[nodiscard]] int output_dim() const override { return 1; }

    [[nodiscard]] twin::Vec rhs(double /*t*/, const twin::Vec& x, const twin::Vec& u) const override {
        twin::Vec dx(2);
        dx(0) = (-r_ * x(0) - x(1) + u(0)) / l_;
        dx(1) = x(0) / c_;
        return dx;
    }

    [[nodiscard]] twin::Vec output(double /*t*/, const twin::Vec& x, const twin::Vec& u) const override {
        twin::Vec y(1);
        y(0) = u(0) - r_ * x(0) - x(1);
        return y;
    }

    // Exact analytical step response for u(t) = V0 * 1(t), x(0) = [0, 0]^T (underdamped).
    [[nodiscard]] double exact_step_output(double t, double v0) const {
        const double alpha = r_ / (2.0 * l_);
        const double omega0_sq = 1.0 / (l_ * c_);
        const double omega_d = std::sqrt(omega0_sq - alpha * alpha);
        return v0 * std::exp(-alpha * t) *
               (std::cos(omega_d * t) - (alpha / omega_d) * std::sin(omega_d * t));
    }

    [[nodiscard]] double exact_step_current(double t, double v0) const {
        const double alpha = r_ / (2.0 * l_);
        const double omega0_sq = 1.0 / (l_ * c_);
        const double omega_d = std::sqrt(omega0_sq - alpha * alpha);
        return (v0 / (l_ * omega_d)) * std::exp(-alpha * t) * std::sin(omega_d * t);
    }

private:
    double r_;
    double l_;
    double c_;
};

// Damped harmonic oscillator / 2nd-order system for testing nonzero initial conditions x(0) != 0.
class DampedOscillatorPlant final : public twin::IDynamicalPlant {
public:
    DampedOscillatorPlant(double omega0, double zeta)
        : omega0_(omega0), zeta_(zeta) {}

    [[nodiscard]] int state_dim() const override { return 2; }
    [[nodiscard]] int input_dim() const override { return 1; }
    [[nodiscard]] int output_dim() const override { return 1; }

    [[nodiscard]] twin::Vec rhs(double /*t*/, const twin::Vec& x, const twin::Vec& u) const override {
        twin::Vec dx(2);
        dx(0) = x(1);
        dx(1) = -omega0_ * omega0_ * x(0) - 2.0 * zeta_ * omega0_ * x(1) + omega0_ * omega0_ * u(0);
        return dx;
    }

    [[nodiscard]] twin::Vec output(double /*t*/, const twin::Vec& x, const twin::Vec& /*u*/) const override {
        twin::Vec y(1);
        y(0) = x(0);
        return y;
    }

    // Exact free response for u = 0, x(0) = [x0, v0]^T (underdamped zeta < 1).
    [[nodiscard]] double exact_free_position(double t, double x0, double v0) const {
        const double alpha = zeta_ * omega0_;
        const double omega_d = omega0_ * std::sqrt(1.0 - zeta_ * zeta_);
        const double c1 = x0;
        const double c2 = (v0 + alpha * x0) / omega_d;
        return std::exp(-alpha * t) * (c1 * std::cos(omega_d * t) + c2 * std::sin(omega_d * t));
    }

private:
    double omega0_;
    double zeta_;
};

// Fast-to-slow multi-timescale system:
//   x0: fast damped pulse (tau = 0.002 s, active near t = 0)
//   x1: slow drift (tau = 2.0 s)
class MultiTimescaleTestPlant final : public twin::IDynamicalPlant {
public:
    [[nodiscard]] int state_dim() const override { return 2; }
    [[nodiscard]] int input_dim() const override { return 1; }
    [[nodiscard]] int output_dim() const override { return 2; }

    [[nodiscard]] twin::Vec rhs(double /*t*/, const twin::Vec& x, const twin::Vec& u) const override {
        twin::Vec dx(2);
        dx(0) = -500.0 * x(0) + 500.0 * u(0);
        dx(1) = -0.5 * x(1) + 0.5 * u(0);
        return dx;
    }

    [[nodiscard]] twin::Vec output(double /*t*/, const twin::Vec& x, const twin::Vec& /*u*/) const override {
        return x;
    }
};

TEST(ODE23SolverTest, MatchesAnalyticalRLCHighPassStepResponseAndFSALInvariant) {
    // R = 20 Ohm, L = 10 mH, C = 1 uF => f0 ~ 1.5915 kHz, underdamped
    const SeriesRLCHighPassBenchmark plant(20.0, 10.0e-3, 1.0e-6);
    const double v0 = 5.0;
    const twin::InputFunction step_u = [v0](double /*t*/) { return twin::Vec::Constant(1, v0); };

    twin::SolverConfig cfg;
    cfg.abs_tol = 1.0e-9;
    cfg.rel_tol = 1.0e-7;
    cfg.max_step = 5.0e-4;

    const twin::ODE23Solver solver(cfg);
    const twin::Vec x0 = twin::Vec::Zero(2);
    const auto traj = solver.integrate(plant, step_u, x0, 0.0, 5.0e-3);

    ASSERT_FALSE(traj.empty());
    EXPECT_DOUBLE_EQ(traj.t.front(), 0.0);
    EXPECT_DOUBLE_EQ(traj.t.back(), 5.0e-3);

    // Verify exact FSAL evaluation count: 1 initial + 3 per attempted step
    EXPECT_EQ(traj.stats.rhs_evals, 1U + 3U * traj.stats.total_steps());

    double max_err_y = 0.0;
    double max_err_i = 0.0;
    for (std::size_t k = 0; k < traj.size(); ++k) {
        const double t = traj.t[k];
        max_err_y = std::max(max_err_y, std::abs(traj.y[k](0) - plant.exact_step_output(t, v0)));
        max_err_i = std::max(max_err_i, std::abs(traj.x[k](0) - plant.exact_step_current(t, v0)));
    }

    EXPECT_LT(max_err_y, 1.0e-5);
    EXPECT_LT(max_err_i, 1.0e-5);
}

TEST(ODE23SolverTest, ExhibitsThirdOrderGlobalConvergenceWhenTighteningTolerances) {
    // Fixed-step RK2(3) check via min_step == max_step == h gives true O(h^3) global convergence.
    const SeriesRLCHighPassBenchmark plant(10.0, 10.0e-3, 1.0e-6);
    const double v0 = 1.0;
    const twin::InputFunction step_u = [v0](double /*t*/) { return twin::Vec::Constant(1, v0); };
    const twin::Vec x0 = twin::Vec::Zero(2);
    const double t_end = 1.0e-3;
    const double exact_y_end = plant.exact_step_output(t_end, v0);

    auto run_fixed_h = [&](double h) {
        twin::SolverConfig cfg;
        cfg.abs_tol = 1.0;  // Disable rejection so RK3 advances at exact fixed step h
        cfg.rel_tol = 1.0;
        cfg.initial_step = h;
        cfg.min_step = h;
        cfg.max_step = h;
        const twin::ODE23Solver solver(cfg);
        const auto traj = solver.integrate(plant, step_u, x0, 0.0, t_end);
        return std::abs(traj.y.back()(0) - exact_y_end);
    };

    const double err_h1 = run_fixed_h(2.0e-5);
    const double err_h2 = run_fixed_h(1.0e-5);
    const double observed_order = std::log2(err_h1 / err_h2);

    EXPECT_GT(observed_order, 2.85);
    EXPECT_LT(observed_order, 3.25);
}

TEST(ODE23SolverTest, SupportsNonzeroInitialConditionsAndFreeDecay) {
    const double omega0 = twin::constants::hz_to_rad_s(10.0);
    const double zeta = 0.25;
    const DampedOscillatorPlant plant(omega0, zeta);
    const twin::InputFunction zero_u = [](double /*t*/) { return twin::Vec::Zero(1); };

    twin::Vec x0(2);
    x0 << 1.5, -12.0;  // Nonzero position and velocity

    twin::SolverConfig cfg;
    cfg.abs_tol = 1.0e-8;
    cfg.rel_tol = 1.0e-6;
    cfg.max_step = 5.0e-3;

    const twin::ODE23Solver solver(cfg);
    const auto traj = solver.integrate(plant, zero_u, x0, 0.0, 0.5);

    double max_err = 0.0;
    for (std::size_t k = 0; k < traj.size(); ++k) {
        const double exact = plant.exact_free_position(traj.t[k], x0(0), x0(1));
        max_err = std::max(max_err, std::abs(traj.y[k](0) - exact));
    }
    EXPECT_LT(max_err, 1.0e-5);
}

TEST(ODE23SolverTest, RejectsOversizedInitialStepsAutomatically) {
    const SeriesRLCHighPassBenchmark plant(20.0, 10.0e-3, 1.0e-6);
    const twin::InputFunction step_u = [](double /*t*/) { return twin::Vec::Constant(1, 5.0); };

    twin::SolverConfig cfg;
    cfg.abs_tol = 1.0e-7;
    cfg.rel_tol = 1.0e-5;
    cfg.initial_step = 1.0e-3;  // Deliberately oversized for 1.6 kHz RLC
    cfg.max_step = 1.0e-3;

    const twin::ODE23Solver solver(cfg);
    const auto traj = solver.integrate(plant, step_u, twin::Vec::Zero(2), 0.0, 2.0e-3);

    EXPECT_GT(traj.stats.rejected_steps, 0U);
    EXPECT_GT(traj.stats.accepted_steps, 0U);
    EXPECT_EQ(traj.stats.rhs_evals, 1U + 3U * traj.stats.total_steps());
}

TEST(ODE23SolverTest, CubicHermiteUniformSamplingPreservesHighAccuracy) {
    const SeriesRLCHighPassBenchmark plant(20.0, 10.0e-3, 1.0e-6);
    const double v0 = 3.3;
    const twin::InputFunction step_u = [v0](double /*t*/) { return twin::Vec::Constant(1, v0); };

    twin::SolverConfig cfg;
    cfg.abs_tol = 1.0e-9;
    cfg.rel_tol = 1.0e-7;
    cfg.max_step = 2.0e-4;

    const twin::ODE23Solver solver(cfg);
    const auto adaptive_traj = solver.integrate(plant, step_u, twin::Vec::Zero(2), 0.0, 2.0e-3);

    const double dt_uniform = 1.0e-5;
    const auto uniform_traj =
        twin::ODE23Solver::sample_uniform(adaptive_traj, dt_uniform, plant, step_u);

    ASSERT_EQ(uniform_traj.size(), 201U);
    EXPECT_NEAR(uniform_traj.t.back(), 2.0e-3, 1.0e-12);

    double max_err_y = 0.0;
    for (std::size_t k = 0; k < uniform_traj.size(); ++k) {
        const double exact = plant.exact_step_output(uniform_traj.t[k], v0);
        max_err_y = std::max(max_err_y, std::abs(uniform_traj.y[k](0) - exact));
    }
    EXPECT_LT(max_err_y, 1.0e-5);

    // Also validate the plant-free overload
    const auto uniform_basic = twin::ODE23Solver::sample_uniform(adaptive_traj, dt_uniform);
    EXPECT_EQ(uniform_basic.size(), 201U);
}

TEST(ODE23SolverTest, AdaptiveODE23OutperformsFixedRK4OnMultiTimescaleSystem) {
    // Plant with tau = 1.0 s driven by a fast 2 ms transient input u(t) = exp(-t/0.002) + 0.2
    // over a 10 s horizon (requires fine steps near t = 0, coarse steps on [0.05, 10.0]).
    class SlowPlant final : public twin::IDynamicalPlant {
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

    const SlowPlant plant;
    const double tau_u = 0.002;
    const twin::InputFunction multi_u = [tau_u](double t) {
        return twin::Vec::Constant(1, std::exp(-t / tau_u) + 0.2);
    };
    auto exact_x = [tau_u](double t) {
        const double coeff = 1.0 / (1.0 - 1.0 / tau_u);
        return coeff * (std::exp(-t / tau_u) - std::exp(-t)) + 0.2 * (1.0 - std::exp(-t));
    };

    const twin::Vec x0 = twin::Vec::Zero(1);
    const double t_end = 10.0;

    twin::SolverConfig cfg;
    cfg.abs_tol = 1.0e-7;
    cfg.rel_tol = 1.0e-5;
    cfg.initial_step = 1.0e-4;
    cfg.max_step = 0.5;

    const twin::ODE23Solver ode23(cfg);
    const auto traj_ode23 = ode23.integrate(plant, multi_u, x0, 0.0, t_end);

    // Fixed-step RK4 sized to resolve the 2 ms input transient over the entire 10 s span
    const auto traj_rk4 = twin::RK4Solver::integrate(plant, multi_u, x0, 0.0, t_end, 5.0e-4);

    double max_err_ode23 = 0.0;
    for (std::size_t k = 0; k < traj_ode23.size(); ++k) {
        max_err_ode23 = std::max(max_err_ode23, std::abs(traj_ode23.x[k](0) - exact_x(traj_ode23.t[k])));
    }
    EXPECT_LT(max_err_ode23, 1.0e-5);
    EXPECT_NEAR(traj_rk4.x.back()(0), exact_x(t_end), 1.0e-5);

    // Adaptive ODE23 achieves target accuracy with > 100x fewer RHS evaluations than fixed RK4.
    EXPECT_LT(traj_ode23.stats.rhs_evals * 100U, traj_rk4.stats.rhs_evals);
}

TEST(ODE23SolverTest, ValidatesConfigurationAndCallArguments) {
    twin::SolverConfig bad_cfg;
    bad_cfg.abs_tol = -1.0;
    EXPECT_THROW((void)twin::ODE23Solver(bad_cfg), std::invalid_argument);

    const twin::ODE23Solver solver;
    const MultiTimescaleTestPlant plant;
    const twin::InputFunction u_fn = [](double /*t*/) { return twin::Vec::Constant(1, 1.0); };

    EXPECT_THROW((void)solver.integrate(plant, u_fn, twin::Vec::Zero(1), 0.0, 1.0),
                 std::invalid_argument);
    EXPECT_THROW((void)solver.integrate(plant, u_fn, twin::Vec::Zero(2), 2.0, 1.0),
                 std::invalid_argument);

    // Zero-duration integration returns initial state cleanly
    const auto traj_zero = solver.integrate(plant, u_fn, twin::Vec::Constant(2, 0.5), 1.0, 1.0);
    EXPECT_EQ(traj_zero.size(), 1U);
    EXPECT_EQ(traj_zero.stats.rhs_evals, 1U);
}

}  // namespace
