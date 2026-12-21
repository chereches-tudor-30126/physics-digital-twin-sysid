#include "twin/ode23_solver.hpp"
#include "twin/plants.hpp"
#include "twin/sysid.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

TEST(SysIDTest, CoupledTanksPolynomialRegressionMatchesQRAndNormalEquations) {
    const twin::CoupledTanksLinear tanks;
    const twin::InputFunction step_q = [](double /*t*/) { return twin::Vec::Constant(1, 1.0); };

    twin::SolverConfig cfg;
    cfg.abs_tol = 1.0e-7;
    cfg.rel_tol = 1.0e-5;
    cfg.max_step = 0.05;

    const twin::ODE23Solver solver(cfg);
    const auto adaptive = solver.integrate(tanks, step_q, twin::Vec::Zero(2), 0.0, 20.0);
    const auto uniform = twin::ODE23Solver::sample_uniform(adaptive, 0.1, tanks, step_q);

    const Eigen::Index n = static_cast<Eigen::Index>(uniform.size());
    twin::Vec q1(n), h1(n), q2(n), h2(n);
    for (Eigen::Index i = 0; i < n; ++i) {
        const std::size_t idx = static_cast<std::size_t>(i);
        h1(i) = uniform.y[idx](0);
        h2(i) = uniform.y[idx](1);
        q1(i) = uniform.y[idx](2);
        q2(i) = uniform.y[idx](3);
    }

    // h2(q2): exact linear law h2 = R2 * q2 => R^2 = 1.000000
    const auto qr_h2 = twin::fit_polynomial_qr(q2, h2, 1);
    const auto ne_h2 = twin::fit_polynomial_normal_eq(q2, h2, 1);
    EXPECT_NEAR(qr_h2.r2, 1.0, 1.0e-6);
    EXPECT_LT(qr_h2.mse, 1.0e-12);
    EXPECT_NEAR(qr_h2.coefficients(0), 0.0, 1.0e-6);
    EXPECT_NEAR(qr_h2.coefficients(1), 1.0, 1.0e-6);
    EXPECT_NEAR((qr_h2.coefficients - ne_h2.coefficients).norm(), 0.0, 1.0e-4);

    // h1(q1): smooth nonlinear curve across transient => R^2 > 0.9995, MSE < 2e-4
    const auto qr_h1 = twin::fit_polynomial_qr(q1, h1, 3);
    const auto ne_h1 = twin::fit_polynomial_normal_eq(q1, h1, 3);
    EXPECT_GT(qr_h1.r2, 0.9995);
    EXPECT_LT(qr_h1.mse, 2.0e-4);
    EXPECT_LT((qr_h1.coefficients - ne_h1.coefficients).norm(), 1.0e-4);
    EXPECT_TRUE(std::isfinite(qr_h1.condition_number));
    EXPECT_GT(qr_h1.condition_number, 1.0);
}

TEST(SysIDTest, QRRemainsMoreAccurateThanNormalEquationsOnIllConditionedData) {
    // High-order polynomial shifted near x = 10.0 yields large kappa(X)
    const int n = 80;
    twin::Vec x(n), y(n);
    for (int i = 0; i < n; ++i) {
        const double xi = 10.0 + 0.01 * static_cast<double>(i);
        x(i) = xi;
        y(i) = 1.0 - 2.0 * xi + 0.5 * xi * xi - 0.01 * xi * xi * xi;
    }

    const auto qr = twin::fit_polynomial_qr(x, y, 5);
    const auto ne = twin::fit_polynomial_normal_eq(x, y, 5);
    EXPECT_GT(qr.condition_number, 1.0e5);
    EXPECT_LT(qr.mse, 1.0e-12);
    EXPECT_LE(qr.mse, ne.mse + 1.0e-12);
}

TEST(SysIDTest, RLSOnlineTracksStepLoadTorqueAndResistanceDriftUnderNoise) {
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

    std::mt19937 rng(12345);
    std::normal_distribution<double> noise_i(0.0, 2.0e-3);
    std::normal_distribution<double> noise_w(0.0, 0.04);

    const double tau_f = 0.004;
    twin::StateVariableFilter svf_u(tau_f), svf_i(tau_f), svf_w(tau_f);

    twin::RLSConfig cfg_tld;
    cfg_tld.num_params = 1;
    cfg_tld.forgetting_factor = 0.96;
    cfg_tld.initial_cov_scale = 100.0;
    twin::RLSEstimator rls_tld(cfg_tld);

    twin::RLSConfig cfg_ra;
    cfg_ra.num_params = 1;
    cfg_ra.forgetting_factor = 0.97;
    cfg_ra.initial_cov_scale = 100.0;
    twin::RLSEstimator rls_ra(cfg_ra);
    rls_ra.reset(twin::Vec::Constant(1, 1.0));

    const auto& mp = motor.params();
    twin::Vec phi_tld(1), phi_ra(1);

    double est_tld_pre_step = 0.0;
    double est_tld_post_step = 0.0;
    double est_ra_pre_drift = 0.0;
    double est_ra_post_drift = 0.0;

    for (std::size_t k = 0; k < uniform.size(); ++k) {
        const double t = uniform.t[k];
        const double u_a = uniform.u[k](0);
        const double i_noisy = uniform.y[k](0) + noise_i(rng);
        const double w_noisy = uniform.y[k](1) + noise_w(rng);

        const double step_dt = (k == 0U) ? 0.0 : dt;
        const auto uf = svf_u.step(u_a, step_dt);
        const auto i_f = svf_i.step(i_noisy, step_dt);
        const auto w_f = svf_w.step(w_noisy, step_dt);

        if (k > 0U) {
            const double y_tld = mp.kt_n_m_per_a * i_f.value - mp.d_n_m_s * w_f.value -
                                 mp.j_kg_m2 * w_f.derivative;
            phi_tld(0) = 1.0;
            rls_tld.update(phi_tld, y_tld);

            const double y_ra = uf.value - mp.ke_v_s_per_rad * w_f.value -
                                mp.l_h * i_f.derivative;
            phi_ra(0) = i_f.value;
            rls_ra.update(phi_ra, y_ra);
        }

        if (std::abs(t - 0.19) < 0.5 * dt) {
            est_tld_pre_step = rls_tld.theta()(0);
        }
        if (std::abs(t - 0.35) < 0.5 * dt) {
            est_tld_post_step = rls_tld.theta()(0);
            est_ra_pre_drift = rls_ra.theta()(0);
        }
        if (k + 1U == uniform.size()) {
            est_ra_post_drift = rls_ra.theta()(0);
        }
    }

    // Load torque: 0 -> 0.1 N*m at t1 = 0.2 s (< 5% relative error on 0.1 N*m)
    EXPECT_NEAR(est_tld_pre_step, 0.0, 0.005);
    EXPECT_NEAR(est_tld_post_step, 0.1, 0.005);

    // Resistance drift: 1.0 -> 1.35 Ohm at t2 = 0.4 s (< 5% relative error)
    EXPECT_NEAR(est_ra_pre_drift, 1.0, 0.05);
    EXPECT_NEAR(est_ra_post_drift, 1.35, 0.05 * 1.35);
}

TEST(SysIDTest, RLSAntiWindupCapsCovarianceAndPreservesSymmetry) {
    twin::RLSConfig cfg;
    cfg.num_params = 2;
    cfg.forgetting_factor = 0.95;
    cfg.initial_cov_scale = 50.0;
    cfg.max_cov_trace = 120.0;
    cfg.min_excitation = 1.0e-8;

    twin::RLSEstimator rls(cfg);
    const twin::Vec rank1_phi = (twin::Vec(2) << 1.0, 0.0).finished();

    // Unexcited second direction causes P(1,1) to grow by 1/lambda each step until trace cap engages
    for (int k = 0; k < 100; ++k) {
        rls.update(rank1_phi, 2.0);
    }

    const twin::Mat& P = rls.covariance();
    EXPECT_LE(P.trace(), cfg.max_cov_trace + 1.0e-9);
    EXPECT_NEAR((P - P.transpose()).norm(), 0.0, 1.0e-12);
    EXPECT_NEAR(rls.theta()(0), 2.0, 1.0e-3);

    // Zero excitation skips covariance blowup cleanly
    const twin::Vec zero_phi = twin::Vec::Zero(2);
    const double trace_before = P.trace();
    rls.update(zero_phi, 0.0);
    EXPECT_DOUBLE_EQ(rls.covariance().trace(), trace_before);
}

TEST(SysIDTest, ValidatesErrorHandlingOnBadInputs) {
    EXPECT_THROW(static_cast<void>(twin::fit_polynomial_qr(twin::Vec::Zero(2), twin::Vec::Zero(3), 1)),
                 std::invalid_argument);
    EXPECT_THROW(static_cast<void>(twin::fit_polynomial_qr(twin::Vec::Zero(2), twin::Vec::Zero(2), 2)),
                 std::invalid_argument);

    twin::RLSConfig bad_cfg;
    bad_cfg.forgetting_factor = 1.2;
    EXPECT_THROW(static_cast<void>(twin::RLSEstimator(bad_cfg)), std::invalid_argument);
}

}  // namespace
