#pragma once

/**
 * @file types.hpp
 * @brief Core linear algebra aliases, physical constants, solver structures,
 *        and the unified nonlinear dynamical plant interface.
 *
 * All physical quantities use strict SI units unless explicitly stated:
 * time [s], frequency [Hz], angular frequency [rad/s], resistance [Ohm],
 * inductance [H], capacitance [F], torque [N*m], inertia [kg*m^2].
 */

#include <cmath>
#include <cstddef>
#include <functional>
#include <numbers>
#include <string>
#include <vector>

#include <Eigen/Dense>

namespace twin {

/// Dynamic column vector type for state, input, output, and parameter vectors.
using Vec = Eigen::VectorXd;

/// Dynamic dense matrix type for system matrices, Jacobians, and covariances.
using Mat = Eigen::MatrixXd;

/// Time-varying exogenous input callback: u(t) -> R^{input_dim}.
using InputFunction = std::function<Vec(double)>;

namespace constants {

/// Mathematical constant pi.
inline constexpr double pi = std::numbers::pi;

/// Mathematical constant 2*pi.
inline constexpr double two_pi = 2.0 * std::numbers::pi;

/// Standard gravitational acceleration [m/s^2].
inline constexpr double gravity = 9.80665;

/// Minimum positive floor for logarithmic dB conversions.
inline constexpr double db_floor = 1.0e-15;

/**
 * @brief Convert cyclic frequency [Hz] to angular frequency [rad/s].
 */
[[nodiscard]] inline constexpr double hz_to_rad_s(double freq_hz) noexcept {
    return two_pi * freq_hz;
}

/**
 * @brief Convert angular frequency [rad/s] to cyclic frequency [Hz].
 */
[[nodiscard]] inline constexpr double rad_s_to_hz(double omega_rad_s) noexcept {
    return omega_rad_s / two_pi;
}

/**
 * @brief Convert linear amplitude ratio to decibels (20 * log10(|mag|)).
 */
[[nodiscard]] inline double mag_to_db(double mag) noexcept {
    const double clamped = std::max(std::abs(mag), db_floor);
    return 20.0 * std::log10(clamped);
}

/**
 * @brief Convert decibels to linear amplitude ratio (10^(db / 20)).
 */
[[nodiscard]] inline double db_to_mag(double db) noexcept {
    return std::pow(10.0, db / 20.0);
}

}  // namespace constants

/**
 * @brief Abstract continuous-time dynamical plant interface.
 *
 * Represents a general nonlinear state-space system:
 *   dx/dt = f(t, x, u)
 *   y     = g(t, x, u)
 *
 * Implementations must remain stateless with respect to integration time so
 * adaptive ODE solvers can safely reject steps and re-evaluate RHS at any (t, x, u).
 */
class IDynamicalPlant {
public:
    virtual ~IDynamicalPlant() = default;

    /// Number of state variables n = dim(x).
    [[nodiscard]] virtual int state_dim() const = 0;

    /// Number of input channels m = dim(u).
    [[nodiscard]] virtual int input_dim() const = 0;

    /// Number of output channels p = dim(y).
    [[nodiscard]] virtual int output_dim() const = 0;

    /**
     * @brief Evaluate state derivative dx/dt = f(t, x, u).
     * @param t Current simulation time [s].
     * @param x State vector of size state_dim().
     * @param u Input vector of size input_dim().
     * @return State derivative vector of size state_dim().
     */
    [[nodiscard]] virtual Vec rhs(double t, const Vec& x, const Vec& u) const = 0;

    /**
     * @brief Evaluate system output y = g(t, x, u).
     * @param t Current simulation time [s].
     * @param x State vector of size state_dim().
     * @param u Input vector of size input_dim().
     * @return Output vector of size output_dim().
     */
    [[nodiscard]] virtual Vec output(double t, const Vec& x, const Vec& u) const = 0;

    /// Human-readable plant identifier for diagnostics and benchmarks.
    [[nodiscard]] virtual std::string name() const { return "IDynamicalPlant"; }
};

/**
 * @brief Configuration parameters for adaptive Runge-Kutta ODE integration.
 */
struct SolverConfig {
    /// Absolute error tolerance per state component.
    double abs_tol{1.0e-6};

    /// Relative error tolerance on scaled state norms.
    double rel_tol{1.0e-4};

    /// Initial step size [s]; <= 0 triggers automatic step-size estimation.
    double initial_step{0.0};

    /// Minimum allowed integration step size [s].
    double min_step{1.0e-12};

    /// Maximum allowed integration step size [s].
    double max_step{0.1};

    /// Step-size controller safety factor in (0, 1).
    double safety_factor{0.9};

    /// Lower bound on step-size shrink factor per step.
    double min_scale{0.2};

    /// Upper bound on step-size growth factor per step.
    double max_scale{5.0};

    /// Maximum total step attempts before aborting integration.
    std::size_t max_steps{1000000};

    /**
     * @brief Validate numerical bounds on tolerances and step-size controls.
     */
    [[nodiscard]] bool is_valid() const noexcept {
        return abs_tol > 0.0 &&
               rel_tol > 0.0 &&
               initial_step >= 0.0 &&
               min_step > 0.0 &&
               max_step >= min_step &&
               safety_factor > 0.0 &&
               safety_factor < 1.0 &&
               min_scale > 0.0 &&
               min_scale < 1.0 &&
               max_scale >= 1.0 &&
               max_steps > 0;
    }
};

/**
 * @brief Telemetry collected during an adaptive ODE solver run.
 */
struct SolverStats {
    std::size_t accepted_steps{0};
    std::size_t rejected_steps{0};
    std::size_t rhs_evals{0};
    double min_dt{0.0};
    double max_dt{0.0};

    /// Total attempted integration steps (accepted + rejected).
    [[nodiscard]] std::size_t total_steps() const noexcept {
        return accepted_steps + rejected_steps;
    }

    /// Ratio of accepted steps to total attempted steps in [0, 1].
    [[nodiscard]] double acceptance_rate() const noexcept {
        const auto total = total_steps();
        if (total == 0) {
            return 1.0;
        }
        return static_cast<double>(accepted_steps) / static_cast<double>(total);
    }
};

/**
 * @brief Integrated simulation trajectory storing states, derivatives, inputs, and outputs.
 *
 * Storing both x and dxdt at accepted solver nodes enables C1 cubic Hermite
 * interpolation onto uniform grids without additional RHS evaluations.
 */
struct Trajectory {
    std::vector<double> t;
    std::vector<Vec> x;
    std::vector<Vec> dxdt;
    std::vector<Vec> u;
    std::vector<Vec> y;
    SolverStats stats;

    [[nodiscard]] bool empty() const noexcept { return t.empty(); }

    [[nodiscard]] std::size_t size() const noexcept { return t.size(); }

    void reserve(std::size_t n) {
        t.reserve(n);
        x.reserve(n);
        dxdt.reserve(n);
        u.reserve(n);
        y.reserve(n);
    }

    void clear() noexcept {
        t.clear();
        x.clear();
        dxdt.clear();
        u.clear();
        y.clear();
        stats = SolverStats{};
    }
};

}  // namespace twin
