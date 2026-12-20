#pragma once

/**
 * @file ode23_solver.hpp
 * @brief Adaptive Bogacki-Shampine RK2(3) ODE solver with FSAL, cubic Hermite
 *        dense output, and fixed-step RK4 reference integrator.
 *
 * Implements the 3-stage, 4-evaluation (First Same As Last) embedded Runge-Kutta
 * pair of order 3(2) matching MATLAB's `ode23` Butcher tableau:
 *   c = [0, 1/2, 3/4, 1]^T
 *   b  (order 3) = [2/9, 1/3, 4/9, 0]
 *   b* (order 2) = [7/24, 1/4, 1/3, 1/8]
 *
 * All time quantities are in seconds [s].
 */

#include "twin/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace twin {

/**
 * @brief Adaptive Bogacki-Shampine RK2(3) integrator with FSAL optimization.
 *
 * Supports arbitrary nonlinear plants implementing IDynamicalPlant, nonzero
 * initial states x(t_start) != 0, automatic step rejection/acceptance, and
 * cubic Hermite interpolation onto uniform time grids.
 */
class ODE23Solver {
public:
    explicit ODE23Solver(SolverConfig config = {}) : config_(config) {
        if (!config_.is_valid()) {
            throw std::invalid_argument("ODE23Solver: invalid SolverConfig parameters.");
        }
    }

    [[nodiscard]] const SolverConfig& config() const noexcept { return config_; }

    /**
     * @brief Integrate dx/dt = f(t, x, u(t)) from t_start to t_end.
     *
     * @param plant   Dynamical plant model.
     * @param u_fn    Exogenous input callback u(t).
     * @param x0      Initial state vector at t_start (supports x0 != 0).
     * @param t_start Start time [s].
     * @param t_end   End time [s], must satisfy t_end >= t_start.
     * @return Trajectory containing adaptive time nodes, states, derivatives,
     *         inputs, outputs, and solver telemetry.
     */
    [[nodiscard]] Trajectory integrate(const IDynamicalPlant& plant,
                                       const InputFunction& u_fn,
                                       const Vec& x0,
                                       double t_start,
                                       double t_end) const {
        validate_inputs(plant, u_fn, x0, t_start, t_end);

        const int nx = plant.state_dim();
        const int nu = plant.input_dim();

        Trajectory traj;
        traj.reserve(256);

        double t = t_start;
        Vec x = x0;
        Vec u_cur = u_fn(t);
        if (u_cur.size() != nu) {
            throw std::invalid_argument("ODE23Solver: input vector size mismatch with plant.input_dim().");
        }

        // Initial FSAL derivative evaluation: k1 = f(t0, x0, u0).
        Vec k1 = plant.rhs(t, x, u_cur);
        if (k1.size() != nx) {
            throw std::invalid_argument("ODE23Solver: rhs vector size mismatch with plant.state_dim().");
        }
        traj.stats.rhs_evals = 1;

        traj.t.push_back(t);
        traj.x.push_back(x);
        traj.dxdt.push_back(k1);
        traj.u.push_back(u_cur);
        traj.y.push_back(plant.output(t, x, u_cur));

        if (t_end == t_start) {
            return traj;
        }

        // Preallocate all inner-loop scratch vectors once to avoid heap allocations per step.
        Vec k2(nx);
        Vec k3(nx);
        Vec k4(nx);
        Vec stage_x(nx);
        Vec x_next(nx);
        Vec z_next(nx);
        Vec err_vec(nx);
        Vec u_stage(nu);
        Vec u_next(nu);

        double h = select_initial_step(x, k1, t_start, t_end);
        bool last_step_rejected = false;

        while (t < t_end) {
            if (traj.stats.total_steps() >= config_.max_steps) {
                throw std::runtime_error("ODE23Solver: exceeded max_steps limit before reaching t_end.");
            }

            // Clamp final step so integration lands exactly on t_end without overshoot.
            const double remaining = t_end - t;
            bool hitting_end = false;
            if (h >= remaining) {
                h = remaining;
                hitting_end = true;
            }

            // Stage 2: t + 0.5 * h
            const double t2 = t + 0.5 * h;
            stage_x.noalias() = x + (0.5 * h) * k1;
            u_stage = u_fn(t2);
            k2 = plant.rhs(t2, stage_x, u_stage);

            // Stage 3: t + 0.75 * h
            const double t3 = t + 0.75 * h;
            stage_x.noalias() = x + (0.75 * h) * k2;
            u_stage = u_fn(t3);
            k3 = plant.rhs(t3, stage_x, u_stage);

            // 3rd-order candidate state x_{n+1}
            x_next.noalias() = x + h * ((2.0 / 9.0) * k1 + (1.0 / 3.0) * k2 + (4.0 / 9.0) * k3);

            // Stage 4 (FSAL): t + h
            const double t_next = hitting_end ? t_end : (t + h);
            u_next = u_fn(t_next);
            k4 = plant.rhs(t_next, x_next, u_next);

            traj.stats.rhs_evals += 3;

            // 2nd-order embedded state z_{n+1}
            z_next.noalias() = x + h * ((7.0 / 24.0) * k1 + (1.0 / 4.0) * k2 +
                                        (1.0 / 3.0) * k3 + (1.0 / 8.0) * k4);

            // Scaled RMS local error norm
            err_vec.noalias() = x_next - z_next;
            const double err_rms = compute_scaled_error_rms(x, x_next, err_vec);

            // Optimal step scale factor for 2nd-order error estimator (exponent 1/3)
            double scale = config_.max_scale;
            if (err_rms > 0.0) {
                scale = config_.safety_factor * std::pow(err_rms, -1.0 / 3.0);
            }

            if (err_rms <= 1.0 || h <= config_.min_step) {
                if (err_rms > 1.0 && h <= config_.min_step && !hitting_end) {
                    throw std::runtime_error(
                        "ODE23Solver: step size underflow below min_step while error exceeds tolerance.");
                }

                // Accept step
                if (traj.stats.accepted_steps == 0) {
                    traj.stats.min_dt = h;
                    traj.stats.max_dt = h;
                } else {
                    traj.stats.min_dt = std::min(traj.stats.min_dt, h);
                    traj.stats.max_dt = std::max(traj.stats.max_dt, h);
                }
                ++traj.stats.accepted_steps;

                t = t_next;
                x = x_next;
                k1 = k4;  // FSAL reuse

                traj.t.push_back(t);
                traj.x.push_back(x);
                traj.dxdt.push_back(k1);
                traj.u.push_back(u_next);
                traj.y.push_back(plant.output(t, x, u_next));

                // Prevent immediate step growth right after a rejected step (anti-chattering)
                if (last_step_rejected) {
                    scale = std::min(scale, 1.0);
                }
                last_step_rejected = false;

                if (!hitting_end) {
                    const double clamped_scale = std::clamp(scale, config_.min_scale, config_.max_scale);
                    h = std::clamp(h * clamped_scale, config_.min_step, config_.max_step);
                }
            } else {
                // Reject step and shrink h
                ++traj.stats.rejected_steps;
                last_step_rejected = true;

                const double shrink = std::clamp(scale, config_.min_scale, 0.9);
                const double h_new = std::max(config_.min_step, h * shrink);
                if (t + h_new == t) {
                    throw std::runtime_error("ODE23Solver: floating-point underflow in step size.");
                }
                h = h_new;
            }
        }

        return traj;
    }

    /**
     * @brief Resample an adaptive trajectory onto a uniform time grid of step dt [s]
     *        using C1 cubic Hermite interpolation on stored states and derivatives.
     *
     * Inputs u and outputs y are linearly interpolated between adaptive nodes. For
     * systems with direct feedthrough (D != 0) or high-frequency inputs, prefer the
     * overload accepting IDynamicalPlant and InputFunction.
     */
    [[nodiscard]] static Trajectory sample_uniform(const Trajectory& traj, double dt) {
        return sample_uniform_impl(traj, dt, nullptr, nullptr);
    }

    /**
     * @brief Resample an adaptive trajectory onto a uniform time grid of step dt [s]
     *        using C1 cubic Hermite interpolation for x(t) and exact evaluation of
     *        u(t) and y(t) = plant.output(t, x(t), u(t)).
     */
    [[nodiscard]] static Trajectory sample_uniform(const Trajectory& traj,
                                                   double dt,
                                                   const IDynamicalPlant& plant,
                                                   const InputFunction& u_fn) {
        if (!u_fn) {
            throw std::invalid_argument("ODE23Solver::sample_uniform: u_fn must be callable.");
        }
        return sample_uniform_impl(traj, dt, &plant, &u_fn);
    }

private:
    SolverConfig config_;

    static void validate_inputs(const IDynamicalPlant& plant,
                                const InputFunction& u_fn,
                                const Vec& x0,
                                double t_start,
                                double t_end) {
        if (!u_fn) {
            throw std::invalid_argument("ODE23Solver: u_fn must be a valid callable.");
        }
        if (plant.state_dim() <= 0 || plant.input_dim() < 0 || plant.output_dim() <= 0) {
            throw std::invalid_argument("ODE23Solver: invalid plant dimensions.");
        }
        if (x0.size() != plant.state_dim()) {
            throw std::invalid_argument("ODE23Solver: x0 size mismatch with plant.state_dim().");
        }
        if (t_end < t_start) {
            throw std::invalid_argument("ODE23Solver: t_end must be >= t_start.");
        }
    }

    [[nodiscard]] double select_initial_step(const Vec& x0,
                                             const Vec& f0,
                                             double t_start,
                                             double t_end) const noexcept {
        const double span = t_end - t_start;
        if (config_.initial_step > 0.0) {
            return std::clamp(config_.initial_step, config_.min_step, std::min(config_.max_step, span));
        }

        const Eigen::Index n = x0.size();
        double sum_x = 0.0;
        double sum_f = 0.0;
        for (Eigen::Index i = 0; i < n; ++i) {
            const double sc = config_.abs_tol + config_.rel_tol * std::abs(x0(i));
            const double rx = x0(i) / sc;
            const double rf = f0(i) / sc;
            sum_x += rx * rx;
            sum_f += rf * rf;
        }
        const double d0 = std::sqrt(sum_x / static_cast<double>(n));
        const double d1 = std::sqrt(sum_f / static_cast<double>(n));

        double h0 = 0.0;
        if (d0 < 1.0e-5 || d1 < 1.0e-5) {
            h0 = (d1 > 1.0e-5) ? 1.0e-6 : std::min(config_.max_step, 0.05 * span);
        } else {
            h0 = 0.01 * (d0 / d1);
        }
        return std::clamp(h0, config_.min_step, std::min(config_.max_step, span));
    }

    [[nodiscard]] double compute_scaled_error_rms(const Vec& x,
                                                  const Vec& x_next,
                                                  const Vec& err) const noexcept {
        const Eigen::Index n = x.size();
        double sum_sq = 0.0;
        for (Eigen::Index i = 0; i < n; ++i) {
            const double scale = config_.abs_tol +
                                 config_.rel_tol * std::max(std::abs(x(i)), std::abs(x_next(i)));
            const double ratio = std::abs(err(i)) / scale;
            sum_sq += ratio * ratio;
        }
        return std::sqrt(sum_sq / static_cast<double>(n));
    }

    [[nodiscard]] static Trajectory sample_uniform_impl(const Trajectory& traj,
                                                        double dt,
                                                        const IDynamicalPlant* plant,
                                                        const InputFunction* u_fn) {
        if (traj.empty()) {
            throw std::invalid_argument("ODE23Solver::sample_uniform: trajectory is empty.");
        }
        if (dt <= 0.0) {
            throw std::invalid_argument("ODE23Solver::sample_uniform: dt must be > 0.");
        }

        const double t_start = traj.t.front();
        const double t_end = traj.t.back();
        const std::size_t n_nodes = traj.size();

        Trajectory uniform;
        if (n_nodes == 1 || t_end == t_start) {
            uniform = traj;
            return uniform;
        }

        const std::size_t n_samples =
            static_cast<std::size_t>(std::floor((t_end - t_start) / dt)) + 1U;
        uniform.reserve(n_samples);
        uniform.stats = traj.stats;

        const Eigen::Index nx = traj.x.front().size();
        Vec x_interp(nx);
        Vec dx_interp(nx);

        std::size_t seg = 0;
        for (std::size_t k = 0; k < n_samples; ++k) {
            const double tq = std::min(t_start + static_cast<double>(k) * dt, t_end);
            while (seg + 1U < n_nodes - 1U && traj.t[seg + 1U] < tq) {
                ++seg;
            }

            const double t0 = traj.t[seg];
            const double t1 = traj.t[seg + 1U];
            const double h = t1 - t0;
            const double theta = (h > 0.0) ? std::clamp((tq - t0) / h, 0.0, 1.0) : 0.0;

            // Cubic Hermite basis functions on [0, 1]
            const double th2 = theta * theta;
            const double th3 = th2 * theta;
            const double h00 = 2.0 * th3 - 3.0 * th2 + 1.0;
            const double h10 = th3 - 2.0 * th2 + theta;
            const double h01 = -2.0 * th3 + 3.0 * th2;
            const double h11 = th3 - th2;

            // Derivatives of Hermite basis w.r.t. theta (scaled by 1/h for dx/dt)
            const double dh00 = 6.0 * th2 - 6.0 * theta;
            const double dh10 = 3.0 * th2 - 4.0 * theta + 1.0;
            const double dh01 = -6.0 * th2 + 6.0 * theta;
            const double dh11 = 3.0 * th2 - 2.0 * theta;

            x_interp.noalias() = h00 * traj.x[seg] +
                                 (h10 * h) * traj.dxdt[seg] +
                                 h01 * traj.x[seg + 1U] +
                                 (h11 * h) * traj.dxdt[seg + 1U];

            if (h > 0.0) {
                dx_interp.noalias() = (dh00 / h) * traj.x[seg] +
                                      dh10 * traj.dxdt[seg] +
                                      (dh01 / h) * traj.x[seg + 1U] +
                                      dh11 * traj.dxdt[seg + 1U];
            } else {
                dx_interp = traj.dxdt[seg];
            }

            uniform.t.push_back(tq);
            uniform.x.push_back(x_interp);
            uniform.dxdt.push_back(dx_interp);

            if (plant != nullptr && u_fn != nullptr) {
                Vec uq = (*u_fn)(tq);
                uniform.y.push_back(plant->output(tq, x_interp, uq));
                uniform.u.push_back(std::move(uq));
            } else {
                uniform.u.push_back((1.0 - theta) * traj.u[seg] + theta * traj.u[seg + 1U]);
                uniform.y.push_back((1.0 - theta) * traj.y[seg] + theta * traj.y[seg + 1U]);
            }
        }

        return uniform;
    }
};

/**
 * @brief Fixed-step classical 4th-order Runge-Kutta (RK4) integrator.
 *
 * Provided as a baseline reference to benchmark adaptive ODE23 RHS evaluation
 * efficiency across multi-timescale physical systems.
 */
class RK4Solver {
public:
    /**
     * @brief Integrate dx/dt = f(t, x, u(t)) using fixed step size dt [s].
     */
    [[nodiscard]] static Trajectory integrate(const IDynamicalPlant& plant,
                                              const InputFunction& u_fn,
                                              const Vec& x0,
                                              double t_start,
                                              double t_end,
                                              double dt) {
        if (!u_fn) {
            throw std::invalid_argument("RK4Solver: u_fn must be a valid callable.");
        }
        if (x0.size() != plant.state_dim()) {
            throw std::invalid_argument("RK4Solver: x0 size mismatch with plant.state_dim().");
        }
        if (t_end < t_start) {
            throw std::invalid_argument("RK4Solver: t_end must be >= t_start.");
        }
        if (dt <= 0.0) {
            throw std::invalid_argument("RK4Solver: dt must be > 0.");
        }

        const int nx = plant.state_dim();
        const int nu = plant.input_dim();

        Trajectory traj;
        const std::size_t est_steps =
            static_cast<std::size_t>(std::ceil((t_end - t_start) / dt)) + 1U;
        traj.reserve(est_steps);

        double t = t_start;
        Vec x = x0;
        Vec u_cur = u_fn(t);
        Vec k1 = plant.rhs(t, x, u_cur);
        traj.stats.rhs_evals = 1;

        traj.t.push_back(t);
        traj.x.push_back(x);
        traj.dxdt.push_back(k1);
        traj.u.push_back(u_cur);
        traj.y.push_back(plant.output(t, x, u_cur));

        if (t_end == t_start) {
            return traj;
        }

        Vec k2(nx);
        Vec k3(nx);
        Vec k4(nx);
        Vec stage_x(nx);
        Vec u_mid(nu);
        Vec u_next(nu);

        traj.stats.min_dt = dt;
        traj.stats.max_dt = dt;

        while (t < t_end) {
            const double remaining = t_end - t;
            const double h = (dt >= remaining) ? remaining : dt;
            const bool hitting_end = (dt >= remaining);
            const double t_mid = t + 0.5 * h;
            const double t_next = hitting_end ? t_end : (t + h);

            u_mid = u_fn(t_mid);
            stage_x.noalias() = x + (0.5 * h) * k1;
            k2 = plant.rhs(t_mid, stage_x, u_mid);

            stage_x.noalias() = x + (0.5 * h) * k2;
            k3 = plant.rhs(t_mid, stage_x, u_mid);

            u_next = u_fn(t_next);
            stage_x.noalias() = x + h * k3;
            k4 = plant.rhs(t_next, stage_x, u_next);

            x.noalias() += (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
            t = t_next;
            k1 = plant.rhs(t, x, u_next);

            traj.stats.rhs_evals += 4;
            ++traj.stats.accepted_steps;
            traj.stats.min_dt = std::min(traj.stats.min_dt, h);
            traj.stats.max_dt = std::max(traj.stats.max_dt, h);

            traj.t.push_back(t);
            traj.x.push_back(x);
            traj.dxdt.push_back(k1);
            traj.u.push_back(u_next);
            traj.y.push_back(plant.output(t, x, u_next));
        }

        return traj;
    }
};

}  // namespace twin
