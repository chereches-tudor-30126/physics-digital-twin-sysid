#pragma once

/**
 * @file sysid.hpp
 * @brief Batch polynomial system identification (Normal Equations vs. Householder QR)
 *        and online Recursive Least Squares (RLS) with forgetting factor, Joseph
 *        covariance stabilization, and anti-windup protection.
 *
 * Also includes a first-order State-Variable Filter (SVF) utility for derivative-free
 * continuous-time parameter and disturbance tracking (e.g., DC motor T_ld and R_a).
 */

#include "twin/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace twin {

// ============================================================================
// Batch Polynomial Regression (Normal Equations vs. ColPivHouseholderQR)
// ============================================================================

/**
 * @brief Result of a batch polynomial regression fit y_hat(x) = sum_{j=0}^{d} theta_j x^j.
 */
struct RegressionResult {
    Vec coefficients;               ///< Fitted polynomial coefficients [theta_0, ..., theta_d]^T
    double mse{0.0};                ///< Mean squared error (1/N) * sum((y - y_hat)^2)
    double r2{0.0};                 ///< Coefficient of determination R^2
    double condition_number{1.0};   ///< Spectral condition number kappa(X) = sigma_max / sigma_min
};

/**
 * @brief Evaluate polynomial p(x) = sum_{j=0}^{d} theta_j * x^j using Horner's method.
 */
[[nodiscard]] inline double evaluate_polynomial(const Vec& coefficients, double x) noexcept {
    double acc = 0.0;
    for (Eigen::Index j = coefficients.size(); j-- > 0;) {
        acc = acc * x + coefficients(j);
    }
    return acc;
}

/**
 * @brief Evaluate polynomial over a vector of query points.
 */
[[nodiscard]] inline Vec evaluate_polynomial(const Vec& coefficients, const Vec& x) {
    Vec y_hat(x.size());
    for (Eigen::Index i = 0; i < x.size(); ++i) {
        y_hat(i) = evaluate_polynomial(coefficients, x(i));
    }
    return y_hat;
}

namespace detail {

[[nodiscard]] inline Mat build_vandermonde(const Vec& x, int degree) {
    if (degree < 0) {
        throw std::invalid_argument("build_vandermonde: degree must be >= 0.");
    }
    const Eigen::Index n = x.size();
    const Eigen::Index cols = static_cast<Eigen::Index>(degree) + 1;
    if (n < cols) {
        throw std::invalid_argument(
            "build_vandermonde: number of samples must be >= degree + 1.");
    }

    Mat X(n, cols);
    X.col(0).setOnes();
    for (Eigen::Index j = 1; j < cols; ++j) {
        X.col(j) = X.col(j - 1).array() * x.array();
    }
    return X;
}

[[nodiscard]] inline double compute_condition_number(const Mat& X) {
    const Eigen::JacobiSVD<Mat> svd(X);
    const Vec& sv = svd.singularValues();
    if (sv.size() == 0) {
        return 1.0;
    }
    const double s_max = sv(0);
    const double s_min = sv(sv.size() - 1);
    if (s_min <= 1.0e-15 * s_max) {
        return std::numeric_limits<double>::infinity();
    }
    return s_max / s_min;
}

[[nodiscard]] inline RegressionResult finalize_regression(const Mat& X,
                                                          const Vec& y,
                                                          const Vec& theta,
                                                          double cond_num) {
    const Vec y_hat = X * theta;
    const Vec err = y - y_hat;
    const double ss_res = err.squaredNorm();
    const double mse = ss_res / static_cast<double>(y.size());

    const double y_mean = y.mean();
    const double ss_tot = (y.array() - y_mean).matrix().squaredNorm();
    double r2 = 1.0;
    if (ss_tot > 0.0) {
        r2 = 1.0 - (ss_res / ss_tot);
    } else if (ss_res > 0.0) {
        r2 = 0.0;
    }

    RegressionResult res;
    res.coefficients = theta;
    res.mse = mse;
    res.r2 = r2;
    res.condition_number = cond_num;
    return res;
}

}  // namespace detail

/**
 * @brief Fit polynomial via Normal Equations: (X^T * X) * theta = X^T * y.
 *
 * Included for numerical comparison against QR decomposition; squares the
 * design matrix condition number (kappa(X^T X) = kappa(X)^2).
 */
[[nodiscard]] inline RegressionResult fit_polynomial_normal_eq(const Vec& x,
                                                               const Vec& y,
                                                               int degree) {
    if (x.size() != y.size() || x.size() == 0) {
        throw std::invalid_argument(
            "fit_polynomial_normal_eq: x and y must have identical non-zero size.");
    }
    const Mat X = detail::build_vandermonde(x, degree);
    const Mat XtX = X.transpose() * X;
    const Vec Xty = X.transpose() * y;
    const Vec theta = XtX.ldlt().solve(Xty);
    const double cond = detail::compute_condition_number(X);
    return detail::finalize_regression(X, y, theta, cond);
}

/**
 * @brief Fit polynomial via rank-revealing Eigen::ColPivHouseholderQR.
 *
 * Numerically preferred over normal equations because it avoids squaring the
 * Vandermonde condition number.
 */
[[nodiscard]] inline RegressionResult fit_polynomial_qr(const Vec& x,
                                                        const Vec& y,
                                                        int degree) {
    if (x.size() != y.size() || x.size() == 0) {
        throw std::invalid_argument(
            "fit_polynomial_qr: x and y must have identical non-zero size.");
    }
    const Mat X = detail::build_vandermonde(x, degree);
    const Eigen::ColPivHouseholderQR<Mat> qr(X);
    const Vec theta = qr.solve(y);
    const double cond = detail::compute_condition_number(X);
    return detail::finalize_regression(X, y, theta, cond);
}

// ============================================================================
// Online Recursive Least Squares (RLS) with Forgetting Factor & Anti-Windup
// ============================================================================

/**
 * @brief Configuration for online Recursive Least Squares estimator.
 */
struct RLSConfig {
    int num_params{1};                 ///< Parameter vector dimension p
    double forgetting_factor{0.99};    ///< Exponential forgetting factor lambda in (0, 1]
    double initial_cov_scale{1000.0};  ///< Initial covariance P0 = alpha * I
    double max_cov_trace{1.0e6};       ///< Upper trace cap on P_k for anti-windup
    double min_excitation{1.0e-12};    ///< Minimum ||phi||^2 to apply forgetting division

    [[nodiscard]] bool is_valid() const noexcept {
        return num_params > 0 &&
               forgetting_factor > 0.0 &&
               forgetting_factor <= 1.0 &&
               initial_cov_scale > 0.0 &&
               max_cov_trace > 0.0 &&
               min_excitation >= 0.0;
    }
};

/**
 * @brief Online Recursive Least Squares estimator for y_k = phi_k^T * theta + v_k.
 *
 * Features:
 *   - Stabilized Joseph-form covariance update:
 *       P_k = (1/lambda) * [ (I - k*phi^T) P_{k-1} (I - k*phi^T)^T + lambda * k * k^T ]
 *   - Explicit symmetrization P_k <- 0.5 * (P_k + P_k^T)
 *   - Anti-windup protection via excitation gate and bounded trace(P_k) <= max_cov_trace
 *   - Zero heap allocations inside update() via preallocated scratch buffers
 */
class RLSEstimator {
public:
    RLSEstimator() : RLSEstimator(RLSConfig{}) {}

    explicit RLSEstimator(const RLSConfig& config)
        : config_(config),
          p_(config.num_params),
          theta_(Vec::Zero(config.num_params)),
          P_(Mat::Identity(config.num_params, config.num_params) * config.initial_cov_scale),
          I_(Mat::Identity(config.num_params, config.num_params)),
          P_phi_(Vec::Zero(config.num_params)),
          k_gain_(Vec::Zero(config.num_params)),
          M_(Mat::Zero(config.num_params, config.num_params)),
          MP_(Mat::Zero(config.num_params, config.num_params)),
          P_next_(Mat::Zero(config.num_params, config.num_params)) {
        if (!config_.is_valid()) {
            throw std::invalid_argument("RLSEstimator: invalid RLSConfig parameters.");
        }
    }

    /// Reset parameter vector (default zeros) and reinitialize P = alpha * I.
    void reset(const Vec& theta0 = Vec()) {
        if (theta0.size() == 0) {
            theta_.setZero();
        } else {
            if (theta0.size() != p_) {
                throw std::invalid_argument("RLSEstimator::reset: theta0 dimension mismatch.");
            }
            theta_ = theta0;
        }
        P_.noalias() = I_ * config_.initial_cov_scale;
        updates_ = 0U;
        last_error_ = 0.0;
    }

    /**
     * @brief Perform one recursive measurement update with regressor phi and target y.
     * @return Updated parameter estimate vector theta_k (const reference, no allocation).
     */
    const Vec& update(const Vec& phi, double y) {
        if (phi.size() != p_) {
            throw std::invalid_argument("RLSEstimator::update: regressor phi dimension mismatch.");
        }

        const double phi_norm_sq = phi.squaredNorm();
        last_error_ = y - phi.dot(theta_);

        // Excitation gate: if regressor energy is below floor, freeze covariance to prevent windup.
        if (phi_norm_sq < config_.min_excitation) {
            ++updates_;
            return theta_;
        }

        const double lambda = config_.forgetting_factor;
        P_phi_.noalias() = P_ * phi;
        const double denom = lambda + phi.dot(P_phi_);
        k_gain_.noalias() = P_phi_ / denom;

        theta_.noalias() += k_gain_ * last_error_;

        // Stabilized Joseph form + symmetrization
        M_.noalias() = I_ - k_gain_ * phi.transpose();
        MP_.noalias() = M_ * P_;
        P_next_.noalias() = (MP_ * M_.transpose() + lambda * (k_gain_ * k_gain_.transpose())) / lambda;
        P_.noalias() = 0.5 * (P_next_ + P_next_.transpose());

        // Anti-windup trace cap
        const double tr = P_.trace();
        if (tr > config_.max_cov_trace && tr > 0.0) {
            P_ *= (config_.max_cov_trace / tr);
        }

        ++updates_;
        return theta_;
    }

    [[nodiscard]] const RLSConfig& config() const noexcept { return config_; }
    [[nodiscard]] const Vec& theta() const noexcept { return theta_; }
    [[nodiscard]] const Mat& covariance() const noexcept { return P_; }
    [[nodiscard]] double last_innovation() const noexcept { return last_error_; }
    [[nodiscard]] std::size_t update_count() const noexcept { return updates_; }

private:
    RLSConfig config_;
    int p_;
    Vec theta_;
    Mat P_;
    Mat I_;

    // Preallocated scratch buffers for zero-allocation update()
    Vec P_phi_;
    Vec k_gain_;
    Mat M_;
    Mat MP_;
    Mat P_next_;

    double last_error_{0.0};
    std::size_t updates_{0U};
};

// ============================================================================
// First-Order State-Variable Filter (SVF) for Derivative-Free Continuous SysID
// ============================================================================

/**
 * @brief Exact discrete-time first-order filter F(s) = 1 / (tau * s + 1)
 *        providing filtered signal z_f and filtered derivative (dz/dt)_f = (z - z_f) / tau.
 *
 * Eliminates high-frequency differentiation noise when building linear regressors
 * from continuous-time physical ODEs (e.g., DC motor mechanical and electrical equations).
 */
class StateVariableFilter {
public:
    explicit StateVariableFilter(double tau_s = 0.005) : tau_(tau_s) {
        if (!(tau_ > 0.0) || !std::isfinite(tau_)) {
            throw std::invalid_argument("StateVariableFilter: tau_s must be finite and > 0.");
        }
    }

    void reset(double initial_value = 0.0) noexcept {
        state_ = initial_value;
        initialized_ = false;
    }

    struct Sample {
        double value;
        double derivative;
    };

    /// Advance filter over step dt [s] with raw sample z using ZOH exponential discretization.
    [[nodiscard]] Sample step(double z, double dt) {
        if (dt < 0.0 || !std::isfinite(dt)) {
            throw std::invalid_argument("StateVariableFilter::step: dt must be finite and >= 0.");
        }
        if (!initialized_) {
            state_ = z;
            initialized_ = true;
        } else if (dt > 0.0) {
            const double alpha = std::exp(-dt / tau_);
            state_ = alpha * state_ + (1.0 - alpha) * z;
        }
        return {state_, (z - state_) / tau_};
    }

    [[nodiscard]] double tau() const noexcept { return tau_; }

private:
    double tau_;
    double state_{0.0};
    bool initialized_{false};
};

}  // namespace twin
