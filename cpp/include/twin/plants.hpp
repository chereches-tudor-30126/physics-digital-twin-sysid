#pragma once

/**
 * @file plants.hpp
 * @brief Multi-domain library of 6 physical dynamical systems implementing IDynamicalPlant.
 *
 * Covers electrical, electromechanical, and hydraulic domains derived from first
 * principles (Kirchhoff laws, Newton rotational dynamics, mass conservation):
 *   1. SeriesRLCHighPass      (2nd-order, relative degree 0, D = 1 analytical benchmark)
 *   2. SallenKeyLowPass       (2nd-order Butterworth active LPF, f0 ~ 2.084 kHz)
 *   3. TwinTNotchFilter       (3rd-order active Twin-T notch, corrected A33, f0 ~ 1.061 kHz)
 *   4. QuarterCarRLC4thOrder  (4th-order RLC / 2-DOF quarter-car suspension analogy)
 *   5. DCMotorMIMO            (2-input, 2-output electromechanical plant, strict SI units)
 *   6. CoupledTanksHydraulic  (linearized + nonlinear Torricelli 2-tank hydraulic system)
 */

#include "twin/types.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <stdexcept>
#include <string>

namespace twin {

namespace detail {

inline void require_positive(double value, const char* param_name, const char* plant_name) {
    if (!(value > 0.0) || !std::isfinite(value)) {
        throw std::invalid_argument(std::string(plant_name) + ": parameter '" +
                                    param_name + "' must be finite and > 0.");
    }
}

[[nodiscard]] inline double eval_siso_bode_mag(const Mat& A,
                                               const Vec& B,
                                               const Eigen::RowVectorXd& C,
                                               double D,
                                               double freq_hz) {
    if (freq_hz < 0.0 || !std::isfinite(freq_hz)) {
        throw std::invalid_argument("eval_siso_bode_mag: freq_hz must be finite and >= 0.");
    }
    const std::complex<double> jw(0.0, constants::two_pi * freq_hz);
    const Eigen::Index n = A.rows();
    const Eigen::MatrixXcd resolvent =
        jw * Eigen::MatrixXcd::Identity(n, n) - A.cast<std::complex<double>>();
    const Eigen::VectorXcd x = resolvent.partialPivLu().solve(B.cast<std::complex<double>>());
    const std::complex<double> h =
        (C.cast<std::complex<double>>() * x)(0) + std::complex<double>(D, 0.0);
    return std::abs(h);
}

}  // namespace detail

// ============================================================================
// 1. Series RLC High-Pass Filter (2nd-order, D = 1)
// ============================================================================

/**
 * @brief Series RLC high-pass filter with inductor voltage output v_L.
 *
 * State:  x = [i_L [A], v_C [V]]^T
 * Input:  u = [u_in [V]]
 * Output: y = [v_L [V]] = u_in - R*i_L - v_C  (direct feedthrough D = 1)
 *
 * Transfer function: H(s) = (L*C*s^2) / (L*C*s^2 + R*C*s + 1).
 */
class SeriesRLCHighPass final : public IDynamicalPlant {
public:
    struct Params {
        double r_ohm{20.0};    ///< Series resistance [Ohm]
        double l_h{10.0e-3};   ///< Inductance [H]
        double c_f{1.0e-6};    ///< Capacitance [F]
    };

    SeriesRLCHighPass() : SeriesRLCHighPass(Params{}) {}

    explicit SeriesRLCHighPass(const Params& params) : params_(params) {
        detail::require_positive(params_.r_ohm, "r_ohm", "SeriesRLCHighPass");
        detail::require_positive(params_.l_h, "l_h", "SeriesRLCHighPass");
        detail::require_positive(params_.c_f, "c_f", "SeriesRLCHighPass");
    }

    [[nodiscard]] int state_dim() const override { return 2; }
    [[nodiscard]] int input_dim() const override { return 1; }
    [[nodiscard]] int output_dim() const override { return 1; }
    [[nodiscard]] std::string name() const override { return "SeriesRLCHighPass"; }

    [[nodiscard]] Vec rhs(double /*t*/, const Vec& x, const Vec& u) const override {
        Vec dx(2);
        dx(0) = (-params_.r_ohm * x(0) - x(1) + u(0)) / params_.l_h;
        dx(1) = x(0) / params_.c_f;
        return dx;
    }

    [[nodiscard]] Vec output(double /*t*/, const Vec& x, const Vec& u) const override {
        Vec y(1);
        y(0) = u(0) - params_.r_ohm * x(0) - x(1);
        return y;
    }

    [[nodiscard]] const Params& params() const noexcept { return params_; }

    /// Natural angular frequency omega_0 = 1 / sqrt(L * C) [rad/s].
    [[nodiscard]] double omega_0() const noexcept {
        return 1.0 / std::sqrt(params_.l_h * params_.c_f);
    }

    /// Natural cyclic frequency f_0 = omega_0 / (2*pi) [Hz].
    [[nodiscard]] double cutoff_freq_hz() const noexcept {
        return constants::rad_s_to_hz(omega_0());
    }

    /// Damping ratio zeta = (R / 2) * sqrt(C / L).
    [[nodiscard]] double damping_ratio() const noexcept {
        return 0.5 * params_.r_ohm * std::sqrt(params_.c_f / params_.l_h);
    }

    /**
     * @brief Exact analytical step response y(t) = v_L(t) for u(t) = v0 * 1(t)
     *        starting from zero initial state x(0) = [0, 0]^T.
     */
    [[nodiscard]] double exact_step_response(double t, double v0 = 1.0) const {
        if (t < 0.0) {
            return 0.0;
        }
        const double alpha = params_.r_ohm / (2.0 * params_.l_h);
        const double w0_sq = 1.0 / (params_.l_h * params_.c_f);
        const double disc = w0_sq - alpha * alpha;
        if (disc > 1.0e-12) {
            const double wd = std::sqrt(disc);
            return v0 * std::exp(-alpha * t) *
                   (std::cos(wd * t) - (alpha / wd) * std::sin(wd * t));
        }
        if (disc < -1.0e-12) {
            const double gamma = std::sqrt(-disc);
            return v0 * std::exp(-alpha * t) *
                   (std::cosh(gamma * t) - (alpha / gamma) * std::sinh(gamma * t));
        }
        return v0 * std::exp(-alpha * t) * (1.0 - alpha * t);
    }

    [[nodiscard]] double eval_bode_mag(double freq_hz) const {
        Mat A(2, 2);
        A << -params_.r_ohm / params_.l_h, -1.0 / params_.l_h,
              1.0 / params_.c_f,            0.0;
        Vec B(2);
        B << 1.0 / params_.l_h, 0.0;
        Eigen::RowVectorXd C(2);
        C << -params_.r_ohm, -1.0;
        return detail::eval_siso_bode_mag(A, B, C, 1.0, freq_hz);
    }

    [[nodiscard]] double eval_bode_mag_db(double freq_hz) const {
        return constants::mag_to_db(eval_bode_mag(freq_hz));
    }

private:
    Params params_;
};

// ============================================================================
// 2. Sallen-Key Active Low-Pass Filter (2nd-order Butterworth)
// ============================================================================

/**
 * @brief Unity-gain Sallen-Key 2nd-order active low-pass filter.
 *
 * State:  x = [v_C1 [V], v_C2 [V]]^T  (capacitor voltages, y = v_C2 = v_out)
 * Input:  u = [u_in [V]]
 * Output: y = [v_out [V]]
 *
 * Transfer function:
 *   H(s) = 1 / (R1*R2*C1*C2 * s^2 + (R1 + R2)*C2 * s + 1)
 *
 * Default component values yield f0 ~ 2.0837 kHz, zeta ~ 0.7004 (Butterworth).
 */
class SallenKeyLowPass final : public IDynamicalPlant {
public:
    struct Params {
        double r1_ohm{3900.0};  ///< Input resistor R1 [Ohm]
        double r2_ohm{6800.0};  ///< Second-stage resistor R2 [Ohm]
        double c1_f{22.0e-9};   ///< Feedback capacitor C1 [F]
        double c2_f{10.0e-9};   ///< Shunt capacitor C2 [F]
    };

    SallenKeyLowPass() : SallenKeyLowPass(Params{}) {}

    explicit SallenKeyLowPass(const Params& params) : params_(params) {
        detail::require_positive(params_.r1_ohm, "r1_ohm", "SallenKeyLowPass");
        detail::require_positive(params_.r2_ohm, "r2_ohm", "SallenKeyLowPass");
        detail::require_positive(params_.c1_f, "c1_f", "SallenKeyLowPass");
        detail::require_positive(params_.c2_f, "c2_f", "SallenKeyLowPass");

        const double g1 = 1.0 / params_.r1_ohm;
        const double g2 = 1.0 / params_.r2_ohm;
        A_(0, 0) = -(g1 + g2) / params_.c1_f;
        A_(0, 1) = -g1 / params_.c1_f;
        A_(1, 0) = g2 / params_.c2_f;
        A_(1, 1) = 0.0;

        B_(0) = g1 / params_.c1_f;
        B_(1) = 0.0;
    }

    [[nodiscard]] int state_dim() const override { return 2; }
    [[nodiscard]] int input_dim() const override { return 1; }
    [[nodiscard]] int output_dim() const override { return 1; }
    [[nodiscard]] std::string name() const override { return "SallenKeyLowPass"; }

    [[nodiscard]] Vec rhs(double /*t*/, const Vec& x, const Vec& u) const override {
        const Eigen::Vector2d xv(x(0), x(1));
        const Eigen::Vector2d dx = A_ * xv + B_ * u(0);
        return dx;
    }

    [[nodiscard]] Vec output(double /*t*/, const Vec& x, const Vec& /*u*/) const override {
        Vec y(1);
        y(0) = x(1);
        return y;
    }

    [[nodiscard]] const Params& params() const noexcept { return params_; }

    /// Natural angular frequency omega_0 = 1 / sqrt(R1*R2*C1*C2) [rad/s].
    [[nodiscard]] double omega_0() const noexcept {
        return 1.0 / std::sqrt(params_.r1_ohm * params_.r2_ohm * params_.c1_f * params_.c2_f);
    }

    /// Natural cutoff frequency f_0 [Hz].
    [[nodiscard]] double cutoff_freq_hz() const noexcept {
        return constants::rad_s_to_hz(omega_0());
    }

    /// Damping ratio zeta = 0.5 * omega_0 * (R1 + R2) * C2.
    [[nodiscard]] double damping_ratio() const noexcept {
        return 0.5 * omega_0() * (params_.r1_ohm + params_.r2_ohm) * params_.c2_f;
    }

    /// Exact -3 dB bandwidth frequency f_{-3dB} [Hz] where |H(j*2*pi*f)| = 1/sqrt(2).
    [[nodiscard]] double minus_3db_freq_hz() const noexcept {
        const double z = damping_ratio();
        const double b = 1.0 - 2.0 * z * z;
        const double ratio_sq = b + std::sqrt(b * b + 1.0);
        return cutoff_freq_hz() * std::sqrt(ratio_sq);
    }

    [[nodiscard]] double eval_bode_mag(double freq_hz) const {
        const Mat A = A_;
        const Vec B = B_;
        Eigen::RowVectorXd C(2);
        C << 0.0, 1.0;
        return detail::eval_siso_bode_mag(A, B, C, 0.0, freq_hz);
    }

    [[nodiscard]] double eval_bode_mag_db(double freq_hz) const {
        return constants::mag_to_db(eval_bode_mag(freq_hz));
    }

private:
    Params params_;
    Eigen::Matrix2d A_{Eigen::Matrix2d::Zero()};
    Eigen::Vector2d B_{Eigen::Vector2d::Zero()};
};

// ============================================================================
// 3. Active Twin-T Notch Filter (3rd-order, corrected A33)
// ============================================================================

/**
 * @brief 3rd-order Active Twin-T Notch Filter with adjustable gain A = 1 + R4/R5.
 *
 * State:  x = [v_C1, v_C2, v_C3]^T [V]
 * Input:  u = [u_in [V]]
 * Output: y = [v_out [V]] = A * (u - v_C1 - v_C2)
 *
 * Erratum corrected vs. legacy derivation:
 *   A33 = -(1 / C3) * (1 / R1 + 1 / R2)   (sum of conductances from KCL at node N2).
 *
 * Modes:
 *   - OutputGain: passive grounded Twin-T followed by non-inverting gain stage A.
 *   - ActiveFeedback: C3 bootstrapped to op-amp output v_out (Q-enhancement, stable for A < 2).
 *
 * Default E12 values (R1=R2=15 kOhm, R3=6.8 kOhm, C1=C2=10 nF, C3=20 nF, A=1.5)
 * produce notch f0 ~ 1.061 kHz with finite E12 residual attenuation near f0.
 */
class TwinTNotchFilter final : public IDynamicalPlant {
public:
    enum class GainMode {
        OutputGain,
        ActiveFeedback
    };

    struct Params {
        double r1_ohm{15000.0};               ///< Low-pass branch input resistor R1 [Ohm]
        double r2_ohm{15000.0};               ///< Low-pass branch output resistor R2 [Ohm]
        double r3_ohm{6800.0};                ///< High-pass shunt resistor R3 (E12 standard) [Ohm]
        double c1_f{10.0e-9};                 ///< High-pass branch input capacitor C1 [F]
        double c2_f{10.0e-9};                 ///< High-pass branch output capacitor C2 [F]
        double c3_f{20.0e-9};                 ///< Low-pass shunt capacitor C3 [F]
        double r4_ohm{5000.0};                ///< Op-amp feedback resistor R4 [Ohm]
        double r5_ohm{10000.0};               ///< Op-amp ground resistor R5 [Ohm]
        GainMode gain_mode{GainMode::OutputGain};
    };

    TwinTNotchFilter() : TwinTNotchFilter(Params{}) {}

    explicit TwinTNotchFilter(const Params& params) : params_(params) {
        detail::require_positive(params_.r1_ohm, "r1_ohm", "TwinTNotchFilter");
        detail::require_positive(params_.r2_ohm, "r2_ohm", "TwinTNotchFilter");
        detail::require_positive(params_.r3_ohm, "r3_ohm", "TwinTNotchFilter");
        detail::require_positive(params_.c1_f, "c1_f", "TwinTNotchFilter");
        detail::require_positive(params_.c2_f, "c2_f", "TwinTNotchFilter");
        detail::require_positive(params_.c3_f, "c3_f", "TwinTNotchFilter");
        if (params_.r4_ohm < 0.0 || !std::isfinite(params_.r4_ohm)) {
            throw std::invalid_argument("TwinTNotchFilter: r4_ohm must be finite and >= 0.");
        }
        detail::require_positive(params_.r5_ohm, "r5_ohm", "TwinTNotchFilter");

        const double gain_val = gain();
        if (params_.gain_mode == GainMode::ActiveFeedback && gain_val >= 2.0) {
            throw std::invalid_argument(
                "TwinTNotchFilter: ActiveFeedback mode requires gain A = 1 + R4/R5 < 2.0 for stability.");
        }

        const double a_fb = (params_.gain_mode == GainMode::ActiveFeedback) ? gain_val : 0.0;
        const double one_minus_a = 1.0 - a_fb;

        const double inv_r2_c1 = 1.0 / (params_.r2_ohm * params_.c1_f);
        const double inv_r3_c1 = 1.0 / (params_.r3_ohm * params_.c1_f);
        const double inv_r2_c2 = 1.0 / (params_.r2_ohm * params_.c2_f);
        const double inv_r1_c3 = 1.0 / (params_.r1_ohm * params_.c3_f);
        const double inv_r2_c3 = 1.0 / (params_.r2_ohm * params_.c3_f);

        A_(0, 0) = -(one_minus_a * inv_r2_c1 + inv_r3_c1);
        A_(0, 1) = -one_minus_a * inv_r2_c1;
        A_(0, 2) = -inv_r2_c1;

        A_(1, 0) = -one_minus_a * inv_r2_c2;
        A_(1, 1) = -one_minus_a * inv_r2_c2;
        A_(1, 2) = -inv_r2_c2;

        // Corrected A33 = -(1/C3)*(1/R1 + 1/R2)
        const double a31_a32 = a_fb * inv_r1_c3 + (a_fb - 1.0) * inv_r2_c3;
        A_(2, 0) = a31_a32;
        A_(2, 1) = a31_a32;
        A_(2, 2) = -(inv_r1_c3 + inv_r2_c3);

        B_(0) = one_minus_a * inv_r2_c1 + inv_r3_c1;
        B_(1) = one_minus_a * inv_r2_c2;
        B_(2) = one_minus_a * (inv_r1_c3 + inv_r2_c3);

        C_ = Eigen::RowVector3d(-gain_val, -gain_val, 0.0);
        D_ = gain_val;
    }

    [[nodiscard]] int state_dim() const override { return 3; }
    [[nodiscard]] int input_dim() const override { return 1; }
    [[nodiscard]] int output_dim() const override { return 1; }
    [[nodiscard]] std::string name() const override { return "TwinTNotchFilter"; }

    [[nodiscard]] Vec rhs(double /*t*/, const Vec& x, const Vec& u) const override {
        const Eigen::Vector3d xv(x(0), x(1), x(2));
        const Eigen::Vector3d dx = A_ * xv + B_ * u(0);
        return dx;
    }

    [[nodiscard]] Vec output(double /*t*/, const Vec& x, const Vec& u) const override {
        Vec y(1);
        y(0) = D_ * (u(0) - x(0) - x(1));
        return y;
    }

    [[nodiscard]] const Params& params() const noexcept { return params_; }

    /// Non-inverting passband gain A = 1 + R4 / R5.
    [[nodiscard]] double gain() const noexcept {
        return 1.0 + params_.r4_ohm / params_.r5_ohm;
    }

    /// Nominal notch center frequency f0 = 1 / (2*pi * sqrt(R1*R2*C1*C2)) [Hz].
    [[nodiscard]] double notch_freq_hz() const noexcept {
        const double rc = std::sqrt(params_.r1_ohm * params_.r2_ohm * params_.c1_f * params_.c2_f);
        return 1.0 / (constants::two_pi * rc);
    }

    /// Expose 3x3 state matrix A (useful for verifying corrected A33 entry and eigenvalues).
    [[nodiscard]] Mat state_matrix() const { return A_; }

    [[nodiscard]] double eval_bode_mag(double freq_hz) const {
        return detail::eval_siso_bode_mag(A_, B_, C_, D_, freq_hz);
    }

    [[nodiscard]] double eval_bode_mag_db(double freq_hz) const {
        return constants::mag_to_db(eval_bode_mag(freq_hz));
    }

private:
    Params params_;
    Eigen::Matrix3d A_{Eigen::Matrix3d::Zero()};
    Eigen::Vector3d B_{Eigen::Vector3d::Zero()};
    Eigen::RowVector3d C_{Eigen::RowVector3d::Zero()};
    double D_{1.0};
};

using ActiveTwinTNotch = TwinTNotchFilter;

// ============================================================================
// 4. 4th-Order RLC / 2-DOF Quarter-Car Suspension Analogy
// ============================================================================

/**
 * @brief 4th-order RLC ladder isomorphic to a 2-DOF quarter-car suspension.
 *
 * Electro-mechanical analogy (force-current / velocity-voltage):
 *   M1 = C1 [kg],  M2 = C2 [kg],  K1 = 1/L1 [N/m],  K2 = 1/L2 [N/m],  D2 = 1/R2 [N*s/m]
 *
 * State:  x = [i_L1 (tire force), v_C1 (unsprung vel), i_L2 (susp force), v_C2 (sprung vel)]^T
 * Input:  u = [u_in (road velocity / input voltage)]
 * Output: y = [v_C2 (sprung mass velocity / output voltage)]
 *
 * Uses the exact corrected 4x4 state matrix A and input vector B derived from
 * the scalar differential equations. Default calibrated suspension parameters
 * match f1 ~ 0.99 Hz (~35.1 dB) and f2 ~ 6.28 Hz (~0.14x).
 */
class QuarterCarRLC4thOrder final : public IDynamicalPlant {
public:
    struct ElectricalParams {
        double l1_h{1.0 / 17535.1};   ///< Shunt/tire compliance inductance L1 = 1/K1 [H]
        double l2_h{1.0 / 23283.3};   ///< Suspension spring inductance L2 = 1/K2 [H]
        double c1_f{25.5};            ///< Unsprung mass capacitance C1 = M1 [F]
        double c2_f{250.0};           ///< Sprung mass capacitance C2 = M2 [F]
        double r2_ohm{1.0 / 167.83};  ///< Damper resistance R2 = 1/D2 [Ohm]
    };

    struct MechanicalParams {
        double m1_kg{25.5};           ///< Unsprung mass M1 = C1 [kg]
        double m2_kg{250.0};          ///< Sprung body mass M2 = C2 [kg]
        double k1_n_per_m{17535.1};   ///< Tire stiffness K1 = 1/L1 [N/m]
        double k2_n_per_m{23283.3};   ///< Suspension stiffness K2 = 1/L2 [N/m]
        double d2_n_s_per_m{167.83};  ///< Suspension damping D2 = 1/R2 [N*s/m]
    };

    QuarterCarRLC4thOrder()
        : QuarterCarRLC4thOrder(MechanicalParams{}) {}

    explicit QuarterCarRLC4thOrder(ElectricalParams elec)
        : elec_(elec),
          mech_{elec.c1_f, elec.c2_f, 1.0 / elec.l1_h, 1.0 / elec.l2_h, 1.0 / elec.r2_ohm} {
        validate_and_build();
    }

    explicit QuarterCarRLC4thOrder(MechanicalParams mech)
        : elec_{1.0 / mech.k1_n_per_m, 1.0 / mech.k2_n_per_m, mech.m1_kg, mech.m2_kg, 1.0 / mech.d2_n_s_per_m},
          mech_(mech) {
        validate_and_build();
    }

    [[nodiscard]] int state_dim() const override { return 4; }
    [[nodiscard]] int input_dim() const override { return 1; }
    [[nodiscard]] int output_dim() const override { return 1; }
    [[nodiscard]] std::string name() const override { return "QuarterCarRLC4thOrder"; }

    [[nodiscard]] Vec rhs(double /*t*/, const Vec& x, const Vec& u) const override {
        const Eigen::Vector4d xv(x(0), x(1), x(2), x(3));
        const Eigen::Vector4d dx = A_ * xv + B_ * u(0);
        return dx;
    }

    [[nodiscard]] Vec output(double /*t*/, const Vec& x, const Vec& /*u*/) const override {
        Vec y(1);
        y(0) = x(3);
        return y;
    }

    [[nodiscard]] const ElectricalParams& electrical_params() const noexcept { return elec_; }
    [[nodiscard]] const MechanicalParams& mechanical_params() const noexcept { return mech_; }
    [[nodiscard]] Mat state_matrix() const { return A_; }
    [[nodiscard]] Vec input_matrix() const { return B_; }

    [[nodiscard]] double eval_bode_mag(double freq_hz) const {
        const Mat A = A_;
        const Vec B = B_;
        Eigen::RowVectorXd C(4);
        C << 0.0, 0.0, 0.0, 1.0;
        return detail::eval_siso_bode_mag(A, B, C, 0.0, freq_hz);
    }

    [[nodiscard]] double eval_bode_mag_db(double freq_hz) const {
        return constants::mag_to_db(eval_bode_mag(freq_hz));
    }

private:
    ElectricalParams elec_;
    MechanicalParams mech_;
    Eigen::Matrix4d A_{Eigen::Matrix4d::Zero()};
    Eigen::Vector4d B_{Eigen::Vector4d::Zero()};

    void validate_and_build() {
        detail::require_positive(elec_.l1_h, "l1_h", "QuarterCarRLC4thOrder");
        detail::require_positive(elec_.l2_h, "l2_h", "QuarterCarRLC4thOrder");
        detail::require_positive(elec_.c1_f, "c1_f", "QuarterCarRLC4thOrder");
        detail::require_positive(elec_.c2_f, "c2_f", "QuarterCarRLC4thOrder");
        detail::require_positive(elec_.r2_ohm, "r2_ohm", "QuarterCarRLC4thOrder");

        const double inv_l1 = 1.0 / elec_.l1_h;
        const double inv_l2 = 1.0 / elec_.l2_h;
        const double inv_c1 = 1.0 / elec_.c1_f;
        const double inv_c2 = 1.0 / elec_.c2_f;
        const double inv_c1_r2 = 1.0 / (elec_.c1_f * elec_.r2_ohm);
        const double inv_c2_r2 = 1.0 / (elec_.c2_f * elec_.r2_ohm);

        A_ <<  0.0,     -inv_l1,    0.0,     0.0,
               inv_c1,  -inv_c1_r2, -inv_c1,  inv_c1_r2,
               0.0,      inv_l2,    0.0,    -inv_l2,
               0.0,      inv_c2_r2,  inv_c2, -inv_c2_r2;

        B_ << inv_l1, 0.0, 0.0, 0.0;
    }
};

using QuarterCarRLC4 = QuarterCarRLC4thOrder;

// ============================================================================
// 5. DC Motor MIMO Electromechanical Plant (strict SI units)
// ============================================================================

/**
 * @brief Armature-controlled DC motor with load torque disturbance input.
 *
 * State:  x = [i_a [A], omega [rad/s]]^T
 * Input:  u = [u_a [V], T_ld [N*m]]^T
 * Output: y = [i_a [A], omega [rad/s]]^T
 *
 * Equations:
 *   di_a/dt   = (-R*i_a - Ke*omega + u_a) / L
 *   domega/dt = (Kt*i_a - D*omega - T_ld) / J
 */
class DCMotorMIMO final : public IDynamicalPlant {
public:
    struct Params {
        double r_ohm{1.0};               ///< Armature resistance R [Ohm]
        double l_h{2.0e-3};              ///< Armature inductance L [H]
        double ke_v_s_per_rad{0.3};      ///< Back-EMF constant Ke [V*s/rad]
        double kt_n_m_per_a{0.3};        ///< Electromagnetic torque constant Kt [N*m/A]
        double d_n_m_s{1.4e-3};          ///< Viscous friction coefficient D [N*m*s/rad]
        double j_kg_m2{3.5e-4};          ///< Rotor moment of inertia J [kg*m^2]
    };

    DCMotorMIMO() : DCMotorMIMO(Params{}) {}

    explicit DCMotorMIMO(const Params& params) : params_(params) {
        detail::require_positive(params_.r_ohm, "r_ohm", "DCMotorMIMO");
        detail::require_positive(params_.l_h, "l_h", "DCMotorMIMO");
        detail::require_positive(params_.ke_v_s_per_rad, "ke_v_s_per_rad", "DCMotorMIMO");
        detail::require_positive(params_.kt_n_m_per_a, "kt_n_m_per_a", "DCMotorMIMO");
        if (params_.d_n_m_s < 0.0 || !std::isfinite(params_.d_n_m_s)) {
            throw std::invalid_argument("DCMotorMIMO: d_n_m_s must be finite and >= 0.");
        }
        detail::require_positive(params_.j_kg_m2, "j_kg_m2", "DCMotorMIMO");
    }

    [[nodiscard]] int state_dim() const override { return 2; }
    [[nodiscard]] int input_dim() const override { return 2; }
    [[nodiscard]] int output_dim() const override { return 2; }
    [[nodiscard]] std::string name() const override { return "DCMotorMIMO"; }

    [[nodiscard]] Vec rhs(double /*t*/, const Vec& x, const Vec& u) const override {
        Vec dx(2);
        dx(0) = (-params_.r_ohm * x(0) - params_.ke_v_s_per_rad * x(1) + u(0)) / params_.l_h;
        dx(1) = (params_.kt_n_m_per_a * x(0) - params_.d_n_m_s * x(1) - u(1)) / params_.j_kg_m2;
        return dx;
    }

    [[nodiscard]] Vec output(double /*t*/, const Vec& x, const Vec& /*u*/) const override {
        return x;
    }

    [[nodiscard]] const Params& params() const noexcept { return params_; }

    /**
     * @brief Compute exact analytical steady-state [i_ss [A], omega_ss [rad/s]]^T
     *        for constant armature voltage u_a [V] and load torque T_ld [N*m].
     */
    [[nodiscard]] Vec steady_state(double u_a, double t_ld) const noexcept {
        const double denom = params_.r_ohm * params_.d_n_m_s +
                             params_.ke_v_s_per_rad * params_.kt_n_m_per_a;
        Vec ss(2);
        ss(0) = (params_.d_n_m_s * u_a + params_.ke_v_s_per_rad * t_ld) / denom;
        ss(1) = (params_.kt_n_m_per_a * u_a - params_.r_ohm * t_ld) / denom;
        return ss;
    }

private:
    Params params_;
};

// ============================================================================
// 6. Coupled Hydraulic Tanks (Linearized & Nonlinear Torricelli Modes)
// ============================================================================

/**
 * @brief Two-tank interacting hydraulic process with Linearized and Torricelli modes.
 *
 * State:  x = [h1 [m], h2 [m]]^T
 * Input:  u = [q_in [m^3/h]]
 * Output: y = [h1 [m], h2 [m], q1 [m^3/h], q2 [m^3/h]]^T
 *
 * Time unit follows the hydraulic benchmark convention [h] when C is in [m^2],
 * R in [h/m^2], and q in [m^3/h] (or [s] if R is specified in [s/m^2]).
 *
 * Modes:
 *   - Linearized:         q1 = (h1 - h2) / R1,                  q2 = h2 / R2
 *   - NonlinearTorricelli: q1 = k1 * sign(h1-h2)*sqrt(|h1-h2|), q2 = k2 * sqrt(max(h2, 0))
 */
class CoupledTanksHydraulic : public IDynamicalPlant {
public:
    enum class FlowMode {
        Linearized,
        NonlinearTorricelli
    };

    struct Params {
        double c1_m2{1.0};               ///< Tank 1 cross-sectional area C1 [m^2]
        double c2_m2{1.0};               ///< Tank 2 cross-sectional area C2 [m^2]
        double r1_h_per_m2{1.0};         ///< Inter-tank linear resistance R1 [h/m^2]
        double r2_h_per_m2{1.0};         ///< Outlet linear resistance R2 [h/m^2]
        double k1_torricelli{1.0};       ///< Inter-tank orifice coeff k1 [m^{2.5}/h]
        double k2_torricelli{1.0};       ///< Outlet orifice coeff k2 [m^{2.5}/h]
        FlowMode mode{FlowMode::Linearized};
    };

    CoupledTanksHydraulic() : CoupledTanksHydraulic(Params{}) {}

    explicit CoupledTanksHydraulic(const Params& params) : params_(params) {
        detail::require_positive(params_.c1_m2, "c1_m2", "CoupledTanksHydraulic");
        detail::require_positive(params_.c2_m2, "c2_m2", "CoupledTanksHydraulic");
        detail::require_positive(params_.r1_h_per_m2, "r1_h_per_m2", "CoupledTanksHydraulic");
        detail::require_positive(params_.r2_h_per_m2, "r2_h_per_m2", "CoupledTanksHydraulic");
        detail::require_positive(params_.k1_torricelli, "k1_torricelli", "CoupledTanksHydraulic");
        detail::require_positive(params_.k2_torricelli, "k2_torricelli", "CoupledTanksHydraulic");
    }

    [[nodiscard]] int state_dim() const override { return 2; }
    [[nodiscard]] int input_dim() const override { return 1; }
    [[nodiscard]] int output_dim() const override { return 4; }
    [[nodiscard]] std::string name() const override {
        return params_.mode == FlowMode::Linearized ? "CoupledTanksLinear"
                                                    : "CoupledTanksNonlinear";
    }

    [[nodiscard]] Vec rhs(double /*t*/, const Vec& x, const Vec& u) const override {
        const auto [q1, q2] = compute_flows(x(0), x(1));
        Vec dx(2);
        dx(0) = (u(0) - q1) / params_.c1_m2;
        dx(1) = (q1 - q2) / params_.c2_m2;
        return dx;
    }

    [[nodiscard]] Vec output(double /*t*/, const Vec& x, const Vec& /*u*/) const override {
        const auto [q1, q2] = compute_flows(x(0), x(1));
        Vec y(4);
        y << x(0), x(1), q1, q2;
        return y;
    }

    [[nodiscard]] const Params& params() const noexcept { return params_; }

    /// Compute [h1_ss, h2_ss, q1_ss, q2_ss]^T for constant inflow q_in >= 0.
    [[nodiscard]] Vec steady_state(double q_in) const {
        if (q_in < 0.0) {
            throw std::invalid_argument("CoupledTanksHydraulic::steady_state: q_in must be >= 0.");
        }
        Vec ss(4);
        if (params_.mode == FlowMode::Linearized) {
            const double h2_ss = params_.r2_h_per_m2 * q_in;
            const double h1_ss = (params_.r1_h_per_m2 + params_.r2_h_per_m2) * q_in;
            ss << h1_ss, h2_ss, q_in, q_in;
        } else {
            const double r2_term = q_in / params_.k2_torricelli;
            const double r1_term = q_in / params_.k1_torricelli;
            const double h2_ss = r2_term * r2_term;
            const double h1_ss = h2_ss + r1_term * r1_term;
            ss << h1_ss, h2_ss, q_in, q_in;
        }
        return ss;
    }

private:
    Params params_;

    struct Flows {
        double q1;
        double q2;
    };

    [[nodiscard]] Flows compute_flows(double h1, double h2) const noexcept {
        if (params_.mode == FlowMode::Linearized) {
            return {(h1 - h2) / params_.r1_h_per_m2, h2 / params_.r2_h_per_m2};
        }
        const double h1_pos = std::max(h1, 0.0);
        const double h2_pos = std::max(h2, 0.0);
        const double dh = h1_pos - h2_pos;
        const double q1 = std::copysign(params_.k1_torricelli * std::sqrt(std::abs(dh)), dh);
        const double q2 = params_.k2_torricelli * std::sqrt(h2_pos);
        return {q1, q2};
    }
};

/// Convenience plant defaulting to linearized coupled tanks mode.
class CoupledTanksLinear final : public CoupledTanksHydraulic {
public:
    CoupledTanksLinear() : CoupledTanksLinear(Params{}) {}

    explicit CoupledTanksLinear(const Params& params)
        : CoupledTanksHydraulic(with_mode(params, FlowMode::Linearized)) {}

private:
    static Params with_mode(Params p, FlowMode m) noexcept {
        p.mode = m;
        return p;
    }
};

/// Convenience plant defaulting to nonlinear Torricelli coupled tanks mode.
class CoupledTanksNonlinear final : public CoupledTanksHydraulic {
public:
    CoupledTanksNonlinear() : CoupledTanksNonlinear(Params{}) {}

    explicit CoupledTanksNonlinear(const Params& params)
        : CoupledTanksHydraulic(with_mode(params, FlowMode::NonlinearTorricelli)) {}

private:
    static Params with_mode(Params p, FlowMode m) noexcept {
        p.mode = m;
        return p;
    }
};

}  // namespace twin
