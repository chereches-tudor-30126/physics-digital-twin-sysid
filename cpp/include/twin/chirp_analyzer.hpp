#pragma once

/**
 * @file chirp_analyzer.hpp
 * @brief Quadratic-phase linear chirp stimulus generator, adaptive-window RMS
 *        envelope extractor, sweep-rate validator, and automated resonance/notch/LPF
 *        cutoff detector.
 *
 * Chirp instantaneous frequency: f(t) = f_start + k * t,  k = (f_end - f_start) / T [Hz/s]
 * Quadratic phase:               phi(t) = 2*pi * (f_start * t + 0.5 * k * t^2) + phi_0 [rad]
 * Stimulus signal:               u(t) = A * sin(phi(t))
 *
 * All frequencies are in [Hz] and times in [s].
 */

#include "twin/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace twin {

/**
 * @brief Quadratic-phase chirp signal with linearly swept instantaneous frequency.
 */
class LinearChirp {
public:
    struct Params {
        double amplitude{1.0};         ///< Peak amplitude A
        double f_start_hz{100.0};      ///< Initial frequency f_i [Hz]
        double f_end_hz{3000.0};       ///< Final frequency f_f [Hz]
        double duration_s{1.0};        ///< Sweep duration T_sim [s]
        double phase_offset_rad{0.0};  ///< Initial phase offset phi_0 [rad]
    };

    LinearChirp() : LinearChirp(Params{}) {}

    explicit LinearChirp(const Params& params) : params_(params) {
        if (!(params_.amplitude > 0.0) || !std::isfinite(params_.amplitude)) {
            throw std::invalid_argument("LinearChirp: amplitude must be finite and > 0.");
        }
        if (params_.f_start_hz < 0.0 || !std::isfinite(params_.f_start_hz)) {
            throw std::invalid_argument("LinearChirp: f_start_hz must be finite and >= 0.");
        }
        if (params_.f_end_hz < 0.0 || !std::isfinite(params_.f_end_hz)) {
            throw std::invalid_argument("LinearChirp: f_end_hz must be finite and >= 0.");
        }
        if (!(params_.duration_s > 0.0) || !std::isfinite(params_.duration_s)) {
            throw std::invalid_argument("LinearChirp: duration_s must be finite and > 0.");
        }
        if (!std::isfinite(params_.phase_offset_rad)) {
            throw std::invalid_argument("LinearChirp: phase_offset_rad must be finite.");
        }
        sweep_rate_ = (params_.f_end_hz - params_.f_start_hz) / params_.duration_s;
    }

    [[nodiscard]] const Params& params() const noexcept { return params_; }

    /// Linear frequency sweep rate k = (f_end - f_start) / duration_s [Hz/s].
    [[nodiscard]] double sweep_rate_hz_per_s() const noexcept { return sweep_rate_; }

    /// Instantaneous cyclic frequency f(t) = f_start + k * t [Hz].
    [[nodiscard]] double instantaneous_freq(double t) const noexcept {
        const double tc = std::clamp(t, 0.0, params_.duration_s);
        return params_.f_start_hz + sweep_rate_ * tc;
    }

    /// Quadratic phase phi(t) = 2*pi * (f_start*t + 0.5*k*t^2) + phi_0 [rad].
    [[nodiscard]] double phase(double t) const noexcept {
        const double tc = std::clamp(t, 0.0, params_.duration_s);
        return constants::two_pi * (params_.f_start_hz * tc + 0.5 * sweep_rate_ * tc * tc) +
               params_.phase_offset_rad;
    }

    /// Evaluate chirp scalar waveform u(t) = A * sin(phi(t)).
    [[nodiscard]] double operator()(double t) const noexcept {
        return params_.amplitude * std::sin(phase(t));
    }

    /// Return a 1-channel InputFunction wrapper suitable for ODE23Solver::integrate().
    [[nodiscard]] InputFunction as_input_function() const {
        const LinearChirp copy = *this;
        return [copy](double t) { return Vec::Constant(1, copy(t)); };
    }

private:
    Params params_;
    double sweep_rate_{0.0};
};

/**
 * @brief Diagnostic check verifying whether chirp sweep rate k satisfies the
 *        quasi-steady-state dwell condition through a sharp resonance.
 */
struct SweepRateCheck {
    double actual_rate_hz_per_s{0.0};
    double max_recommended_rate_hz_per_s{0.0};
    double bandwidth_hz{0.0};
    double time_constant_s{0.0};
    bool quasi_steady_state_ok{true};
    std::string warning_message;
};

/**
 * @brief Extracted frequency-response curve estimated from chirp excitation.
 */
struct FrequencyResponseData {
    std::vector<double> freq_hz;
    std::vector<double> input_envelope;
    std::vector<double> output_envelope;
    std::vector<double> mag_linear;
    std::vector<double> mag_db;
};

/**
 * @brief Result of automated resonance peak, notch null, or cutoff detection.
 */
struct FeatureDetectionResult {
    double freq_hz{0.0};
    double mag_linear{0.0};
    double mag_db{0.0};
    std::size_t index{0};
    SweepRateCheck sweep_check{};
};

/**
 * @brief Envelope extraction and automated frequency-domain feature analyzer.
 */
class ChirpAnalyzer {
public:
    /**
     * @brief Validate chirp sweep rate against a resonator's -3 dB bandwidth and
     *        ring-up time constant tau_r = 1 / (pi * BW) = 1 / (2*pi*zeta*f_r).
     *
     * Quasi-steady-state condition requires dwell time BW / |k| >= min_dwell_constants * tau_r,
     * i.e. |k| <= pi * BW^2 / min_dwell_constants.
     */
    [[nodiscard]] static SweepRateCheck check_sweep_rate(const LinearChirp& chirp,
                                                         double resonance_freq_hz,
                                                         double damping_ratio,
                                                         double min_dwell_constants = 4.0) {
        if (!(resonance_freq_hz > 0.0) || !(damping_ratio > 0.0) || !(min_dwell_constants > 0.0)) {
            throw std::invalid_argument(
                "ChirpAnalyzer::check_sweep_rate: resonance_freq_hz, damping_ratio, and min_dwell_constants must be > 0.");
        }

        const double bw_hz = 2.0 * damping_ratio * resonance_freq_hz;
        const double tau_s = 1.0 / (constants::pi * bw_hz);
        const double max_rate = (constants::pi * bw_hz * bw_hz) / min_dwell_constants;
        const double actual_rate = std::abs(chirp.sweep_rate_hz_per_s());

        SweepRateCheck result;
        result.actual_rate_hz_per_s = actual_rate;
        result.max_recommended_rate_hz_per_s = max_rate;
        result.bandwidth_hz = bw_hz;
        result.time_constant_s = tau_s;
        result.quasi_steady_state_ok = (actual_rate <= max_rate);

        if (!result.quasi_steady_state_ok) {
            std::ostringstream oss;
            oss << "Sweep rate |k| = " << actual_rate << " Hz/s exceeds quasi-steady-state limit "
                << max_rate << " Hz/s (f_r = " << resonance_freq_hz << " Hz, zeta = "
                << damping_ratio << ", tau_r = " << tau_s
                << " s); resonance ringing and peak attenuation expected.";
            result.warning_message = oss.str();
        }
        return result;
    }

    /**
     * @brief Extract instantaneous peak amplitude envelope using an adaptive sliding
     *        RMS window spanning `window_cycles` cycles of chirp.instantaneous_freq(t).
     *
     * Uses O(N) prefix sums of y^2 and scales RMS by sqrt(2) for sinusoidal amplitude.
     */
    [[nodiscard]] static std::vector<double> extract_envelope(const std::vector<double>& t,
                                                              const std::vector<double>& y,
                                                              const LinearChirp& chirp,
                                                              double window_cycles = 4.0) {
        if (t.size() != y.size() || t.size() < 2U) {
            throw std::invalid_argument(
                "ChirpAnalyzer::extract_envelope: t and y must have identical size >= 2.");
        }
        if (!(window_cycles > 0.0) || !std::isfinite(window_cycles)) {
            throw std::invalid_argument("ChirpAnalyzer::extract_envelope: window_cycles must be > 0.");
        }

        const std::size_t n = t.size();
        std::vector<double> prefix_sq(n + 1U, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            if (i > 0U && t[i] < t[i - 1U]) {
                throw std::invalid_argument("ChirpAnalyzer::extract_envelope: t must be non-decreasing.");
            }
            prefix_sq[i + 1U] = prefix_sq[i] + y[i] * y[i];
        }

        const double min_freq = std::max(
            0.1, std::min(chirp.params().f_start_hz, chirp.params().f_end_hz));
        const double sqrt2 = std::sqrt(2.0);

        std::vector<double> env(n, 0.0);
        std::size_t left = 0U;
        std::size_t right = 0U;

        // If chirp sweeps downward, half_win increases with t so left may need to step backward.
        const bool non_decreasing_win = (chirp.sweep_rate_hz_per_s() >= 0.0);

        for (std::size_t i = 0; i < n; ++i) {
            const double f_inst = std::max(chirp.instantaneous_freq(t[i]), min_freq);
            const double half_win = 0.5 * (window_cycles / f_inst);
            const double t_lo = t[i] - half_win;
            const double t_hi = t[i] + half_win;

            if (non_decreasing_win) {
                while (left < i && t[left] < t_lo) {
                    ++left;
                }
            } else {
                left = static_cast<std::size_t>(
                    std::lower_bound(t.begin(), t.begin() + static_cast<std::ptrdiff_t>(i + 1U), t_lo) -
                    t.begin());
            }

            if (right < i) {
                right = i;
            }
            while (right + 1U < n && t[right + 1U] <= t_hi) {
                ++right;
            }

            const std::size_t count = (right >= left) ? (right - left + 1U) : 1U;
            const double sum_sq = prefix_sq[right + 1U] - prefix_sq[left];
            const double rms = std::sqrt(std::max(sum_sq / static_cast<double>(count), 0.0));
            env[i] = sqrt2 * rms;
        }

        return env;
    }

    /**
     * @brief Estimate empirical frequency response |H(f)| = env_y(f) / env_u(f)
     *        from uniformly or densely sampled chirp input/output waveforms.
     *
     * Trims `edge_trim_fraction` at both sweep ends to suppress initial transient
     * and half-window boundary artifacts.
     */
    [[nodiscard]] static FrequencyResponseData extract_frequency_response(
        const std::vector<double>& t,
        const std::vector<double>& u,
        const std::vector<double>& y,
        const LinearChirp& chirp,
        double window_cycles = 4.0,
        double edge_trim_fraction = 0.03) {
        if (t.size() != u.size() || t.size() != y.size() || t.size() < 10U) {
            throw std::invalid_argument(
                "ChirpAnalyzer::extract_frequency_response: t, u, y must have equal size >= 10.");
        }
        if (edge_trim_fraction < 0.0 || edge_trim_fraction >= 0.45) {
            throw std::invalid_argument(
                "ChirpAnalyzer::extract_frequency_response: edge_trim_fraction must be in [0, 0.45).");
        }

        const auto env_u = extract_envelope(t, u, chirp, window_cycles);
        const auto env_y = extract_envelope(t, y, chirp, window_cycles);

        const std::size_t n = t.size();
        const std::size_t trim = static_cast<std::size_t>(
            std::floor(edge_trim_fraction * static_cast<double>(n)));
        const std::size_t i_begin = trim;
        const std::size_t i_end = (n > trim) ? (n - trim) : n;

        FrequencyResponseData frd;
        const std::size_t m = i_end - i_begin;
        frd.freq_hz.reserve(m);
        frd.input_envelope.reserve(m);
        frd.output_envelope.reserve(m);
        frd.mag_linear.reserve(m);
        frd.mag_db.reserve(m);

        const double u_floor = std::max(1.0e-12, 1.0e-6 * chirp.params().amplitude);
        for (std::size_t i = i_begin; i < i_end; ++i) {
            const double f = chirp.instantaneous_freq(t[i]);
            const double eu = std::max(env_u[i], u_floor);
            const double ey = env_y[i];
            const double mag = ey / eu;
            frd.freq_hz.push_back(f);
            frd.input_envelope.push_back(env_u[i]);
            frd.output_envelope.push_back(ey);
            frd.mag_linear.push_back(mag);
            frd.mag_db.push_back(constants::mag_to_db(mag));
        }

        return frd;
    }

    /**
     * @brief Convenience overload extracting channel 0 of u and output_channel of y from Trajectory.
     */
    [[nodiscard]] static FrequencyResponseData extract_frequency_response(
        const Trajectory& traj,
        const LinearChirp& chirp,
        double window_cycles = 4.0,
        double edge_trim_fraction = 0.03,
        Eigen::Index output_channel = 0) {
        std::vector<double> u_vec(traj.size());
        std::vector<double> y_vec(traj.size());
        for (std::size_t i = 0; i < traj.size(); ++i) {
            u_vec[i] = traj.u[i](0);
            y_vec[i] = traj.y[i](output_channel);
        }
        return extract_frequency_response(
            traj.t, u_vec, y_vec, chirp, window_cycles, edge_trim_fraction);
    }

    /**
     * @brief Detect notch null frequency (minimum of |H(f)|) from chirp response.
     */
    [[nodiscard]] static FeatureDetectionResult detect_notch_frequency(
        const std::vector<double>& t,
        const std::vector<double>& u,
        const std::vector<double>& y,
        const LinearChirp& chirp,
        double window_cycles = 6.0) {
        const auto frd = extract_frequency_response(t, u, y, chirp, window_cycles, 0.03);
        const auto it = std::min_element(frd.mag_linear.begin(), frd.mag_linear.end());
        const std::size_t idx = static_cast<std::size_t>(std::distance(frd.mag_linear.begin(), it));

        FeatureDetectionResult res;
        res.freq_hz = frd.freq_hz[idx];
        res.mag_linear = frd.mag_linear[idx];
        res.mag_db = frd.mag_db[idx];
        res.index = idx;
        return res;
    }

    /// Convenience 3-argument overload synthesizing u(t) from LinearChirp.
    [[nodiscard]] static FeatureDetectionResult detect_notch_frequency(
        const std::vector<double>& t,
        const std::vector<double>& y,
        const LinearChirp& chirp,
        double window_cycles = 6.0) {
        std::vector<double> u(t.size());
        for (std::size_t i = 0; i < t.size(); ++i) {
            u[i] = chirp(t[i]);
        }
        return detect_notch_frequency(t, u, y, chirp, window_cycles);
    }

    /**
     * @brief Detect resonance peak (maximum of |H(f)|) within optional [f_min_hz, f_max_hz].
     *
     * When expected_damping_ratio > 0 is provided, automatically evaluates the
     * quasi-steady-state sweep-rate check at the detected peak frequency.
     */
    [[nodiscard]] static FeatureDetectionResult detect_resonance_peak(
        const std::vector<double>& t,
        const std::vector<double>& u,
        const std::vector<double>& y,
        const LinearChirp& chirp,
        double f_min_hz = 0.0,
        double f_max_hz = std::numeric_limits<double>::infinity(),
        double window_cycles = 4.0,
        double expected_damping_ratio = -1.0) {
        const auto frd = extract_frequency_response(t, u, y, chirp, window_cycles, 0.03);

        std::size_t best_idx = std::numeric_limits<std::size_t>::max();
        double best_mag = -1.0;
        for (std::size_t i = 0; i < frd.freq_hz.size(); ++i) {
            if (frd.freq_hz[i] >= f_min_hz && frd.freq_hz[i] <= f_max_hz) {
                if (frd.mag_linear[i] > best_mag) {
                    best_mag = frd.mag_linear[i];
                    best_idx = i;
                }
            }
        }
        if (best_idx == std::numeric_limits<std::size_t>::max()) {
            throw std::runtime_error(
                "ChirpAnalyzer::detect_resonance_peak: no samples found in requested frequency band.");
        }

        FeatureDetectionResult res;
        res.freq_hz = frd.freq_hz[best_idx];
        res.mag_linear = frd.mag_linear[best_idx];
        res.mag_db = frd.mag_db[best_idx];
        res.index = best_idx;
        if (expected_damping_ratio > 0.0) {
            res.sweep_check = check_sweep_rate(chirp, res.freq_hz, expected_damping_ratio);
        }
        return res;
    }

    /**
     * @brief Detect -3 dB low-pass cutoff frequency relative to passband DC/low-frequency gain.
     *
     * Uses the median gain of the lowest 5% of extracted frequency bins as passband
     * reference and linearly interpolates the -3.0103 dB crossing.
     */
    [[nodiscard]] static FeatureDetectionResult detect_lowpass_cutoff(
        const std::vector<double>& t,
        const std::vector<double>& u,
        const std::vector<double>& y,
        const LinearChirp& chirp,
        double window_cycles = 6.0) {
        const auto frd = extract_frequency_response(t, u, y, chirp, window_cycles, 0.03);
        const std::size_t n = frd.freq_hz.size();
        const bool ascending = (frd.freq_hz.back() >= frd.freq_hz.front());

        // Estimate passband reference gain from the lowest-frequency 5% of samples
        const std::size_t ref_count = std::max<std::size_t>(1U, n / 20U);
        std::vector<double> low_mags;
        low_mags.reserve(ref_count);
        for (std::size_t k = 0; k < ref_count; ++k) {
            const std::size_t idx = ascending ? k : (n - 1U - k);
            low_mags.push_back(frd.mag_linear[idx]);
        }
        std::sort(low_mags.begin(), low_mags.end());
        const double passband_gain = low_mags[low_mags.size() / 2U];
        const double target_mag = passband_gain / std::sqrt(2.0);
        const double target_db = constants::mag_to_db(target_mag);

        // Scan in ascending frequency order for first crossing below target_mag
        for (std::size_t k = 1; k < n; ++k) {
            const std::size_t i_prev = ascending ? (k - 1U) : (n - k);
            const std::size_t i_curr = ascending ? k : (n - 1U - k);
            if (frd.mag_linear[i_prev] >= target_mag && frd.mag_linear[i_curr] <= target_mag) {
                const double m0 = frd.mag_linear[i_prev];
                const double m1 = frd.mag_linear[i_curr];
                const double f0 = frd.freq_hz[i_prev];
                const double f1 = frd.freq_hz[i_curr];
                const double alpha = (m0 != m1) ? ((target_mag - m0) / (m1 - m0)) : 0.0;

                FeatureDetectionResult res;
                res.freq_hz = f0 + alpha * (f1 - f0);
                res.mag_linear = target_mag;
                res.mag_db = target_db;
                res.index = i_curr;
                return res;
            }
        }

        throw std::runtime_error(
            "ChirpAnalyzer::detect_lowpass_cutoff: -3 dB crossing not reached within sweep band.");
    }
};

}  // namespace twin
