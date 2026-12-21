#include "twin/chirp_analyzer.hpp"
#include "twin/ode23_solver.hpp"
#include "twin/plants.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>
#include <vector>

namespace {

std::vector<double> extract_channel(const std::vector<twin::Vec>& vecs, Eigen::Index ch = 0) {
    std::vector<double> out(vecs.size());
    for (std::size_t i = 0; i < vecs.size(); ++i) {
        out[i] = vecs[i](ch);
    }
    return out;
}

TEST(ChirpAnalyzerTest, LinearChirpMatchesQuadraticPhaseAndInstantaneousFreq) {
    twin::LinearChirp::Params p;
    p.amplitude = 2.5;
    p.f_start_hz = 100.0;
    p.f_end_hz = 500.0;
    p.duration_s = 2.0;

    const twin::LinearChirp chirp(p);
    EXPECT_DOUBLE_EQ(chirp.sweep_rate_hz_per_s(), 200.0);
    EXPECT_DOUBLE_EQ(chirp.instantaneous_freq(0.0), 100.0);
    EXPECT_DOUBLE_EQ(chirp.instantaneous_freq(1.0), 300.0);
    EXPECT_DOUBLE_EQ(chirp.instantaneous_freq(2.0), 500.0);

    // phi(1.0) = 2*pi * (100*1 + 0.5*200*1) = 2*pi * 200 -> sin(phi) == 0
    EXPECT_NEAR(chirp.phase(1.0), twin::constants::two_pi * 200.0, 1.0e-12);
    EXPECT_NEAR(chirp(1.0), 0.0, 1.0e-10);
}

TEST(ChirpAnalyzerTest, SweepRateCheckFlagsRingingOnFastSweepOfSharpResonance) {
    // Quarter-car first mode: f1 ~ 0.99 Hz, peak ~ 35.1 dB (zeta ~ 0.0088)
    twin::LinearChirp::Params fast_p;
    fast_p.f_start_hz = 0.4;
    fast_p.f_end_hz = 2.0;
    fast_p.duration_s = 20.0;  // k = 0.08 Hz/s (far too fast for tau_r ~ 18 s)
    const twin::LinearChirp fast_chirp(fast_p);

    const auto fast_check = twin::ChirpAnalyzer::check_sweep_rate(fast_chirp, 0.99, 0.0088);
    EXPECT_FALSE(fast_check.quasi_steady_state_ok);
    EXPECT_FALSE(fast_check.warning_message.empty());

    // Ultra-slow chirp satisfying quasi-steady-state bound
    twin::LinearChirp::Params slow_p;
    slow_p.f_start_hz = 0.9;
    slow_p.f_end_hz = 1.1;
    slow_p.duration_s = 1200.0;  // k ~ 1.67e-4 Hz/s
    const twin::LinearChirp slow_chirp(slow_p);

    const auto slow_check = twin::ChirpAnalyzer::check_sweep_rate(slow_chirp, 0.99, 0.0088);
    EXPECT_TRUE(slow_check.quasi_steady_state_ok);
    EXPECT_TRUE(slow_check.warning_message.empty());
}

TEST(ChirpAnalyzerTest, DetectsSallenKeyLowPassCutoffFromChirp) {
    const twin::SallenKeyLowPass lpf;
    twin::LinearChirp::Params p;
    p.amplitude = 1.0;
    p.f_start_hz = 200.0;
    p.f_end_hz = 5000.0;
    p.duration_s = 0.15;
    const twin::LinearChirp chirp(p);

    twin::SolverConfig cfg;
    cfg.abs_tol = 1.0e-7;
    cfg.rel_tol = 1.0e-5;
    cfg.max_step = 5.0e-5;

    const twin::ODE23Solver solver(cfg);
    const auto adaptive = solver.integrate(lpf, chirp.as_input_function(), twin::Vec::Zero(2), 0.0, p.duration_s);
    const auto uniform = twin::ODE23Solver::sample_uniform(
        adaptive, 1.0e-5, lpf, chirp.as_input_function());

    const auto u_sig = extract_channel(uniform.u);
    const auto y_sig = extract_channel(uniform.y);

    const auto cutoff = twin::ChirpAnalyzer::detect_lowpass_cutoff(uniform.t, u_sig, y_sig, chirp, 6.0);
    const double expected_f3db = lpf.minus_3db_freq_hz();  // ~ 2103 Hz
    EXPECT_NEAR(cutoff.freq_hz, expected_f3db, 0.03 * expected_f3db);
    EXPECT_NEAR(cutoff.mag_db, -3.0103, 0.2);
}

TEST(ChirpAnalyzerTest, DetectsTwinTNotchNullAt1061HzFromChirp) {
    const twin::TwinTNotchFilter notch;
    twin::LinearChirp::Params p;
    p.amplitude = 1.0;
    p.f_start_hz = 200.0;
    p.f_end_hz = 2500.0;
    p.duration_s = 0.20;
    const twin::LinearChirp chirp(p);

    twin::SolverConfig cfg;
    cfg.abs_tol = 1.0e-7;
    cfg.rel_tol = 1.0e-5;
    cfg.max_step = 5.0e-5;

    const twin::ODE23Solver solver(cfg);
    const auto adaptive = solver.integrate(notch, chirp.as_input_function(), twin::Vec::Zero(3), 0.0, p.duration_s);
    const auto uniform = twin::ODE23Solver::sample_uniform(
        adaptive, 2.0e-5, notch, chirp.as_input_function());

    const auto u_sig = extract_channel(uniform.u);
    const auto y_sig = extract_channel(uniform.y);

    const auto detected = twin::ChirpAnalyzer::detect_notch_frequency(uniform.t, u_sig, y_sig, chirp, 6.0);
    const double expected_f0 = notch.notch_freq_hz();  // ~ 1061.03 Hz
    EXPECT_NEAR(detected.freq_hz, expected_f0, 0.03 * expected_f0);
    // Normalized residual at notch bottom is small (<< passband gain A = 1.5)
    EXPECT_LT(detected.mag_linear / notch.gain(), 0.08);
}

TEST(ChirpAnalyzerTest, DetectsQuarterCarRLC4ResonancesAt099HzAnd628HzFromChirp) {
    const twin::QuarterCarRLC4thOrder plant;
    twin::SolverConfig cfg;
    cfg.abs_tol = 1.0e-6;
    cfg.rel_tol = 1.0e-4;
    cfg.max_step = 0.01;
    const twin::ODE23Solver solver(cfg);

    // Sweep 1: Slow quasi-steady-state sweep across sharp f1 ~ 0.99 Hz resonance
    {
        twin::LinearChirp::Params p1;
        p1.amplitude = 1.0;
        p1.f_start_hz = 0.75;
        p1.f_end_hz = 1.25;
        p1.duration_s = 800.0;  // k = 6.25e-4 Hz/s
        const twin::LinearChirp chirp1(p1);

        const auto adaptive1 = solver.integrate(
            plant, chirp1.as_input_function(), twin::Vec::Zero(4), 0.0, p1.duration_s);
        const auto uniform1 = twin::ODE23Solver::sample_uniform(
            adaptive1, 0.05, plant, chirp1.as_input_function());

        const auto u_sig = extract_channel(uniform1.u);
        const auto y_sig = extract_channel(uniform1.y);
        const auto peak1 = twin::ChirpAnalyzer::detect_resonance_peak(
            uniform1.t, u_sig, y_sig, chirp1, 0.80, 1.20, 4.0, 0.0088);

        EXPECT_NEAR(peak1.freq_hz, 0.99, 0.03 * 0.99);
        EXPECT_GT(peak1.mag_db, 28.0);
    }

    // Sweep 2: Second mode f2 ~ 6.28 Hz (duration allows startup 0.99 Hz transient to decay)
    {
        twin::LinearChirp::Params p2;
        p2.amplitude = 1.0;
        p2.f_start_hz = 3.5;
        p2.f_end_hz = 8.5;
        p2.duration_s = 180.0;  // k = 0.0278 Hz/s; t ~ 100 s (> 5*tau_1) at 6.28 Hz
        const twin::LinearChirp chirp2(p2);

        const auto adaptive2 = solver.integrate(
            plant, chirp2.as_input_function(), twin::Vec::Zero(4), 0.0, p2.duration_s);
        const auto uniform2 = twin::ODE23Solver::sample_uniform(
            adaptive2, 0.01, plant, chirp2.as_input_function());

        const auto u_sig = extract_channel(uniform2.u);
        const auto y_sig = extract_channel(uniform2.y);
        const auto peak2 = twin::ChirpAnalyzer::detect_resonance_peak(
            uniform2.t, u_sig, y_sig, chirp2, 5.2, 7.8, 5.0, 0.09);

        EXPECT_NEAR(peak2.freq_hz, 6.28, 0.03 * 6.28);
        EXPECT_NEAR(peak2.mag_linear, 0.14, 0.03);
        EXPECT_TRUE(peak2.sweep_check.quasi_steady_state_ok);
    }
}

}  // namespace
