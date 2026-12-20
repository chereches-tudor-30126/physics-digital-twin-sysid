#include "twin/types.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <memory>

namespace {

// Minimal concrete 1st-order RC low-pass plant to validate IDynamicalPlant polymorphism.
class FirstOrderRCPlant final : public twin::IDynamicalPlant {
public:
    explicit FirstOrderRCPlant(double tau_s) : tau_(tau_s) {}

    [[nodiscard]] int state_dim() const override { return 1; }
    [[nodiscard]] int input_dim() const override { return 1; }
    [[nodiscard]] int output_dim() const override { return 1; }

    [[nodiscard]] twin::Vec rhs(double /*t*/, const twin::Vec& x, const twin::Vec& u) const override {
        twin::Vec dx(1);
        dx(0) = (u(0) - x(0)) / tau_;
        return dx;
    }

    [[nodiscard]] twin::Vec output(double /*t*/, const twin::Vec& x, const twin::Vec& /*u*/) const override {
        return x;
    }

    [[nodiscard]] std::string name() const override { return "FirstOrderRCPlant"; }

private:
    double tau_;
};

TEST(TypesTest, PhysicalAndUnitConversionsAreExact) {
    EXPECT_NEAR(twin::constants::hz_to_rad_s(1.0), twin::constants::two_pi, 1.0e-12);
    EXPECT_NEAR(twin::constants::rad_s_to_hz(twin::constants::two_pi), 1.0, 1.0e-12);
    EXPECT_NEAR(twin::constants::mag_to_db(10.0), 20.0, 1.0e-12);
    EXPECT_NEAR(twin::constants::db_to_mag(-20.0), 0.1, 1.0e-12);
    EXPECT_NEAR(twin::constants::mag_to_db(0.0), 20.0 * std::log10(twin::constants::db_floor), 1.0e-12);
}

TEST(TypesTest, SolverConfigValidationDetectsInvalidParameters) {
    twin::SolverConfig cfg;
    EXPECT_TRUE(cfg.is_valid());

    twin::SolverConfig bad_tol = cfg;
    bad_tol.abs_tol = 0.0;
    EXPECT_FALSE(bad_tol.is_valid());

    twin::SolverConfig bad_rel = cfg;
    bad_rel.rel_tol = -1.0e-4;
    EXPECT_FALSE(bad_rel.is_valid());

    twin::SolverConfig bad_step_bounds = cfg;
    bad_step_bounds.min_step = 1.0;
    bad_step_bounds.max_step = 0.1;
    EXPECT_FALSE(bad_step_bounds.is_valid());

    twin::SolverConfig bad_safety = cfg;
    bad_safety.safety_factor = 1.0;
    EXPECT_FALSE(bad_safety.is_valid());
}

TEST(TypesTest, SolverStatsAndTrajectoryHelpersWork) {
    twin::SolverStats stats;
    EXPECT_EQ(stats.total_steps(), 0U);
    EXPECT_DOUBLE_EQ(stats.acceptance_rate(), 1.0);

    stats.accepted_steps = 90;
    stats.rejected_steps = 10;
    EXPECT_EQ(stats.total_steps(), 100U);
    EXPECT_DOUBLE_EQ(stats.acceptance_rate(), 0.9);

    twin::Trajectory traj;
    EXPECT_TRUE(traj.empty());
    traj.reserve(4);
    traj.t.push_back(0.0);
    traj.x.push_back(twin::Vec::Zero(2));
    traj.dxdt.push_back(twin::Vec::Zero(2));
    traj.u.push_back(twin::Vec::Zero(1));
    traj.y.push_back(twin::Vec::Zero(1));
    EXPECT_FALSE(traj.empty());
    EXPECT_EQ(traj.size(), 1U);

    traj.clear();
    EXPECT_TRUE(traj.empty());
    EXPECT_EQ(traj.size(), 0U);
}

TEST(TypesTest, PolymorphicPlantEvaluatesDynamicsAndOutputs) {
    std::unique_ptr<twin::IDynamicalPlant> plant = std::make_unique<FirstOrderRCPlant>(0.5);
    EXPECT_EQ(plant->state_dim(), 1);
    EXPECT_EQ(plant->input_dim(), 1);
    EXPECT_EQ(plant->output_dim(), 1);
    EXPECT_EQ(plant->name(), "FirstOrderRCPlant");

    twin::Vec x = twin::Vec::Constant(1, 0.25);
    twin::Vec u = twin::Vec::Constant(1, 1.0);

    const twin::Vec dx = plant->rhs(0.0, x, u);
    const twin::Vec y = plant->output(0.0, x, u);

    EXPECT_NEAR(dx(0), 1.5, 1.0e-12);
    EXPECT_NEAR(y(0), 0.25, 1.0e-12);
}

}  // namespace
