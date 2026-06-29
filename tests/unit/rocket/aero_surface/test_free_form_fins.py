"""Unit tests for the FreeFormFins class."""

import warnings

import numpy as np
import pytest

from rocketpy.rocket.aero_surface.fins.free_form_fins import FreeFormFins


# ── Fixtures ─────────────────────────────────────────────────────────────────


@pytest.fixture
def simple_rectangular_fins():
    """Rectangular free-form fin: root chord = 0.12, span = 0.1."""
    return FreeFormFins(
        n=4,
        shape_points=[(0, 0), (0, 0.1), (0.12, 0.1), (0.12, 0)],
        rocket_radius=0.0635,
        name="rectangular_fins",
    )


@pytest.fixture
def triangular_fins():
    """Triangular free-form fin: root chord = 0.12, span = 0.1."""
    return FreeFormFins(
        n=3,
        shape_points=[(0, 0), (0.06, 0.1), (0.12, 0)],
        rocket_radius=0.0635,
        name="triangular_fins",
    )


@pytest.fixture
def calisto_free_form():
    """Calisto-like trapezoidal shape expressed as free-form."""
    return FreeFormFins(
        n=4,
        shape_points=[(0, 0), (0.08, 0.1), (0.12, 0.1), (0.12, 0)],
        rocket_radius=0.0635,
        name="calisto_freeform",
    )


# ── Construction & Validation ────────────────────────────────────────────────


class TestFreeFormFinsConstruction:
    def test_basic_creation(self, simple_rectangular_fins):
        fins = simple_rectangular_fins
        assert fins.n == 4
        assert fins.name == "rectangular_fins"
        assert fins.rocket_radius == 0.0635

    def test_root_chord_computed(self, simple_rectangular_fins):
        assert np.isclose(simple_rectangular_fins.root_chord, 0.12, atol=1e-6)

    def test_span_computed(self, simple_rectangular_fins):
        assert np.isclose(simple_rectangular_fins.span, 0.1, atol=1e-6)

    def test_cant_angle_default_zero(self, simple_rectangular_fins):
        assert simple_rectangular_fins.cant_angle == 0

    def test_cant_angle_custom(self):
        fins = FreeFormFins(
            n=4,
            shape_points=[(0, 0), (0, 0.1), (0.12, 0.1), (0.12, 0)],
            rocket_radius=0.0635,
            cant_angle=5.0,
        )
        assert fins.cant_angle == 5.0

    def test_tiny_area_raises(self):
        with pytest.raises(ValueError, match="Fin area is too small"):
            FreeFormFins(
                n=3,
                shape_points=[(0, 0), (0.0000001, 0.0000001), (0.0000002, 0)],
                rocket_radius=0.0635,
            )

    def test_jagged_shape_warns(self):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            FreeFormFins(
                n=4,
                shape_points=[
                    (0, 0),
                    (0.02, 0.1),
                    (0.04, 0.05),  # dip -> jagged
                    (0.06, 0.08),  # rise after dip
                    (0.08, 0),
                ],
                rocket_radius=0.0635,
            )
            jagged_warnings = [x for x in w if "Jagged" in str(x.message)]
            assert len(jagged_warnings) >= 1


# ── Geometrical Parameters ───────────────────────────────────────────────────


class TestGeometricalParameters:
    def test_fin_area_rectangular(self, simple_rectangular_fins):
        expected_area = 0.12 * 0.1  # width * height
        assert np.isclose(simple_rectangular_fins.Af, expected_area, rtol=0.05)

    def test_aspect_ratio_rectangular(self, simple_rectangular_fins):
        expected_ar = 2 * 0.1**2 / simple_rectangular_fins.Af
        assert np.isclose(simple_rectangular_fins.AR, expected_ar, rtol=0.05)

    def test_tau(self, simple_rectangular_fins):
        expected_tau = (0.1 + 0.0635) / 0.0635
        assert np.isclose(simple_rectangular_fins.tau, expected_tau, rtol=1e-3)

    def test_lift_interference_factor(self, simple_rectangular_fins):
        tau = simple_rectangular_fins.tau
        expected = 1 + 1 / tau
        assert np.isclose(
            simple_rectangular_fins.lift_interference_factor, expected, rtol=1e-3
        )

    def test_gamma_c_is_finite(self, calisto_free_form):
        assert np.isfinite(calisto_free_form.gamma_c)

    def test_mac_length_positive(self, calisto_free_form):
        assert calisto_free_form.mac_length > 0

    def test_mac_lead_non_negative(self, calisto_free_form):
        assert calisto_free_form.mac_lead >= 0

    def test_yma_within_span(self, calisto_free_form):
        assert 0 <= calisto_free_form.Yma <= calisto_free_form.span

    def test_roll_geometrical_constant_positive(self, calisto_free_form):
        assert calisto_free_form.roll_geometrical_constant > 0

    def test_roll_forcing_interference_factor_positive(self, calisto_free_form):
        assert calisto_free_form.roll_forcing_interference_factor > 0

    def test_roll_damping_interference_factor_positive(self, calisto_free_form):
        assert calisto_free_form.roll_damping_interference_factor > 0

    def test_triangular_area(self, triangular_fins):
        expected_area = 0.5 * 0.12 * 0.1
        assert np.isclose(triangular_fins.Af, expected_area, rtol=0.15)


# ── Center of Pressure ───────────────────────────────────────────────────────


class TestCenterOfPressure:
    def test_cpx_zero(self, calisto_free_form):
        assert calisto_free_form.cpx == 0

    def test_cpy_zero(self, calisto_free_form):
        assert calisto_free_form.cpy == 0

    def test_cpz_positive(self, calisto_free_form):
        assert calisto_free_form.cpz > 0

    def test_cp_is_tuple_of_three(self, calisto_free_form):
        assert len(calisto_free_form.cp) == 3

    def test_cpz_equals_mac_lead_plus_quarter_mac(self, calisto_free_form):
        expected = calisto_free_form.mac_lead + 0.25 * calisto_free_form.mac_length
        assert np.isclose(calisto_free_form.cpz, expected, rtol=1e-6)


# ── Shape Evaluation ─────────────────────────────────────────────────────────


class TestEvaluateShape:
    def test_shape_vec_created(self, calisto_free_form):
        assert hasattr(calisto_free_form, "shape_vec")
        assert len(calisto_free_form.shape_vec) == 2

    def test_shape_vec_x_values(self, calisto_free_form):
        xs = calisto_free_form.shape_vec[0]
        expected_xs = np.array([0, 0.08, 0.12, 0.12])
        np.testing.assert_allclose(xs, expected_xs, atol=1e-6)

    def test_shape_vec_y_values(self, calisto_free_form):
        ys = calisto_free_form.shape_vec[1]
        expected_ys = np.array([0, 0.1, 0.1, 0])
        np.testing.assert_allclose(ys, expected_ys, atol=1e-6)


# ── Serialization (to_dict / from_dict) ──────────────────────────────────────


class TestSerialization:
    def test_to_dict_has_shape_points(self, calisto_free_form):
        data = calisto_free_form.to_dict()
        assert "shape_points" in data

    def test_to_dict_include_outputs(self, calisto_free_form):
        data = calisto_free_form.to_dict(include_outputs=True)
        for key in ("Af", "AR", "gamma_c", "Yma", "mac_length", "mac_lead"):
            assert key in data

    def test_from_dict_roundtrip(self, calisto_free_form):
        data = calisto_free_form.to_dict()
        reconstructed = FreeFormFins.from_dict(data)
        assert reconstructed.n == calisto_free_form.n
        assert reconstructed.name == calisto_free_form.name
        assert np.isclose(reconstructed.Af, calisto_free_form.Af, rtol=1e-4)
        assert np.isclose(reconstructed.cpz, calisto_free_form.cpz, rtol=1e-4)

    def test_from_dict_preserves_shape_points(self, calisto_free_form):
        data = calisto_free_form.to_dict()
        reconstructed = FreeFormFins.from_dict(data)
        assert reconstructed.shape_points == calisto_free_form.shape_points


# ── Info / All-Info ───────────────────────────────────────────────────────────


class TestInfoMethods:
    def test_info_runs(self, calisto_free_form, capsys):
        calisto_free_form.info()
        captured = capsys.readouterr()
        assert len(captured.out) > 0

    def test_all_info_runs(self, calisto_free_form):
        calisto_free_form.all_info()


# ── Edge Cases ────────────────────────────────────────────────────────────────


class TestEdgeCases:
    def test_horizontal_segment(self):
        """Shape with a horizontal segment at the tip."""
        fins = FreeFormFins(
            n=4,
            shape_points=[(0, 0), (0, 0.1), (0.04, 0.1), (0.12, 0.1), (0.12, 0)],
            rocket_radius=0.0635,
        )
        assert fins.Af > 0
        assert fins.cpz > 0

    def test_minimum_three_fins(self):
        """Should still work with n=3 (minimum for most rockets)."""
        fins = FreeFormFins(
            n=3,
            shape_points=[(0, 0), (0.06, 0.1), (0.12, 0)],
            rocket_radius=0.05,
        )
        assert fins.n == 3
        assert fins.Af > 0
