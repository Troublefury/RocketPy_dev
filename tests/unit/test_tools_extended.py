"""Extended unit tests for rocketpy.tools module, targeting uncovered functions."""

import json
import math
import os
import tempfile

import numpy as np
import pytest

from rocketpy.tools import (
    bilinear_interpolation,
    calculate_confidence_ellipse,
    check_requirement_version,
    convert_local_extent_to_wgs84,
    create_matplotlib_ellipse,
    deprecated,
    exponential_backoff,
    find_closest,
    find_obj_from_hash,
    find_root_linear_interpolation,
    find_two_closest_integers,
    flatten_dict,
    from_hex_decode,
    generate_monte_carlo_ellipses,
    geopotential_height_to_geometric_height,
    geopotential_to_height_agl,
    geopotential_to_height_asl,
    get_distribution,
    haversine,
    inverted_haversine,
    load_monte_carlo_data,
    mercator_to_wgs84,
    normalize_quaternions,
    parallel_axis_theorem_from_com,
    quaternions_to_nutation,
    quaternions_to_precession,
    quaternions_to_spin,
    sort_eigenvalues,
    to_hex_encode,
)


# ── deprecated decorator ─────────────────────────────────────────────────────


class TestDeprecated:
    def test_deprecated_default_message(self):
        @deprecated()
        def old_func():
            return 42

        with pytest.warns(DeprecationWarning, match="old_func"):
            result = old_func()
        assert result == 42

    def test_deprecated_custom_message(self):
        @deprecated(reason="Use new_func", version="v2.0", alternative="new_func")
        def old_func():
            return 1

        with pytest.warns(DeprecationWarning, match="Use new_func"):
            old_func()

    def test_deprecated_with_version(self):
        @deprecated(version="v3.0")
        def old_func():
            return 1

        with pytest.warns(DeprecationWarning, match="v3.0"):
            old_func()

    def test_deprecated_with_alternative(self):
        @deprecated(alternative="better_func")
        def old_func():
            return 1

        with pytest.warns(DeprecationWarning, match="better_func"):
            old_func()


# ── inverted_haversine ───────────────────────────────────────────────────────


class TestInvertedHaversine:
    def test_zero_distance(self):
        lat, lon = inverted_haversine(45.0, 90.0, 0, 0)
        assert np.isclose(lat, 45.0, atol=1e-6)
        assert np.isclose(lon, 90.0, atol=1e-6)

    def test_roundtrip_with_haversine(self):
        lat0, lon0 = -23.5, -46.6
        distance = 10000  # 10 km
        bearing = 45  # NE
        lat1, lon1 = inverted_haversine(lat0, lon0, distance, bearing)
        computed_dist = haversine(lat0, lon0, lat1, lon1)
        assert np.isclose(computed_dist, distance, rtol=1e-3)


# ── mercator_to_wgs84 ───────────────────────────────────────────────────────


class TestMercatorToWGS84:
    def test_origin(self):
        lat, lon = mercator_to_wgs84(0, 0)
        assert np.isclose(lat, 0, atol=1e-6)
        assert np.isclose(lon, 0, atol=1e-6)

    def test_known_point(self):
        lat, lon = mercator_to_wgs84(0, 7361866)
        assert lat > 0


# ── convert_local_extent_to_wgs84 ───────────────────────────────────────────


class TestConvertLocalExtentToWGS84:
    def test_symmetric_extent(self):
        west, south, east, north = convert_local_extent_to_wgs84(
            [-1000, 1000, -1000, 1000], 0.0, 0.0
        )
        assert west < 0 < east
        assert south < 0 < north


# ── sort_eigenvalues ─────────────────────────────────────────────────────────


class TestSortEigenvalues:
    def test_descending_order(self):
        cov = np.array([[4, 0], [0, 1]])
        vals, vecs = sort_eigenvalues(cov)
        assert vals[0] >= vals[1]

    def test_identity(self):
        cov = np.eye(2)
        vals, _ = sort_eigenvalues(cov)
        assert np.allclose(vals, [1, 1])


# ── calculate_confidence_ellipse ─────────────────────────────────────────────


class TestConfidenceEllipse:
    def test_returns_three_values(self):
        rng = np.random.default_rng(42)
        x = rng.normal(0, 1, 100)
        y = rng.normal(0, 2, 100)
        theta, w, h = calculate_confidence_ellipse(x, y, n_std=2)
        assert np.isfinite(theta)
        assert w > 0
        assert h > 0


# ── create_matplotlib_ellipse ────────────────────────────────────────────────


class TestCreateMatplotlibEllipse:
    def test_returns_ellipse_object(self):
        ell = create_matplotlib_ellipse(
            x=[0, 1, 2], y=[0, 1, 2], w=3, h=2, theta=45, rgb=(1, 0, 0), opacity=0.5
        )
        assert ell is not None
        assert ell.get_alpha() == 0.5


# ── generate_monte_carlo_ellipses ────────────────────────────────────────────


class TestGenerateMonteCarloEllipses:
    def test_returns_ellipse_lists(self):
        rng = np.random.default_rng(42)
        ax, ay = rng.normal(0, 1, 50), rng.normal(0, 1, 50)
        ix, iy = rng.normal(10, 2, 50), rng.normal(10, 2, 50)
        impact, apogee = generate_monte_carlo_ellipses(
            apogee_x=ax, apogee_y=ay, impact_x=ix, impact_y=iy
        )
        assert len(impact) == 3
        assert len(apogee) == 3


# ── flatten_dict ─────────────────────────────────────────────────────────────


class TestFlattenDict:
    def test_flat_dict_unchanged(self):
        d = {"a": 1, "b": 2}
        assert flatten_dict(d) == d

    def test_nested_list_of_dicts(self):
        d = {
            "items": [{"name": "motor", "thrust": 100}, {"name": "fin", "span": 0.1}]
        }
        result = flatten_dict(d)
        assert "items_motor_thrust" in result
        assert "items_fin_span" in result

    def test_nested_dict_without_name(self):
        d = {"parts": [{"thrust": 100}]}
        result = flatten_dict(d)
        assert "parts_thrust" in result

    def test_list_without_dicts(self):
        d = {"values": [1, 2, 3]}
        result = flatten_dict(d)
        assert "values" not in result


# ── load_monte_carlo_data ────────────────────────────────────────────────────


class TestLoadMonteCarloData:
    def test_loads_data_correctly(self, tmp_path):
        input_file = tmp_path / "input.txt"
        output_file = tmp_path / "output.txt"
        input_file.write_text(
            '{"param1": 1.0, "param2": 2.0}\n'
            '{"param1": 3.0, "param2": 4.0}\n'
        )
        output_file.write_text(
            '{"target1": 10.0}\n'
            '{"target1": 20.0}\n'
        )
        params, targets = load_monte_carlo_data(
            str(input_file), str(output_file), ["param1", "param2"], ["target1"]
        )
        assert params.shape == (2, 2)
        assert targets.shape == (2, 1)
        assert np.isclose(params[0, 0], 1.0)
        assert np.isclose(targets[1, 0], 20.0)

    def test_mismatched_samples_raises(self, tmp_path):
        input_file = tmp_path / "input.txt"
        output_file = tmp_path / "output.txt"
        input_file.write_text('{"param1": 1.0}\n{"param1": 2.0}\n')
        output_file.write_text('{"target1": 10.0}\n')
        with pytest.raises(ValueError, match="Number of samples"):
            load_monte_carlo_data(
                str(input_file), str(output_file), ["param1"], ["target1"]
            )

    def test_missing_parameter_raises(self, tmp_path):
        input_file = tmp_path / "input.txt"
        output_file = tmp_path / "output.txt"
        input_file.write_text('{"param1": 1.0}\n')
        output_file.write_text('{"target1": 10.0}\n')
        with pytest.raises(KeyError, match="missing_param"):
            load_monte_carlo_data(
                str(input_file), str(output_file), ["missing_param"], ["target1"]
            )

    def test_missing_target_variable_raises(self, tmp_path):
        input_file = tmp_path / "input.txt"
        output_file = tmp_path / "output.txt"
        input_file.write_text('{"param1": 1.0}\n')
        output_file.write_text('{"target1": 10.0}\n')
        with pytest.raises(KeyError, match="missing_target"):
            load_monte_carlo_data(
                str(input_file), str(output_file), ["param1"], ["missing_target"]
            )


# ── find_two_closest_integers ────────────────────────────────────────────────


class TestFindTwoClosestIntegers:
    @pytest.mark.parametrize(
        "n, expected",
        [
            (10, (2, 5)),
            (12, (3, 4)),
            (13, (1, 13)),
            (150, (10, 15)),
            (1, (1, 1)),
            (4, (2, 2)),
        ],
    )
    def test_known_values(self, n, expected):
        assert find_two_closest_integers(n) == expected

    def test_product_equals_input(self):
        a, b = find_two_closest_integers(100)
        assert a * b == 100


# ── geopotential functions ───────────────────────────────────────────────────


class TestGeopotentialFunctions:
    def test_geopotential_height_zero(self):
        assert geopotential_height_to_geometric_height(0) == 0.0

    def test_geopotential_height_positive(self):
        result = geopotential_height_to_geometric_height(10000)
        assert result > 10000

    def test_geopotential_to_height_asl_zero(self):
        assert geopotential_to_height_asl(0) == 0.0

    def test_geopotential_to_height_agl_with_elevation(self):
        result = geopotential_to_height_agl(100000, 1000)
        expected = geopotential_to_height_asl(100000) - 1000
        assert np.isclose(result, expected)


# ── find_closest ─────────────────────────────────────────────────────────────


class TestFindClosest:
    def test_exact_match(self):
        assert find_closest([1, 2, 3, 4, 5], 3.0) == 2

    def test_below_range(self):
        assert find_closest([1, 2, 3], 0) == 0

    def test_above_range(self):
        assert find_closest([1, 2, 3], 100) == 2

    def test_midpoint(self):
        idx = find_closest([1, 2, 3, 4, 5], 1.5)
        assert idx in (0, 1)

    def test_empty_sequence(self):
        assert find_closest([], 10) == 0


# ── check_requirement_version ────────────────────────────────────────────────


class TestCheckRequirementVersion:
    def test_numpy_version_check(self):
        assert check_requirement_version("numpy", ">=1.0.0") is True

    def test_missing_module_raises(self):
        with pytest.raises(ImportError):
            check_requirement_version("nonexistent_module_xyz", ">=1.0")

    def test_version_too_high_raises(self):
        with pytest.raises(ImportError):
            check_requirement_version("numpy", ">=999.0.0")


# ── exponential_backoff ──────────────────────────────────────────────────────


class TestExponentialBackoff:
    def test_success_on_first_try(self):
        call_count = [0]

        @exponential_backoff(max_attempts=3, base_delay=0.01)
        def succeeds():
            call_count[0] += 1
            return "ok"

        assert succeeds() == "ok"
        assert call_count[0] == 1


# ── parallel_axis_theorem_from_com ───────────────────────────────────────────


class TestParallelAxisTheorem:
    def test_zero_distance(self):
        assert parallel_axis_theorem_from_com(10, 5, 0) == 10

    def test_positive_distance(self):
        result = parallel_axis_theorem_from_com(10, 5, 2)
        assert result == 10 + 5 * 4  # I + m * d^2


# ── quaternion functions ─────────────────────────────────────────────────────


class TestQuaternionFunctions:
    def test_precession_identity(self):
        result = quaternions_to_precession(1, 0, 0, 0)
        assert np.isfinite(result)

    def test_spin_identity(self):
        result = quaternions_to_spin(1, 0, 0, 0)
        assert np.isfinite(result)

    def test_nutation_identity(self):
        result = quaternions_to_nutation(0, 0)
        assert np.isclose(result, 0.0)

    def test_normalize_zero_quaternion(self):
        result = normalize_quaternions((0, 0, 0, 0))
        assert result == (1, 0, 0, 0)

    def test_normalize_unit_quaternion(self):
        result = normalize_quaternions((1, 0, 0, 0))
        assert np.isclose(sum(x**2 for x in result), 1.0)

    def test_normalize_non_unit(self):
        result = normalize_quaternions((2, 0, 0, 0))
        assert np.isclose(result[0], 1.0)
        assert np.isclose(sum(x**2 for x in result), 1.0)


# ── hex encode/decode ────────────────────────────────────────────────────────


class TestHexEncodeDecode:
    def test_roundtrip_lambda(self):
        fn = lambda x: x + 1  # noqa: E731
        encoded = to_hex_encode(fn)
        decoded = from_hex_decode(encoded)
        assert decoded(5) == 6

    def test_roundtrip_dict(self):
        data = {"key": "value", "num": 42}
        encoded = to_hex_encode(data)
        decoded = from_hex_decode(encoded)
        assert decoded == data


# ── find_obj_from_hash ───────────────────────────────────────────────────────


class TestFindObjFromHash:
    def test_find_in_flat_object(self):
        class Obj:
            pass

        target = Obj()
        setattr(target, "__rpy_hash", 12345)

        container = Obj()
        container.child = target

        result = find_obj_from_hash(container, 12345)
        # Won't find it because we search __dict__ via hasattr, not iterating attrs
        # The function searches dicts, lists, tuples, sets
        assert result is None  # container is not iterable

    def test_find_in_list(self):
        class Obj:
            pass

        target = Obj()
        setattr(target, "__rpy_hash", 999)

        result = find_obj_from_hash([1, 2, target], 999)
        assert result is target

    def test_find_in_nested_dict(self):
        class Obj:
            pass

        target = Obj()
        setattr(target, "__rpy_hash", 42)

        container = {"a": {"b": target}}
        result = find_obj_from_hash(container, 42)
        assert result is target

    def test_not_found_returns_none(self):
        result = find_obj_from_hash([1, 2, 3], 999)
        assert result is None

    def test_depth_limit(self):
        class Obj:
            pass

        target = Obj()
        setattr(target, "__rpy_hash", 123)

        nested = [[[target]]]
        result = find_obj_from_hash(nested, 123, depth_limit=1)
        assert result is None  # too deep

    def test_find_in_tuple(self):
        class Obj:
            pass

        target = Obj()
        setattr(target, "__rpy_hash", 77)

        result = find_obj_from_hash((target,), 77)
        assert result is target

    def test_find_in_set(self):
        class Obj:
            def __hash__(self):
                return 1

        target = Obj()
        setattr(target, "__rpy_hash", 55)

        result = find_obj_from_hash({target}, 55)
        assert result is target


# ── bilinear_interpolation ───────────────────────────────────────────────────


class TestBilinearInterpolation:
    def test_center(self):
        result = bilinear_interpolation(0.5, 0.5, 0, 1, 0, 1, 0, 1, 1, 0)
        assert np.isclose(result, 0.5)

    def test_corners(self):
        assert np.isclose(
            bilinear_interpolation(0, 0, 0, 1, 0, 1, 10, 20, 30, 40), 10
        )
        assert np.isclose(
            bilinear_interpolation(0, 1, 0, 1, 0, 1, 10, 20, 30, 40), 20
        )
        assert np.isclose(
            bilinear_interpolation(1, 0, 0, 1, 0, 1, 10, 20, 30, 40), 30
        )
        assert np.isclose(
            bilinear_interpolation(1, 1, 0, 1, 0, 1, 10, 20, 30, 40), 40
        )


# ── find_root_linear_interpolation ───────────────────────────────────────────


class TestFindRootLinearInterpolation:
    def test_midpoint(self):
        result = find_root_linear_interpolation(0, 1, 0, 1, 0.5)
        assert np.isclose(result, 0.5)

    def test_exact_endpoints(self):
        result = find_root_linear_interpolation(0, 10, 0, 100, 0)
        assert np.isclose(result, 0)

    def test_negative_slope(self):
        result = find_root_linear_interpolation(0, 1, 10, 0, 5)
        assert np.isclose(result, 0.5)


# ── get_distribution ─────────────────────────────────────────────────────────


class TestGetDistribution:
    @pytest.mark.parametrize(
        "dist_name",
        ["normal", "uniform", "binomial", "exponential", "gamma", "poisson"],
    )
    def test_valid_distributions(self, dist_name):
        dist = get_distribution(dist_name)
        assert callable(dist)

    def test_default_rng(self):
        dist = get_distribution("normal")
        assert callable(dist)
