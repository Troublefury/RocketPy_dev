"""Unit tests for the _Controller class."""

import pytest

from rocketpy.control.controller import _Controller


# ── Helper controller functions ──────────────────────────────────────────────


def controller_6_params(time, sr, sv, sh, ov, io):
    """Controller with 6 parameters (no sensors, no environment)."""
    return time


def controller_7_params(time, sr, sv, sh, ov, io, sensors):
    """Controller with 7 parameters (with sensors, no environment)."""
    return time


def controller_8_params(time, sr, sv, sh, ov, io, sensors, environment):
    """Controller with 8 parameters (with sensors and environment)."""
    return time


def controller_returns_none(time, sr, sv, sh, ov, io, sensors, environment):
    """Controller that returns None."""
    pass


def controller_bad_5_params(time, sr, sv, sh, ov):
    """Invalid: only 5 parameters."""
    return time


# ── Construction ─────────────────────────────────────────────────────────────


class TestControllerConstruction:
    def test_basic_creation_6_params(self):
        ctrl = _Controller(
            interactive_objects=[],
            controller_function=controller_6_params,
            sampling_rate=100,
        )
        assert ctrl.sampling_rate == 100
        assert ctrl.name == "Controller"
        assert ctrl.observed_variables == []

    def test_basic_creation_7_params(self):
        ctrl = _Controller(
            interactive_objects=[],
            controller_function=controller_7_params,
            sampling_rate=50,
        )
        assert ctrl.sampling_rate == 50

    def test_basic_creation_8_params(self):
        ctrl = _Controller(
            interactive_objects=[],
            controller_function=controller_8_params,
            sampling_rate=200,
            name="TestController",
        )
        assert ctrl.name == "TestController"

    def test_initial_observed_variables(self):
        ctrl = _Controller(
            interactive_objects=[],
            controller_function=controller_8_params,
            sampling_rate=100,
            initial_observed_variables=[0.0, 1.0],
        )
        assert ctrl.observed_variables == [[0.0, 1.0]]

    def test_invalid_param_count_raises(self):
        with pytest.raises(ValueError, match="6, 7, or 8 arguments"):
            _Controller(
                interactive_objects=[],
                controller_function=controller_bad_5_params,
                sampling_rate=100,
            )

    def test_interactive_objects_stored(self):
        objs = ["obj1", "obj2"]
        ctrl = _Controller(
            interactive_objects=objs,
            controller_function=controller_8_params,
            sampling_rate=10,
        )
        assert ctrl.interactive_objects == objs


# ── __call__ ─────────────────────────────────────────────────────────────────


class TestControllerCall:
    def test_call_appends_observed_variables(self):
        ctrl = _Controller(
            interactive_objects=[],
            controller_function=controller_8_params,
            sampling_rate=100,
        )
        ctrl(time=0.5, state_vector=[0] * 13, state_history=[], sensors=[], environment=None)
        assert len(ctrl.observed_variables) == 1
        assert ctrl.observed_variables[0] == 0.5

    def test_call_6_param_controller(self):
        ctrl = _Controller(
            interactive_objects=[],
            controller_function=controller_6_params,
            sampling_rate=100,
        )
        ctrl(time=1.0, state_vector=[0] * 13, state_history=[], sensors=[], environment=None)
        assert ctrl.observed_variables[-1] == 1.0

    def test_call_7_param_controller(self):
        ctrl = _Controller(
            interactive_objects=[],
            controller_function=controller_7_params,
            sampling_rate=100,
        )
        ctrl(time=2.0, state_vector=[0] * 13, state_history=[], sensors=[], environment=None)
        assert ctrl.observed_variables[-1] == 2.0

    def test_call_with_none_return_does_not_append(self):
        ctrl = _Controller(
            interactive_objects=[],
            controller_function=controller_returns_none,
            sampling_rate=100,
        )
        ctrl(time=0.1, state_vector=[0] * 13, state_history=[], sensors=[], environment=None)
        assert len(ctrl.observed_variables) == 0

    def test_multiple_calls_accumulate(self):
        ctrl = _Controller(
            interactive_objects=[],
            controller_function=controller_8_params,
            sampling_rate=100,
        )
        for t in [0.1, 0.2, 0.3]:
            ctrl(time=t, state_vector=[0] * 13, state_history=[], sensors=[], environment=None)
        assert len(ctrl.observed_variables) == 3


# ── __str__ ──────────────────────────────────────────────────────────────────


class TestControllerStr:
    def test_str_representation(self):
        ctrl = _Controller(
            interactive_objects=[],
            controller_function=controller_8_params,
            sampling_rate=100,
            name="MyCtrl",
        )
        s = str(ctrl)
        assert "MyCtrl" in s
        assert "100" in s


# ── info / all_info ──────────────────────────────────────────────────────────


class TestControllerInfo:
    def test_info(self, capsys):
        ctrl = _Controller(
            interactive_objects=[],
            controller_function=controller_8_params,
            sampling_rate=100,
            name="TestCtrl",
        )
        ctrl.info()
        captured = capsys.readouterr()
        assert len(captured.out) > 0

    def test_all_info(self, capsys):
        ctrl = _Controller(
            interactive_objects=[],
            controller_function=controller_8_params,
            sampling_rate=100,
        )
        ctrl.all_info()
        captured = capsys.readouterr()
        assert len(captured.out) > 0


# ── Serialization ────────────────────────────────────────────────────────────


class TestControllerSerialization:
    def test_to_dict_basic_keys(self):
        ctrl = _Controller(
            interactive_objects=[],
            controller_function=controller_8_params,
            sampling_rate=100,
            name="SerCtrl",
        )
        data = ctrl.to_dict()
        assert data["sampling_rate"] == 100
        assert data["name"] == "SerCtrl"
        assert "controller_function" in data

    def test_to_dict_no_pickle(self):
        ctrl = _Controller(
            interactive_objects=[],
            controller_function=controller_8_params,
            sampling_rate=100,
        )
        data = ctrl.to_dict(allow_pickle=False)
        assert data["controller_function"] == controller_8_params.__name__

    def test_to_dict_with_pickle(self):
        ctrl = _Controller(
            interactive_objects=[],
            controller_function=controller_8_params,
            sampling_rate=100,
        )
        data = ctrl.to_dict(allow_pickle=True)
        assert isinstance(data["controller_function"], str)

    def test_from_dict_roundtrip(self):
        ctrl = _Controller(
            interactive_objects=[],
            controller_function=controller_8_params,
            sampling_rate=100,
            name="RoundTrip",
            initial_observed_variables=[0.0],
        )
        data = ctrl.to_dict(allow_pickle=True)
        reconstructed = _Controller.from_dict(data)
        assert reconstructed.name == "RoundTrip"
        assert reconstructed.sampling_rate == 100

    def test_from_dict_with_unpickleable_function_string(self):
        data = {
            "interactive_objects": [],
            "controller_function": "not_a_real_hex_encoded_function",
            "sampling_rate": 50,
            "initial_observed_variables": None,
            "name": "FallbackCtrl",
        }
        # from_dict should handle TypeError/ValueError from hex decode
        # and pass the raw string through. This will fail at __init__
        # because the string isn't callable, but from_dict tries it.
        with pytest.raises((TypeError, ValueError, AttributeError)):
            _Controller.from_dict(data)

    def test_to_dict_interactive_objects_hash_list(self):
        ctrl = _Controller(
            interactive_objects=["a", "b"],
            controller_function=controller_8_params,
            sampling_rate=100,
        )
        data = ctrl.to_dict()
        assert "_interactive_objects_hash" in data
        assert isinstance(data["_interactive_objects_hash"], list)

    def test_to_dict_interactive_objects_hash_single(self):
        ctrl = _Controller(
            interactive_objects=42,
            controller_function=controller_8_params,
            sampling_rate=100,
        )
        data = ctrl.to_dict()
        assert "_interactive_objects_hash" in data
        assert isinstance(data["_interactive_objects_hash"], int)
