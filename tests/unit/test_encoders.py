"""Unit tests for the _encoders module."""

import json
from datetime import datetime

import numpy as np
import pytest

from rocketpy._encoders import (
    RocketPyDecoder,
    RocketPyEncoder,
    get_class_from_signature,
    get_class_signature,
    remove_circular_references,
    set_minimal_flight_attributes,
)
from rocketpy.mathutils.function import Function


# ── RocketPyEncoder ──────────────────────────────────────────────────────────


class TestRocketPyEncoder:
    def test_encode_numpy_scalar(self):
        result = json.dumps(np.float64(3.14), cls=RocketPyEncoder)
        assert "3.14" in result

    def test_encode_numpy_int(self):
        result = json.dumps(np.int64(42), cls=RocketPyEncoder)
        assert result == "42"

    def test_encode_numpy_array(self):
        result = json.dumps(np.array([1, 2, 3]), cls=RocketPyEncoder)
        assert result == "[1, 2, 3]"

    def test_encode_datetime(self):
        dt = datetime(2024, 6, 15, 14)
        result = json.dumps(dt, cls=RocketPyEncoder)
        parsed = json.loads(result)
        assert parsed == [2024, 6, 15, 14]

    def test_encode_iterable(self):
        result = json.dumps({"val": range(3)}, cls=RocketPyEncoder)
        parsed = json.loads(result)
        assert parsed["val"] == [0, 1, 2]

    def test_encode_function_without_data(self):
        f = Function(lambda x: x**2)
        result = json.dumps(
            f, cls=RocketPyEncoder, include_function_data=False
        )
        assert isinstance(result, str)

    def test_encode_function_with_data(self):
        f = Function([[0, 0], [1, 1], [2, 4]])
        result = json.dumps(f, cls=RocketPyEncoder, include_function_data=True)
        parsed = json.loads(result)
        assert "signature" in parsed

    def test_encode_object_with_to_dict(self):
        f = Function([[0, 0], [1, 1]])
        result = json.dumps(f, cls=RocketPyEncoder)
        parsed = json.loads(result)
        assert "signature" in parsed

    def test_encoder_custom_options(self):
        encoder = RocketPyEncoder(
            include_outputs=True,
            include_function_data=True,
            discretize=True,
            allow_pickle=False,
        )
        assert encoder.include_outputs is True
        assert encoder.discretize is True
        assert encoder.allow_pickle is False


# ── RocketPyDecoder ──────────────────────────────────────────────────────────


class TestRocketPyDecoder:
    def test_decode_plain_object(self):
        data = '{"key": "value"}'
        result = json.loads(data, cls=RocketPyDecoder)
        assert result == {"key": "value"}

    def test_decode_object_with_signature(self):
        f = Function([[0, 0], [1, 1]])
        encoded = json.dumps(f, cls=RocketPyEncoder)
        decoded = json.loads(encoded, cls=RocketPyDecoder)
        assert isinstance(decoded, Function)

    def test_decode_invalid_signature_fallback(self):
        data = json.dumps(
            {
                "signature": {
                    "module": "nonexistent_module_xyz",
                    "name": "FakeClass",
                },
                "key": "val",
            }
        )
        result = json.loads(data, cls=RocketPyDecoder)
        assert isinstance(result, dict)
        assert result["key"] == "val"


# ── get_class_signature / get_class_from_signature ───────────────────────────


class TestClassSignature:
    def test_get_class_signature_basic(self):
        f = Function([[0, 0], [1, 1]])
        sig = get_class_signature(f)
        assert "module" in sig
        assert "name" in sig
        assert sig["name"] == "Function"
        assert "rocketpy" in sig["module"]

    def test_get_class_from_signature_roundtrip(self):
        f = Function([[0, 0], [1, 1]])
        sig = get_class_signature(f)
        cls = get_class_from_signature(sig)
        assert cls is Function

    def test_signature_hash_unhashable(self):
        class Unhashable:
            __hash__ = None

        obj = Unhashable()
        sig = get_class_signature(obj)
        assert "hash" not in sig


# ── remove_circular_references ───────────────────────────────────────────────


class TestRemoveCircularReferences:
    def test_removes_prints_and_plots(self):
        d = {"a": 1, "prints": "something", "plots": "something_else", "b": 2}
        result = remove_circular_references(d)
        assert "prints" not in result
        assert "plots" not in result
        assert result["a"] == 1
        assert result["b"] == 2

    def test_no_prints_plots(self):
        d = {"x": 10}
        result = remove_circular_references(d)
        assert result == {"x": 10}
