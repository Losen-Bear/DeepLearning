"""Check the derivative of sum(output * seed) for small NumPy examples."""

import numpy as np


def check_gradients(op, inputs, seeds, *, attrs=None, eps=1e-6, atol=1e-6, rtol=1e-4):
    """Raise on a mismatch and report the largest absolute error per float input."""
    arrays = tuple(np.array(value, copy=True) for value in inputs)
    attrs = {} if attrs is None else attrs
    outputs, cache = op.forward(arrays, attrs=attrs)
    if len(outputs) != len(seeds) or any(
        np.shape(output) != np.shape(seed) for output, seed in zip(outputs, seeds)
    ):
        raise ValueError("Supply one same-shape seed for every output")
    analytical = op.backward(cache, seeds)
    if len(analytical) != len(arrays):
        raise AssertionError("Expected one gradient entry per input")

    def objective(values):
        result, _ = op.forward(values, attrs=attrs)
        return sum(float(np.sum(out * seed)) for out, seed in zip(result, seeds))

    errors = {}
    for number, array in enumerate(arrays):
        if array.dtype.kind != "f":
            if analytical[number] is not None:
                raise AssertionError(f"input {number} is not differentiable")
            continue
        if array.dtype != np.float64:
            raise TypeError("Use float64 inputs for finite differences")
        numeric = np.empty_like(array)
        perturbed = array.copy()
        values = list(arrays)
        values[number] = perturbed
        for index in np.ndindex(array.shape):
            perturbed[index] = array[index] + eps
            positive = objective(tuple(values))
            perturbed[index] = array[index] - eps
            negative = objective(tuple(values))
            perturbed[index] = array[index]
            numeric[index] = (positive - negative) / (2 * eps)
        if analytical[number] is None:
            raise AssertionError(f"input {number}: no gradient was returned")
        computed = np.asarray(analytical[number])
        if computed.shape != numeric.shape:
            raise AssertionError(f"input {number}: gradient shape differs from input")
        np.testing.assert_allclose(
            computed,
            numeric,
            atol=atol,
            rtol=rtol,
            equal_nan=False,
            err_msg=f"input {number}",
        )
        errors[number] = float(np.max(np.abs(computed - numeric), initial=0))
    return errors
