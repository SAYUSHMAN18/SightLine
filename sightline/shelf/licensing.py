"""Validation helpers for declared SPDX license expressions."""

from functools import lru_cache

from license_expression import ExpressionError, get_spdx_licensing


@lru_cache(maxsize=1)
def _spdx_licensing():
    return get_spdx_licensing()


def validate_spdx_expression(expression: str) -> None:
    try:
        parsed = _spdx_licensing().parse(expression, validate=True)
    except (ExpressionError, TypeError, ValueError) as exc:
        raise ValueError("license_spdx must be a valid SPDX license expression") from exc
    if parsed is None:
        raise ValueError("license_spdx must be a valid SPDX license expression")
