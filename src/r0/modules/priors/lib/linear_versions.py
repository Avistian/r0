"""Shared version identities for linear task controls and executable signals."""

CHUNKED_LINEAR = "linear-row-chunked-v1"
WIDE_LINEAR = "linear-production-v2"
FP32_LINEAR = "linear-fp32-v1"
LINEAR_SIGNALS = ("linear-v1", "linear-production-v1", WIDE_LINEAR, CHUNKED_LINEAR, FP32_LINEAR)
LINEAR_CONTROLS = (*LINEAR_SIGNALS, "tabicl-large-row-carrier-v1")
