"""Shared version identities for linear task controls and executable signals."""

from r0.modules.priors.lib import row_chunks

WIDE_LINEAR = "linear-production-v2"
LINEAR_SIGNALS = ("linear-v1", "linear-production-v1", WIDE_LINEAR, row_chunks.VERSION)
LINEAR_CONTROLS = (*LINEAR_SIGNALS, "tabicl-large-row-carrier-v1")
