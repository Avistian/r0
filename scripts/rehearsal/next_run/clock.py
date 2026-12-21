"""Configuration shared by the independent timing checks and the second run."""

PEAK = dict(A=8e-4, B=1e-4, C=2e-5)
CLIP = dict(A=10, B=10, C=1)
FLOOR = 1e-7
TARGET = 64
VERSION = "tabiclv2-peaks-table-cosine-v2"

# Keep the short qualifications and their three published peaks reproducible.
RISING_VERSION = "rising-regression-cosine-v4"
REGRESSION_A_PEAK = 4e-4
REGRESSION_A_WARMUP = 1 / 3
