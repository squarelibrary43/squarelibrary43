"""Mini-LLaDA3: a small CPU recreation of LLaDA3.0 Self-Spec decoding."""

import os

# Small matrices run efficiently with a limited number of BLAS threads.
# Set these before NumPy is imported; existing user settings are preserved.
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_key, "2")

__all__ = ["data", "model", "train", "decode", "render"]
