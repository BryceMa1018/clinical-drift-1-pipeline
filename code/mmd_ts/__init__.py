"""mmd_ts -- two-sample MMD tests for ragged longitudinal (trajectory) data.

The unit of observation is a *trajectory*, not an hour. Each patient contributes one
sample: a variable-length, multivariate time series. MMD only needs a positive-definite
kernel on the sample space, so no fixed-length vectorisation is required; the default
kernel is the squared-exponential kernel on ``L2_w([0, T*])``, which is characteristic
and therefore yields a consistent test.

Quickstart
----------
>>> from mmd_ts import DriftTester, from_long_frame
>>> ref = from_long_frame(df_ref, VALUE_COLS, "subject_id", "stay_id", "hour")
>>> tgt = from_long_frame(df_tgt, VALUE_COLS, "subject_id", "stay_id", "hour")
>>> tester = DriftTester(kernel="l2", window=48.0, n_perm=2000, seed=0)
>>> result = tester.compare(ref, tgt)
>>> result.p_value
"""

from .data import Patients, from_arrays, from_long_frame
from .kernels import bag_kernel, flat_kernel, l2_kernel
from .localize import localize_variables, localize_windows
from .multiple import max_t_adjust
from .test import DriftResult, DriftTester, mmd2_from_gram

__version__ = "0.1.0"

__all__ = [
    "Patients",
    "from_arrays",
    "from_long_frame",
    "l2_kernel",
    "bag_kernel",
    "flat_kernel",
    "DriftTester",
    "DriftResult",
    "mmd2_from_gram",
    "localize_variables",
    "localize_windows",
    "max_t_adjust",
]
