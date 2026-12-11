"""pyclsp: see README.md.

The same estimator is available in R (rclsp), Julia (CLSPModels.jl), MATLAB
(mclsp, mclspl2) and Stata (clsp, clspl2).
"""

__version__ = "5.1.2"

from .clsp import CLSP

__all__ = [
    "CLSP",
    "__version__"
]
