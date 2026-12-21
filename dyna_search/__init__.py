"""Compatibility imports for scripts and checkpoints created before AG-LNS."""
from importlib import import_module
import sys

from ag_lns import __version__

for _group, _modules in {
    "env": ("instance", "adjoint", "generators", "real_dem"),
    "models": ("features", "gnn", "lns_features", "lns_controller"),
    "solvers": ("absrr", "_numba_kernels", "baselines", "dyna_solver", "exact_milp",
                "feasibility", "lns_ops", "ag_lns"),
    "training": ("lns_ppo", "ppo"),
}.items():
    _pkg = import_module(f"ag_lns.{_group}")
    globals()[_group] = _pkg
    sys.modules[f"{__name__}.{_group}"] = _pkg
    for _mod in _modules:
        sys.modules[f"{__name__}.{_group}.{_mod}"] = import_module(f"ag_lns.{_group}.{_mod}")

solvers.dyna_lns = solvers.ag_lns
sys.modules[__name__ + ".solvers.dyna_lns"] = solvers.ag_lns
