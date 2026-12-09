"""Static AST & configuration compliance auditors for `fermata`.

Submodules are imported lazily so that ``python -m fermata.audit.static_compliance`` does not pre-import
the module it is about to execute (which would trigger a ``runpy`` RuntimeWarning).
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "check_source_for_gt_leaks",
    "check_source_for_task_hacks",
    "is_core_path",
    "load_dynamic_forbidden_task_catalog",
    "run_full_static_compliance_audit",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from fermata.audit import static_compliance

        return getattr(static_compliance, name)
    raise AttributeError(f"module 'fermata.audit' has no attribute {name!r}")
