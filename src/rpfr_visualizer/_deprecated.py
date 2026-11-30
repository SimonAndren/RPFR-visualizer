"""Old β names kept working after the rename to RPFR.

The papers call the reduced partition function ratio RPFR and never β, so the
package does too. The names it used before (``SiteRecord.beta``, ``beta_at``,
``interpolate_beta``, ...) still work: each one warns with
:class:`DeprecationWarning` and forwards to its RPFR name.
"""

from __future__ import annotations

import functools
import warnings
from collections.abc import Callable, Mapping
from typing import Any, TypeVar

T = TypeVar("T")


def warn_renamed(old: str, new: str, *, stacklevel: int = 3) -> None:
    """Warn that *old* is a deprecated name for *new*."""
    warnings.warn(
        f"{old} is deprecated; use {new} (RPFR, as in the papers).",
        DeprecationWarning,
        stacklevel=stacklevel,
    )


def _alias_property(cls_name: str, old: str, new: str) -> property:
    def getter(self: Any) -> Any:
        warn_renamed(f"{cls_name}.{old}", f"{cls_name}.{new}")
        return getattr(self, new)

    def setter(self: Any, value: Any) -> None:
        warn_renamed(f"{cls_name}.{old}", f"{cls_name}.{new}")
        setattr(self, new, value)

    return property(getter, setter, doc=f"Deprecated alias of :attr:`{new}`.")


def renamed_fields(mapping: Mapping[str, str]) -> Callable[[type[T]], type[T]]:
    """Class decorator: old attribute and keyword names that forward to new ones.

    Apply it above ``@dataclass``. Each old name becomes a property that reads
    and writes the new field, and the constructor accepts the old keyword.
    """

    def decorate(cls: type[T]) -> type[T]:
        for old, new in mapping.items():
            setattr(cls, old, _alias_property(cls.__name__, old, new))

        original_init = cls.__init__  # type: ignore[misc]

        @functools.wraps(original_init)
        def __init__(self: Any, *args: Any, **kwargs: Any) -> None:
            for old, new in mapping.items():
                if old in kwargs:
                    warn_renamed(f"{cls.__name__}({old}=...)", f"{cls.__name__}({new}=...)")
                    if new in kwargs:
                        raise TypeError(f"Pass {new}= only, not both {old}= and {new}=.")
                    kwargs[new] = kwargs.pop(old)
            original_init(self, *args, **kwargs)

        cls.__init__ = __init__  # type: ignore[misc]
        return cls

    return decorate


def renamed_method(old: str, new: str) -> Callable[..., Any]:
    """A method named *old* that warns and calls the method named *new*."""

    def method(self: Any, *args: Any, **kwargs: Any) -> Any:
        warn_renamed(f"{type(self).__name__}.{old}()", f"{type(self).__name__}.{new}()")
        return getattr(self, new)(*args, **kwargs)

    method.__name__ = old
    method.__doc__ = f"Deprecated alias of :meth:`{new}`."
    return method


def renamed_function(
    old: str, func: Callable[..., T], *, kwargs: Mapping[str, str] | None = None
) -> Callable[..., T]:
    """A function named *old* that warns and calls *func*.

    *kwargs* maps old keyword names to the new ones *func* takes.
    """
    renames = dict(kwargs or {})

    @functools.wraps(func)
    def wrapper(*args: Any, **kw: Any) -> T:
        warn_renamed(f"{old}()", f"{func.__name__}()")
        for old_kw, new_kw in renames.items():
            if old_kw in kw:
                kw[new_kw] = kw.pop(old_kw)
        return func(*args, **kw)

    wrapper.__name__ = old
    wrapper.__qualname__ = old
    wrapper.__doc__ = f"Deprecated alias of :func:`{func.__name__}`."
    return wrapper


def module_getattr(module: str, aliases: Mapping[str, tuple[str, Any]]) -> Callable[[str], Any]:
    """A module ``__getattr__`` serving deprecated names.

    *aliases* maps each old name to ``(new_name, object)``.
    """

    def __getattr__(name: str) -> Any:
        if name in aliases:
            new, obj = aliases[name]
            warn_renamed(f"{module}.{name}", f"{module}.{new}")
            return obj
        raise AttributeError(f"module {module!r} has no attribute {name!r}")

    return __getattr__


__all__ = [
    "module_getattr",
    "renamed_fields",
    "renamed_function",
    "renamed_method",
    "warn_renamed",
]
