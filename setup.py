#!/usr/bin/env python3
"""Minimal setup.py; package metadata is defined in pyproject.toml.

Builds the optional C Tanimoto kernel (``chemistry_agents.chemstore._tanimoto``).
If compilation fails (e.g., no C compiler available), installation continues
cleanly and ``chemstore.tanimoto`` falls back to its pure-NumPy implementation.
"""

from __future__ import annotations

import os
import sys
import warnings

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class OptionalBuildExt(build_ext):
    """Build C extensions when possible, degrading cleanly on compiler errors."""

    def build_extension(self, ext: Extension) -> None:
        try:
            super().build_extension(ext)
        except Exception as exc:
            warnings.warn(
                f"Optional C extension {ext.name!r} failed to compile ({exc}); "
                "falling back to portable NumPy implementation.",
                UserWarning,
            )


def _c_extensions() -> list[Extension]:
    if os.environ.get("CHEMISTRY_AGENTS_NO_C_EXT", "").lower() in {"1", "true", "yes"}:
        return []

    compile_args: list[str]
    if sys.platform == "win32":
        compile_args = ["/O2"]
    else:
        compile_args = ["-O3"]
        if os.environ.get("CHEMISTRY_AGENTS_NATIVE", "").lower() in {"1", "true", "yes"}:
            compile_args.append("-march=native")

    return [
        Extension(
            "chemistry_agents.chemstore._tanimoto",
            sources=["src/chemistry_agents/chemstore/_tanimoto.c"],
            extra_compile_args=compile_args,
        )
    ]


if __name__ == "__main__":
    setup(
        ext_modules=_c_extensions(),
        cmdclass={"build_ext": OptionalBuildExt},
    )
