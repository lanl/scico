import re
from inspect import getmembers
from typing import AnyStr

from docsutil import is_function_like, wrap_jax_callables

# Rewrite module names for certain functions imported into scico.numpy so that they are
# included in the docs for that module. While a bit messy to do so here rather than in a
# function run via app.connect, it is necessary (for some yet to be identified reason)
# to do it here to ensure that the relevant API docs include a table of functions.
#
# The selector must not be isfunction, which recognizes only Python functions: most of
# jax.numpy consists of jaxlib PjitFunction objects, and a few names are numpy dispatchers
# or jax ufuncs. Those were silently omitted from the scico.numpy docs, since autosummary
# lists a member only when its __module__ matches the module being documented, and an
# omitted member produces no diagnostic. is_function_like selects everything sphinx
# documents as a function, including the jax callables wrapped by wrap_jax_callables,
# so it matches the set that rewriting __module__ actually brings into the table.
import scico.numpy

for module in (scico.numpy, scico.numpy.fft, scico.numpy.linalg, scico.numpy.testing):
    # Must precede the loop below so that the docstring rewriting is applied to the
    # wrappers rather than to the jax callables they replace.
    wrap_jax_callables(module)
    for _, f in getmembers(module, is_function_like):
        # Rewrite module name so that function is included in docs
        f.__module__ = module.__name__
        f.__doc__ = re.sub(
            r"^:func:`([\w_]+)` wrapped to operate",
            r":obj:`jax.numpy.\1` wrapped to operate",
            str(f.__doc__),
            flags=re.M,
        )
        modname = ".".join(module.__name__.split(".")[1:])
        f.__doc__ = re.sub(
            r"^LAX-backend implementation of :func:`([\w_]+)`.",
            r"LAX-backend implementation of :obj:`%s.\1`." % modname,
            str(f.__doc__),
            flags=re.M,
        )
        # Improve formatting of jax.numpy warning
        f.__doc__ = re.sub(
            r"^\*\*\* This function is not yet implemented by jax.numpy, and will "
            r"raise NotImplementedError \*\*\*",
            "**WARNING**: This function is not yet implemented by jax.numpy, "
            " and will raise :exc:`NotImplementedError`.",
            f.__doc__,
            flags=re.M,
        )
        # Remove cross-references to section NEP35
        f.__doc__ = re.sub(":ref:`NEP 35 <NEP35>`", "NEP 35", f.__doc__, re.M)
        # Remove cross-reference to numpydoc style references section
        f.__doc__ = re.sub(r" \[(\d+)\]_", "", f.__doc__, flags=re.M)
        # Remove entire numpydoc references section
        f.__doc__ = re.sub(r"References\n----------\n.*\n", "", f.__doc__, flags=re.DOTALL)


# Fix various docstring formatting errors
scico.numpy.testing.break_cycles.__doc__ = re.sub(
    "calling gc.collect$",
    "calling gc.collect.\n\n",
    scico.numpy.testing.break_cycles.__doc__,
    flags=re.M,
)
scico.numpy.testing.break_cycles.__doc__ = re.sub(
    r" __del__\) inside", r"__del__\) inside", scico.numpy.testing.break_cycles.__doc__, flags=re.M
)
scico.numpy.testing.assert_raises_regex.__doc__ = re.sub(
    r"\*args,\n.*\*\*kwargs",
    "*args, **kwargs",
    scico.numpy.testing.assert_raises_regex.__doc__,
    flags=re.M,
)
scico.numpy.BlockArray.global_shards.__doc__ = re.sub(
    r"`Shard`s", r"`Shard`\ s", scico.numpy.BlockArray.global_shards.__doc__, flags=re.M
)


# Bind AnyStr in the module that scico.numpy.testing takes tempdir and temppath from.
#
# Neither function carries any annotation at run time, so sphinx_autodoc_typehints
# backfills its types from numpy/testing/_private/utils.pyi. That stub declares each as a
# series of @overload definitions, the first declaring no PEP 695 type parameters and the
# later ones declaring [AnyStr: (bytes, str)]. The extension collects the type parameters
# of the first overload only, while taking annotations from all of them, so AnyStr is
# resolved against the run-time module globals, where it does not exist, and four "Cannot
# resolve forward reference" warnings are reported. typing.AnyStr is TypeVar("AnyStr",
# bytes, str), exactly what the stub declares, so binding it here resolves the reference
# and renders the type correctly rather than merely silencing the warning.
#
# Remove once tox-dev/sphinx-autodoc-typehints#1167 is resolved and the fix has reached a
# release that docs/docs_requirements.txt requires. No version test is needed, and none
# should be added: releases before 3.14.0 do not read stub files at all, so the name is
# simply never looked up, and once the issue is fixed the extension binds the parameter in
# a scope that takes precedence over this module-level name. The assignment is inert in
# both cases. It is guarded only against numpy itself one day defining the name.
import numpy.testing._private.utils

if not hasattr(numpy.testing._private.utils, "AnyStr"):
    numpy.testing._private.utils.AnyStr = AnyStr
