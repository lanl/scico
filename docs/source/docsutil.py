# -*- coding: utf-8 -*-
# Copyright (C) 2021-2023 by SCICO Developers
# All rights reserved. BSD 3-clause License.
# This file is part of the SCICO package. Details of the copyright and
# user license can be found in the 'LICENSE' file distributed with the
# package.


"""Utilities for building docs."""

import functools
import importlib
import inspect
import os
import pkgutil
import sys
from glob import glob
from runpy import run_path


def run_conf_files(vardict=None, path=None):
    """Execute Python files in conf directory.

    Args:
        vardict: Dictionary into which variable names should be inserted.
            Defaults to empty dict.
        path: Path to conf directory. Defaults to path to this module.

    Returns:
        A dict populated with variables defined during execution of the
        configuration files.
    """
    if vardict is None:
        vardict = {}
    if path is None:
        path = os.path.dirname(__file__)

    files = os.path.join(path, "conf", "*.py")
    for f in sorted(glob(files)):
        conf = run_path(f, init_globals=vardict)
        for k, v in conf.items():
            if len(k) >= 4 and k[0:2] == "__" and k[-2:] == "__":  # ignore __<name>__ variables
                continue
            vardict[k] = v
    return vardict


def package_classes(package):
    """Get a list of classes in a package.

    Return a list of qualified names of classes in the specified
    package. Classes in modules with names beginning with an "_" are
    omitted, as are classes whose internal module name record is not
    the same as the module in which they are found (i.e. indicating
    that they have been imported from elsewhere).

    Args:
        package: Reference to package for which classes are to be listed
          (not package name string).

    Returns:
        A list of qualified names of classes in the specified package.
    """

    classes = []
    # Iterate over modules in package
    for importer, modname, _ in pkgutil.walk_packages(
        path=package.__path__, prefix=(package.__name__ + "."), onerror=lambda x: None
    ):
        # Skip modules whose names begin with a "_"
        if modname.split(".")[-1][0] == "_":
            continue
        importlib.import_module(modname)
        # Iterate over module members
        for name, obj in inspect.getmembers(sys.modules[modname]):
            if inspect.isclass(obj):
                # Get internal module name of class for comparison with working module name
                try:
                    objmodname = getattr(sys.modules[modname], obj.__name__).__module__
                except Exception:
                    objmodname = None
                if objmodname == modname:
                    classes.append(modname + "." + obj.__name__)

    return classes


def get_text_indentation(text, skiplines=0):
    """Compute the leading whitespace indentation in a block of text.

    Args:
        text: A block of text as a string.

    Returns:
        Indentation length.
    """
    min_indent = len(text)
    lines = text.splitlines()
    if len(lines) > skiplines:
        lines = lines[skiplines:]
    else:
        return None
    for line in lines:
        if len(line) > 0:
            indent = len(line) - len(line.lstrip())
            if indent < min_indent:
                min_indent = indent
    return min_indent


def add_text_indentation(text, indent):
    """Insert leading whitespace into a block of text.

    Args:
        text: A block of text as a string.
        indent: Number of leading spaces to insert on each line.

    Returns:
        Text with additional indentation.
    """
    lines = text.splitlines()
    for n, line in enumerate(lines):
        if len(line) > 0:
            lines[n] = (" " * indent) + line
    return "\n".join(lines)


def insert_inheritance_diagram(clsqname, parts=None, default_nparts=2):
    """Insert an inheritance diagram into a class docstring.

    No action is taken for classes without a base clase, and for classes
    without a docstring.

    Args:
        clsqname: Qualified name (i.e. including module name path) of class.
        parts: A dict mapping qualified class names to custom values for
          the ":parts:" directive.
        default_nparts: Default value for the ":parts:" directive.
    """

    # Extract module name and class name from qualified class name
    clspth = clsqname.split(".")
    modname = ".".join(clspth[0:-1])
    clsname = clspth[-1]
    # Get reference to class
    cls = getattr(sys.modules[modname], clsname)
    # Return immediately if class has no base classes
    if getattr(cls, "__bases__") == (object,):
        return
    # Get current docstring
    docstr = getattr(cls, "__doc__")
    # Return immediately if class has no docstring
    if docstr is None:
        return
    # Use class-specific parts or default parts directive value
    if parts and clsqname in parts:
        nparts = parts[clsqname]
    else:
        nparts = default_nparts
    # Split docstring into individual lines
    lines = docstr.splitlines()
    # Return immediately if there are no lines
    if not lines:
        return
    # Cut leading whitespace lines
    n = 0
    for n, line in enumerate(lines):
        if line != "":
            break
    lines = lines[n:]
    # Define inheritance diagram insertion text
    idstr = f"""

    .. inheritance-diagram:: {clsname}
       :parts: {nparts}


    """
    docstr_indent = get_text_indentation(docstr, skiplines=1)
    if docstr_indent is not None and docstr_indent > 4:
        idstr = add_text_indentation(idstr, docstr_indent - 4)
    # Insert inheritance diagram after summary line and whitespace line following it
    lines.insert(2, idstr)
    # Construct new docstring and attach it to the class
    extdocstr = "\n".join(lines)
    setattr(cls, "__doc__", extdocstr)


class TypehintsFormatter:
    """Custom type hint formatter for :mod:`sphinx_autodoc_typehints`.

    A callable class is used rather than a function because
    :mod:`sphinx` discards unpicklable configuration values (which
    includes all functions) when caching the build environment, which
    both generates a warning and forces a full rebuild on every run (see
    `sphinx.config.is_serializable`). An instance of this class holds no
    state, and is therefore trivially picklable.

    This class can be deleted, and ``typehints_formatter`` assigned a
    plain function again, once the lower bound on
    ``sphinx-autodoc-typehints`` in ``docs/docs_requirements.txt``
    reaches **3.15.0**. That release added an internal
    ``_CachedCallable`` wrapper which compares the configured callable
    by its source text, so that a function no longer defeats the cache.
    The bound is not raised here because 3.15.0 requires
    ``sphinx >= 9.1`` and Python >= 3.12, while scico itself supports
    Python >= 3.11.
    """

    # Cached on the class rather than on instances so that instances
    # remain trivially picklable.
    _markup_dict = None

    def __eq__(self, other):
        # Required so that sphinx does not consider the configuration
        # value to have changed when comparing the cached instance with a
        # newly-constructed one.
        return isinstance(other, self.__class__)

    def __hash__(self):
        return hash(self.__class__)

    def __repr__(self):
        # Required so that the build environment cache is not invalidated on
        # every run. sphinx_autodoc_typehints wraps this object in a
        # _CachedCallable, which detects changes between builds by comparing
        # inspect.getsource of the wrapped callable, falling back to its repr
        # when the source is unavailable, as it is for an instance. Sphinx in
        # turn compares configuration values by their string representation
        # (see sphinx.util._serialise.stable_str), so the default repr, which
        # includes the id of the instance, would differ on every run and force
        # a full rebuild.
        return f"{self.__class__.__name__}()"

    @classmethod
    def _markup(cls):
        if cls._markup_dict is not None:
            return cls._markup_dict

        from typing import Optional, Sequence, Union

        from scico.typing import ArrayIndex, AxisIndex, DType

        cls._markup_dict = {
            DType: ":obj:`~scico.typing.DType`",
            # Compound types involving DType must be added here to avoid their
            # DType component being expanded in the docs.
            Optional[DType]: r":obj:`~typing.Optional`\ [\ :obj:`~scico.typing.DType`\ ]",
            Union[DType, Sequence[DType]]: (
                r":obj:`~typing.Union`\ [\ :obj:`~scico.typing.DType`\ , "
                r":obj:`~typing.Sequence`\ [\ :obj:`~scico.typing.DType`\ ]]"
            ),
            AxisIndex: ":obj:`~scico.typing.AxisIndex`",
            ArrayIndex: ":obj:`~scico.typing.ArrayIndex`",
        }
        return cls._markup_dict

    def __call__(self, annotation, config):
        markup = self._markup()
        if annotation in markup:
            return markup[annotation]
        return None


def insert_type_params(*objects):
    """Insert PEP 695 type parameters into relevant namespaces.

    Classes that are generic via the PEP 695 type parameter syntax
    (e.g. ``class custom_jvp[ReturnValue]:``) introduce a type parameter
    that is visible within the implicit scope of the class, but not
    within the namespace of the module in which the class is defined.
    When such a module also uses ``from __future__ import annotations``,
    the (string) annotations of the methods of such a class cannot be
    resolved by :func:`typing.get_type_hints`, which evaluates them
    within the global namespace of the function in which they appear,
    leading to warnings of the form

    ::

       WARNING: Cannot resolve forward reference in type annotations of
       "scico.custom_jvp.defjvp": name 'ReturnValue' is not defined

    from :mod:`sphinx_autodoc_typehints`. (This is the case for
    :class:`jax.custom_jvp` and :class:`jax.custom_vjp`, both of which
    are included in the :mod:`scico` namespace.) The problem is avoided
    by inserting the type parameters of the relevant classes into the
    global namespaces within which the annotations of their members are
    evaluated.

    Args:
        objects: Classes (or other objects with a ``__type_params__``
            attribute) for which type parameters should be inserted.
    """
    for obj in objects:
        type_params = getattr(obj, "__type_params__", ())
        if not type_params:
            continue
        # Namespaces within which the annotations of the members of obj
        # are evaluated.
        namespaces: list = []
        for member in vars(obj).values():
            member_globals = getattr(member, "__globals__", None)
            if member_globals is not None and not any(member_globals is ns for ns in namespaces):
                namespaces.append(member_globals)
        for namespace in namespaces:
            for type_param in type_params:
                namespace.setdefault(type_param.__name__, type_param)


@functools.cache
def jax_function_types():
    """Get the types of jax callables that are not Python functions.

    Returns:
        A tuple of types, suitable as the second argument of
        :func:`isinstance`.
    """
    import jax
    import jax.numpy as jnp

    return (jnp.ufunc, jax.custom_jvp)


def is_function_like(obj):
    """Determine whether an object should be documented as a function.

    Includes the jax callables that are not Python functions, for which
    see :func:`wrap_jax_callables`, as well as everything
    :func:`inspect.isroutine` accepts, which is the test sphinx itself
    applies to a plain callable.

    Args:
        obj: Object to test.

    Returns:
        ``True`` if the object should be documented as a function.
    """
    return inspect.isroutine(obj) or isinstance(obj, jax_function_types())


def wrap_jax_callables(module):
    """Make the jax callables in a module documentable as functions.

    A few of the callables that scico re-exports from jax are not Python
    functions: :mod:`jax.numpy` provides some of the bitwise operators
    as :class:`jax.numpy.ufunc` objects, and :mod:`jax.scipy.special`
    provides ``expi``, ``poch`` and ``sici`` as :class:`jax.custom_jvp`
    objects. Each of them has a name, a docstring and a signature that
    :func:`inspect.signature` resolves, and the distinction is invisible
    to a user calling them, but sphinx decides whether to document a
    module member as a function with :func:`inspect.isroutine`, which
    none of them satisfies. The consequence is that they are documented
    as module data, or omitted altogether, and left out of the
    autosummary table of functions.

    Each is therefore replaced, in the module's namespace, by a plain
    Python function that forwards to it and carries its name, docstring
    and signature, which every version of sphinx documents in the same
    way as the rest of the module. The replacement affects only the
    documentation build, in which this is called from the configuration
    files in ``docs/source/conf``; nothing is changed in the installed
    package.

    An earlier approach, a :class:`sphinx.ext.autodoc.FunctionDocumenter`
    subclass registered with ``app.add_autodocumenter``, stopped working
    in sphinx 9, which reads the documenter registry only in the autodoc
    module it retains for backwards compatibility.

    Args:
        module: Module whose namespace is to be rewritten.

    Returns:
        A list of the names that were replaced.
    """
    wrapped = []
    for name, obj in inspect.getmembers(module, lambda o: isinstance(o, jax_function_types())):

        def forward(*args, _callable=obj, **kwargs):
            return _callable(*args, **kwargs)

        forward.__name__ = name
        forward.__qualname__ = name
        forward.__module__ = module.__name__
        forward.__doc__ = obj.__doc__
        try:
            forward.__signature__ = inspect.signature(obj)  # type: ignore[attr-defined]
        except (TypeError, ValueError):  # pragma: no cover
            pass
        setattr(module, name, forward)
        wrapped.append(name)
    return wrapped
