# -*- coding: utf-8 -*-
# Copyright (C) 2026 by SCICO Developers
# All rights reserved. BSD 3-clause License.
# This file is part of the SCICO package. Details of the copyright and
# user license can be found in the 'LICENSE' file distributed with the
# package.

"""Shared LaTeX/MathJax macro vocabulary.

This module is the single source of truth for the small set of custom
LaTeX macros used throughout SCICO's docstrings (e.g. :code:`\\mb{x}` for
a bold vector). It is imported both by the Sphinx configuration
(:code:`docs/source/conf/45-mathjax.py` and
:code:`docs/source/conf/70-latex.py`) and by :mod:`scico.latex`, so that
documentation and programmatically generated math descriptions always
agree on notation. This module intentionally has no dependencies beyond
the standard library so that it is cheap to import from the Sphinx build.
"""

from typing import Dict, List, Union

#: Mapping from macro name to its MathJax definition, following the
#: ``mathjax3_config["tex"]["macros"]`` convention: a value is either a
#: single-element list ``[expansion]`` for a macro with no arguments, or a
#: two-element list ``[expansion, nargs]`` for a macro taking `nargs`
#: arguments, referenced in `expansion` as ``#1``, ``#2``, etc.
MACROS: Dict[str, List[Union[str, int]]] = {
    "mb": [r"\mathbf{#1}", 1],
    "mbs": [r"\boldsymbol{#1}", 1],
    "mbb": [r"\mathbb{#1}", 1],
    "norm": [r"\lVert #1 \rVert", 1],
    "abs": [r"\left| #1 \right|", 1],
    "argmin": [r"\mathop{\mathrm{argmin}}"],
    "sign": [r"\mathop{\mathrm{sign}}"],
    "prox": [r"\mathrm{prox}"],
    "det": [r"\mathrm{det}"],
    "exp": [r"\mathrm{exp}"],
    "loss": [r"\mathop{\mathrm{loss}}"],
    "kp": [r"k_{\|}"],
    "rp": [r"r_{\|}"],
}


def latex_newcommands(macros: Dict[str, List[Union[str, int]]] = MACROS) -> str:
    r"""Render `macros` as a block of LaTeX ``\providecommand`` definitions.

    This is the same construction used in
    :code:`docs/source/conf/70-latex.py` to turn the MathJax macro
    dict into a LaTeX preamble; it is exposed here so that
    :mod:`scico.latex` can generate a self-contained, independently
    compilable LaTeX preamble using exactly the same macro vocabulary
    as SCICO's documentation.

    ``\providecommand`` (define only if not already defined) is used
    rather than ``\newcommand`` so that the generated preamble is safe
    to use unconditionally: in a context where these names are already
    registered (e.g. MathJax's site-wide ``tex.macros`` config on the
    SCICO docs site, or a second :mod:`scico.latex` rendering earlier on
    the same page/notebook), ``\newcommand`` would raise an "already
    defined" error, whereas ``\providecommand`` is a silent no-op. This
    also means the preamble is safe to embed directly inside a single
    rendered expression (as :func:`scico.latex.render` does in
    ``standalone`` mode), rather than requiring it to be issued once,
    separately, before any macro use.

    Args:
        macros: Macro dict in the format described by :data:`MACROS`.

    Returns:
        A newline-separated string of ``\providecommand`` definitions.
    """
    lines = []
    for name, value in macros.items():
        if len(value) == 1:
            lines.append(r"\providecommand{\%s}{%s}" % (name, value[0]))
        else:
            lines.append(r"\providecommand{\%s}[%d]{%s}" % (name, int(value[1]), value[0]))
    return "\n".join(lines)


def expand_macros(text: str, macros: Dict[str, List[Union[str, int]]] = MACROS) -> str:
    r"""Expand all uses of `macros` in `text` into their raw LaTeX
    expansions, so that the result needs no macro definitions at all.

    This is used where ``\providecommand``/``\newcommand`` cannot be
    relied on, notably MathJax (as used by Jupyter), which does not
    correctly parse a macro-with-arguments definition (e.g.
    ``\providecommand{\mb}[1]{\mathbf{#1}}``) the way a real LaTeX
    engine does, raising "You can't use macro parameter # in math
    mode." Expanding macros ahead of time avoids defining any macro at
    all, so the result renders correctly regardless of the LaTeX
    engine's support for macro definitions.

    Only single-argument macros (referencing ``#1`` once in their
    expansion) and zero-argument macros are supported, which is all
    that :data:`MACROS` currently contains.

    Args:
        text: LaTeX source using macros from `macros`.
        macros: Macro dict in the format described by :data:`MACROS`.

    Returns:
        `text` with all macro uses replaced by their expansions.
    """
    names = sorted(macros.keys(), key=len, reverse=True)
    out: List[str] = []
    i = 0
    n = len(text)
    while i < n:
        if text[i] == "\\":
            for name in names:
                end = i + 1 + len(name)
                if text[i + 1 : end] == name and not (end < n and text[end].isalpha()):
                    spec = macros[name]
                    if len(spec) == 1:
                        out.append(str(spec[0]))
                        i = end
                        break
                    if end < n and text[end] == "{":
                        depth = 1
                        j = end + 1
                        while j < n and depth > 0:
                            if text[j] == "{":
                                depth += 1
                            elif text[j] == "}":
                                depth -= 1
                            j += 1
                        arg = expand_macros(text[end + 1 : j - 1], macros)
                        out.append(str(spec[0]).replace("#1", arg))
                        i = j
                        break
            else:
                out.append(text[i])
                i += 1
            continue
        out.append(text[i])
        i += 1
    return "".join(out)
