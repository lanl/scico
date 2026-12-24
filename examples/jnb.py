# -*- coding: utf-8 -*-
# Copyright (C) 2022-2026 by SCICO Developers
# All rights reserved. BSD 3-clause License.
# This file is part of the SCICO package. Details of the copyright and
# user license can be found in the 'LICENSE' file distributed with the
# package.

"""Support functions for manipulating Jupyter notebooks."""

import contextlib
import os
import re
import sys
from timeit import default_timer as timer

import nbformat
from nbconvert.preprocessors import CellExecutionError, ExecutePreprocessor
from py2jn.tools import py_string_to_notebook, write_notebook


@contextlib.contextmanager
def suppress_stderr():
    """Redirect OS-level stderr (file descriptor 2) to ``os.devnull``.

    Messages written directly to the stderr file descriptor by a
    notebook's Jupyter kernel subprocess (e.g. kernel startup
    warnings), rather than captured as cell output via the Jupyter
    messaging protocol, bypass Python-level stream redirection, so
    reassigning :data:`sys.stderr` would not suppress them. This
    saves and restores the real file descriptor instead.
    """

    stderr_fd = sys.stderr.fileno()
    saved_fd = os.dup(stderr_fd)
    devnull_fd = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull_fd, stderr_fd)
        yield
    finally:
        os.dup2(saved_fd, stderr_fd)
        os.close(devnull_fd)
        os.close(saved_fd)


def py_file_to_string(src):
    """Preprocess example script file and return result as a string."""

    with open(src, "r") as srcfile:
        # Drop header comment
        for line in srcfile:
            if line[0] != "#":
                break  # assume first non-comment line is a newline that can be dropped
        # Insert notebook plot config after last import
        lines = []
        import_seen = False
        for line in srcfile:
            line = re.sub('^r"""', '"""', line)  # remove r from r"""
            line = re.sub(":cite:`([^`]+)`", r'<cite data-cite="\1"/>', line)  # fix cite format
            if import_seen:
                # Once an import statement has been seen, break on encountering a line that
                # is neither an import statement nor a newline, nor a component of an import
                # statement extended over multiple lines, nor an os.environ statement, nor a
                # ray.init statement, nor components of a try/except construction (note that
                # handling of these final two cases is probably not very robust).
                if not re.match(
                    r"(^import|^from|^\n$|^\W+[^\W]|^\)$|^os.environ|^ray.init|^try:$|^except)",
                    line,
                ):
                    lines.append(line)
                    break
            else:
                # Set flag indicating that an import statement has been seen once one has
                # been encountered
                if re.match("^import|^from .* import", line):
                    import_seen = True
            lines.append(line)

        if "plot" in "".join(lines):
            # Backtrack through list of lines to find last import statement
            n = 1
            for line in lines[-2::-1]:
                if re.match("^(import|from)", line):
                    break
                else:
                    n += 1
            # Insert notebook plotting config directly after last import statement
            lines.insert(-n, "kplt.config_notebook_plotting()\n")

        # Process remainder of source file
        for line in srcfile:
            if re.match(r"^input\(", line):  # end processing when input statement encountered
                break
            line = re.sub('^r"""', '"""', line)  # remove r from r"""
            line = re.sub(r":cite:\`([^`]+)\`", r'<cite data-cite="\1"/>', line)  # fix cite format
            lines.append(line)

        # Backtrack through list of lines to remove trailing newlines
        n = 0
        for line in lines[::-1]:
            if re.match("^\n$", line):
                n += 1
            else:
                break
        if n > 0:
            lines = lines[0:-n]

        return "".join(lines)


def script_to_notebook(src, dst):
    """Convert a Python example script into a Jupyter notebook."""

    s = py_file_to_string(src)
    nb = py_string_to_notebook(s)
    write_notebook(nb, dst)


def read_notebook(fname):
    """Read a notebook from the specified notebook file."""

    try:
        nb = nbformat.read(fname, as_version=4)
    except (AttributeError, nbformat.reader.NotJSONError):
        raise RuntimeError("Error reading notebook file %s." % fname)
    return nb


def execute_notebook(fname, verbose=False, quiet=False):
    """Execute the specified notebook file.

    Args:
        fname: Path of notebook file to execute.
        verbose: Flag indicating whether to print a status message on
           successful execution. An error message is always printed
           (to stderr) on failure, regardless of this flag.
        quiet: Flag indicating whether to suppress stderr output
           produced internally during execution (e.g. Jupyter kernel
           warnings), which is not captured in the notebook itself.
           Does not affect this function's own status/error messages.
    """

    bname = os.path.basename(fname)
    with open(fname) as f:
        nb = nbformat.read(f, as_version=4)
    ep = ExecutePreprocessor(timeout=None)
    try:
        t0 = timer()
        if quiet:
            with suppress_stderr():
                out = ep.preprocess(nb)
        else:
            out = ep.preprocess(nb)
        t1 = timer()
        with open(fname, "w", encoding="utf-8") as f:
            nbformat.write(nb, f)
    except CellExecutionError:
        print(f"ERROR executing {bname}", file=sys.stderr)
        return False
    if verbose:
        print(f"{bname} done in {(t1 - t0):.1e} s")
    return True


def notebook_executed(nbfn):
    """Determine whether the notebook at `nbfn` has been executed."""

    try:
        nb = nbformat.read(nbfn, as_version=4)
    except (AttributeError, nbformat.reader.NotJSONError):
        raise RuntimeError("Error reading notebook file %s." % nbfn)
    for cell in nb["cells"]:
        if cell["cell_type"] == "code" and cell["execution_count"] is None:
            return False
    return True


def same_notebook_code(nb1, nb2):
    """Return ``True`` if the code cells of notebook objects `nb1` and `nb2`
    are all the same.
    """

    if "cells" in nb1:
        nb1c = nb1["cells"]
    else:
        nb1c = nb1["worksheets"][0]["cells"]
    if "cells" in nb2:
        nb2c = nb2["cells"]
    else:
        nb2c = nb2["worksheets"][0]["cells"]

    # Notebooks do not match if the number of cells differ
    if len(nb1c) != len(nb2c):
        return False

    # Iterate over cells in nb1
    for n in range(len(nb1c)):
        # Notebooks do not match if corresponding cells have different
        # types
        if nb1c[n]["cell_type"] != nb2c[n]["cell_type"]:
            return False
        # Notebooks do not match if source of corresponding code cells
        # differ
        if nb1c[n]["cell_type"] == "code" and nb1c[n]["source"] != nb2c[n]["source"]:
            return False

    return True


def same_notebook_markdown(nb1, nb2):
    """Return ``True`` if the markdown cells of notebook objects `nb1`
    and `nb2` are all the same.
    """

    if "cells" in nb1:
        nb1c = nb1["cells"]
    else:
        nb1c = nb1["worksheets"][0]["cells"]
    if "cells" in nb2:
        nb2c = nb2["cells"]
    else:
        nb2c = nb2["worksheets"][0]["cells"]

    # Notebooks do not match if the number of cells differ
    if len(nb1c) != len(nb2c):
        return False

    # Iterate over cells in nb1
    for n in range(len(nb1c)):
        # Notebooks do not match if corresponding cells have different
        # types
        if nb1c[n]["cell_type"] != nb2c[n]["cell_type"]:
            return False
        # Notebooks do not match if source of corresponding code cells
        # differ
        if nb1c[n]["cell_type"] == "markdown" and nb1c[n]["source"] != nb2c[n]["source"]:
            return False

    return True


def replace_markdown_cells(src, dst):
    """Overwrite markdown cells in notebook object `dst` with corresponding
    cells in notebook object `src`.
    """

    if "cells" in src:
        srccell = src["cells"]
    else:
        srccell = src["worksheets"][0]["cells"]
    if "cells" in dst:
        dstcell = dst["cells"]
    else:
        dstcell = dst["worksheets"][0]["cells"]

    # It is an error to attempt markdown replacement if src and dst
    # have different numbers of cells
    if len(srccell) != len(dstcell):
        raise ValueError("Notebooks do not have the same number of cells.")

    # Iterate over cells in src
    for n in range(len(srccell)):
        # It is an error to attempt markdown replacement if any
        # corresponding pair of cells have different type
        if srccell[n]["cell_type"] != dstcell[n]["cell_type"]:
            raise ValueError("Cell number %d of different type in src and dst.")
        # If current src cell is a markdown cell, copy the src cell to
        # the dst cell
        if srccell[n]["cell_type"] == "markdown":
            dstcell[n]["source"] = srccell[n]["source"]


def remove_error_output(src):
    """Remove output to stderr from all cells in `src`."""

    if "cells" in src:
        cells = src["cells"]
    else:
        cells = src["worksheets"][0]["cells"]

    modified = False
    for c in cells:
        if "outputs" in c:
            dellist = []
            for n, out in enumerate(c["outputs"]):
                if "name" in out and out["name"] == "stderr":
                    dellist.append(n)
                    modified = True
            for n in dellist[::-1]:
                del c["outputs"][n]

    return modified
