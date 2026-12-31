import os

from scico._latex_macros import MACROS

if os.environ.get("NO_MATHJAX"):
    extensions.append("sphinx.ext.imgmath")
    imgmath_image_format = "svg"
else:
    extensions.append("sphinx.ext.mathjax")
    # To use local copy of MathJax for offline use, set MATHJAX_URI to
    #    file:///[path-to-mathjax-repo-root]/es5/tex-mml-chtml.js
    if os.environ.get("MATHJAX_URI"):
        mathjax_path = os.environ.get("MATHJAX_URI")

# The macro vocabulary lives in scico._latex_macros (not here) so that it is
# shared with the programmatic LaTeX rendering in scico.latex, keeping docs
# and generated math descriptions in agreement on notation.
mathjax3_config = {"tex": {"macros": MACROS}}
