# -- Options for LaTeX output ---------------------------------------------

latex_elements = {
    # The paper size ('letterpaper' or 'a4paper').
    #'papersize': 'letterpaper',
    # The font size ('10pt', '11pt' or '12pt').
    #'pointsize': '10pt',
    # Additional stuff for the LaTeX preamble.
    #'preamble': '',
}

# Grouping the document tree into LaTeX files. List of tuples
# (source start file, target name, title,
#  author, documentclass [howto, manual, or own class]).
latex_documents = [
    ("index", "scico.tex", "SCICO Documentation", "The SCICO Developers", "manual"),
]

latex_engine = "xelatex"

# latex_use_xindy = False


# mathjax3_config must already be defined; its macro dict is also the
# source for the LaTeX preamble, via scico._latex_macros.latex_newcommands
# (the same helper used by scico.latex for programmatically generated math
# descriptions), so there is a single macro vocabulary shared everywhere.
from scico._latex_macros import latex_newcommands

latex_macros_block = latex_newcommands(mathjax3_config["tex"]["macros"])

imgmath_latex_preamble = latex_macros_block

latex_elements = {"preamble": latex_macros_block}
