# CayleyKernel basis-sign manuscript

This directory contains the project's own [manuscript](paper.tex), rather
than a literature companion. Its supporting sources stay beside the LaTeX
file so that the appendix's relative paths and source listing work:

- [basis_sign.c](basis_sign.c) is the unsigned reference evaluator and its
  independent test harness, included directly by `paper.tex`.
- [check_widths.py](check_widths.py) checks dispatch widths and limb boundaries
  against the validation suite's independent doubling oracle.

Build the manuscript here with `latexmk -pdf paper.tex`. Follow the appendix
for C and Python verification commands and the pinned CayleyKernel revision.
The Python check also needs this validation checkout on `PYTHONPATH` for
`tests.support.oracles`. Generated PDFs and LaTeX build files are ignored.

There is no separate `FINDINGS.md` or `results/` requirement here: verification
scope and reproduction instructions are part of the manuscript.
