# Two-Stage Document Parsing

Abstract
We study document parsing
with a layout stage and a
recognition stage. The layout
stage finds regions and the
reading order of columns.

Results show that column
order matters for reading.
A flat scan mixes the two
columns line by line.

Method
Each region is cropped and
read by the recognizer.
Tables become HTML and
formulas become LaTeX in
the final Markdown output.

We evaluate on synthetic
pages with known order,
tables and formulas, and
report edit distances.

$$E = mc^{2}$$
