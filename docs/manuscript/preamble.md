# LaTeX Preamble

This file contains project-local LaTeX additions consumed by the template renderer.
Keep it minimal until the manuscript needs additional math, table, or figure support.

```latex
\usepackage{amsmath}
\usepackage{amssymb}
\usepackage{geometry}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{longtable}
\usepackage{array}
\usepackage{hyperref}
\usepackage[capitalise,noabbrev]{cleveref}
\usepackage{float}
\floatplacement{figure}{H}
\geometry{a4paper,left=10mm,right=10mm,top=14mm,bottom=18mm}
\definecolor{CompanionRed}{HTML}{990F0F}
\hypersetup{colorlinks=true,linkcolor=CompanionRed,urlcolor=CompanionRed,citecolor=CompanionRed}
% Long source paths and pinned revisions need room to move to the next line.
\AtBeginDocument{\raggedright}
```
