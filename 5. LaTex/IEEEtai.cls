\NeedsTeXFormat{LaTeX2e}
\ProvidesClass{IEEEtai}[2020/01/01 IEEE Transactions on Artificial Intelligence wrapper]
\LoadClass[journal]{IEEEtran}

\RequirePackage{color,array}

\newcommand{\bi}[1]{\textbf{\textit{#1}}}
\newcommand{\tablefont}{\footnotesize}

\newenvironment{IEEEImpStatement}{%
  \normalfont\normalsize
  \list{}{%
    \leftmargin=1.0pc\rightmargin=1.0pc}%
  \item[]\relax
  \hspace{-1pc}\textbf{Impact Statement}---\relax
}{%
  \endlist
}
