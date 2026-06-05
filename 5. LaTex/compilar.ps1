# Compila el informe con las pasadas necesarias para resolver citas y referencias.
Set-Location $PSScriptRoot
pdflatex -interaction=nonstopmode Informe_Final_Trabajo_de_Grado.tex
pdflatex -interaction=nonstopmode Informe_Final_Trabajo_de_Grado.tex
Write-Host "PDF generado: Informe_Final_Trabajo_de_Grado.pdf"
