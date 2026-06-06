# Compila el informe con las pasadas necesarias para resolver citas y referencias.
Set-Location $PSScriptRoot
pdflatex -interaction=nonstopmode Sistema_transcripcion_automatica_Braille_a_texto_espanol.tex
pdflatex -interaction=nonstopmode Sistema_transcripcion_automatica_Braille_a_texto_espanol.tex
Write-Host "PDF generado: Sistema_transcripcion_automatica_Braille_a_texto_espanol.pdf"
