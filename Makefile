# MCC002 - Trabajo Final - Grupo 1: clima espacial y geomagnetismo
#
# Reproduccion completa desde cero:
#
#     make entorno     # crea .venv con las versiones fijadas
#     make todo        # datos -> analisis -> notebook -> informe -> slides
#
# Cada objetivo depende de los anteriores, asi que `make todo` en un clon
# limpio produce exactamente los mismos PDF, figuras y numeros.

PY      := .venv/bin/python
PIP     := .venv/bin/pip
LATEX   := pdflatex -interaction=nonstopmode -halt-on-error

.PHONY: todo entorno datos dataset analisis notebook informe slides pruebas limpiar entregable ayuda
.DEFAULT_GOAL := ayuda

ayuda:
	@echo "MCC002 - Grupo 1 - objetivos disponibles:"
	@echo "  make entorno     crea .venv e instala requirements.txt"
	@echo "  make datos       descarga los archivos crudos de GFZ y SILSO"
	@echo "  make dataset     construye los datasets analiticos y el diccionario"
	@echo "  make analisis    ejecuta el analisis completo, figuras y macros LaTeX"
	@echo "  make notebook    genera y EJECUTA el notebook de extremo a extremo"
	@echo "  make informe     compila MCC002_Grupo1_Informe.pdf"
	@echo "  make slides      compila MCC002_Grupo1_Slides.pdf"
	@echo "  make pruebas     corre la suite de pytest"
	@echo "  make todo        todo lo anterior, en orden"
	@echo "  make entregable  arma el .zip con la convencion de nombres del curso"
	@echo "  make limpiar     borra artefactos generados (no los datos crudos)"

todo: entorno datos dataset analisis pruebas notebook informe slides
	@echo ""
	@echo "=========================================================="
	@echo " Reproduccion completa terminada."
	@echo "   informe : informe/MCC002_Grupo1_Informe.pdf"
	@echo "   slides  : slides/MCC002_Grupo1_Slides.pdf"
	@echo "   notebook: notebooks/MCC002_Grupo1_Notebook.ipynb"
	@echo "=========================================================="

entorno: .venv/pyvenv.cfg

.venv/pyvenv.cfg: requirements.txt
	python3 -m venv .venv
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	$(PY) -m ipykernel install --user --name mcc002-kp --display-name "MCC002 (Kp)"
	@touch .venv/pyvenv.cfg

datos: data/raw/PROCEDENCIA.json

data/raw/PROCEDENCIA.json: scripts/descargar_datos.py
	$(PY) scripts/descargar_datos.py

dataset: data/dataset_principal.csv

data/dataset_principal.csv: data/raw/PROCEDENCIA.json scripts/construir_dataset.py src/kp_mcc002/datos.py src/kp_mcc002/ciclo.py src/kp_mcc002/limpieza.py
	$(PY) scripts/construir_dataset.py

# El analisis SIEMPRE se ejecuta en modo completo. El modo --rapido existe solo
# para desarrollo y el propio script se niega a escribir resultados oficiales
# cuando esta activo.
analisis: resultados/macros.tex

resultados/macros.tex: data/dataset_principal.csv $(wildcard src/kp_mcc002/*.py) scripts/ejecutar_analisis.py
	$(PY) scripts/ejecutar_analisis.py

pruebas:
	$(PY) -m pytest

notebook: analisis
	$(PY) scripts/construir_notebook.py --ejecutar

informe: analisis
	cd informe && $(LATEX) MCC002_Grupo1_Informe.tex >/dev/null && \
	  $(LATEX) MCC002_Grupo1_Informe.tex >/dev/null && \
	  echo "  -> informe/MCC002_Grupo1_Informe.pdf"

slides: analisis
	cd slides && $(LATEX) MCC002_Grupo1_Slides.tex >/dev/null && \
	  $(LATEX) MCC002_Grupo1_Slides.tex >/dev/null && \
	  echo "  -> slides/MCC002_Grupo1_Slides.pdf"

entregable: informe slides notebook
	@rm -rf entrega && mkdir -p entrega/data
	cp informe/MCC002_Grupo1_Informe.pdf entrega/
	cp slides/MCC002_Grupo1_Slides.pdf entrega/
	cp notebooks/MCC002_Grupo1_Notebook.ipynb entrega/
	cp data/dataset_principal.csv entrega/data/
	cp data/DICCIONARIO.md entrega/data/
	cp requirements.txt entrega/
	cp docs/declaracion_contribucion.md docs/declaracion_uso_ia.md entrega/
	cd entrega && zip -qr ../MCC002_2026-1_Grupo1_Arriola_Pacheco_Quispe.zip .
	@echo "  -> MCC002_2026-1_Grupo1_Arriola_Pacheco_Quispe.zip"

limpiar:
	rm -rf resultados figures entrega *.zip
	rm -f informe/*.aux informe/*.log informe/*.out informe/*.toc
	rm -f slides/*.aux slides/*.log slides/*.out slides/*.nav slides/*.snm slides/*.toc
	find . -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null || true
