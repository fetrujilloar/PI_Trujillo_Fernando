# Patrones de abandono escolar en licenciatura · Proyecto integrador

Proyecto integrador del curso *Machine Learning y Análisis de Patrones* (Maestría en Ingeniería en Inteligencia Artificial, UAEMéx). Es un avance de la tesis *Metodología basada en aprendizaje automático para caracterizar patrones y perfiles de abandono escolar a partir de registros institucionales*.

**Autor:** Fernando Trujillo Arévalo · **Director de tesis:** Dr. Jorge Rodríguez Arce

## Qué hace

Reúne en un notebook organizado por las cinco preguntas guía del curso (P1 a P5) dos análisis de la tesis, con el mismo código, los mismos hiperparámetros y los mismos resultados, y agrega las extensiones que pide el curso.

| Parte | Contenido |
|---|---|
| A1 (supervisado) | Regresión logística, árbol de decisión, bosque aleatorio y potenciación por gradiente; pérdida de AUC al retirar cada bloque de variables, con 2,000 réplicas pareadas |
| A3 (no supervisado) | Perfiles de quienes abandonan con k-prototipos (k = 5 y P0 por regla), estabilidad de Jaccard y contraste perfil × área |
| Validación | Validación cruzada estratificada y agrupada por persona en 2015–2019; prueba única en la generación 2020 |
| Extensiones del curso | Regla de semáforo sin ML, curvas de aprendizaje y de validación, ablación de un agrupamiento como insumo del clasificador, umbral por costo, errores por perfil, equidad y PSI |

Resultados principales: en 2020 la potenciación por gradiente alcanza un AUC de 0.880 (IC 95 % [0.874, 0.886]); retirar el bloque académico reduce el AUC entre 0.154 y 0.210 según el clasificador; los perfiles de abandono se asocian con el área (χ² = 1,844.9; V = 0.134), y el perfil de buen rendimiento reúne el 70.9 % de los abandonos que el clasificador no detecta.

## Estructura

```
notebooks/
  01_limpieza.ipynb             limpieza de la base y construcción de la etiqueta
  PI_Trujillo_Fernando.ipynb    pipeline del proyecto, secciones P1 a P5 (ejecutado; reproduce A1 y A3 de la tesis)
  PI_Trujillo_Fernando.html     exportación del notebook
src/
  pipeline_abandono.py          código de los notebooks 3, 4 y 6 de la tesis: modelos, hiperparámetros, k-prototipos, Jaccard, contraste, PSI, Shapley
data/
  README.md                     cómo obtener los datos (no se suben)
results/
  *.csv, resumen.json           tablas de resultados
  figuras/                      figuras del notebook y del informe
informe/
  main.tex, referencias.bib     informe técnico en formato IEEE
requirements.txt
```

## Cómo reproducirlo

```bash
python -m venv .venv && source .venv/bin/activate   # en Windows: .venv\Scripts\activate
pip install -r requirements.txt
# copiar el archivo de Control Escolar en data/ (ver data/README.md)
cd notebooks
jupyter notebook   # correr 01_limpieza.ipynb y después PI_Trujillo_Fernando.ipynb con Kernel → Restart & Run All
```

- Semilla fija: `SEED = 2026` en todo lo aleatorio.
- Versiones: Python 3.13, NumPy 2.5.3, pandas 3.0.5, scikit-learn 1.9.1, SciPy 1.18.1, Matplotlib 3.11.2.
- Tiempo aproximado del notebook PI: 20 minutos en una laptop de 2 núcleos.

## Datos y privacidad

La base es institucional y no se publica. El identificador de registro solo se usa para agrupar la validación por persona; ninguna tabla de `results/` contiene filas individuales.

## Informe

`informe/main.tex` (IEEEtran) y `informe/referencias.bib`. Las figuras se toman de `results/figuras/`; para Overleaf, subir las cinco imágenes PNG y `perfiles_area.pdf` a la raíz del proyecto junto con el `.tex`.
