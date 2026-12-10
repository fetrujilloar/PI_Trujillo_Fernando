# Datos

Este repositorio **no contiene datos**. La base es institucional y se entregó a la tesis con autorización de la Dirección de Control Escolar de la UAEMéx.

## Archivo de origen

- Nombre: `EstudioAbandonoTrabajoDeGrado-UAEMex-2015-2026-04092026.txt`
- Formato: texto separado por `|`, UTF-8, una línea por trayectoria
- Tamaño: 189,911 registros × 37 columnas
- Fecha de corte: 4 de septiembre de 2026
- Contenido: identificador de registro (`ControlDeRegistro`), sexo, edad, ingreso familiar declarado, lugar de nacimiento y residencia, espacio académico, plan de estudios, periodos de ingreso, egreso y baja, promedio, créditos, reprobaciones, inscripciones y situación. No trae nombres, CURP ni datos de contacto.

## Cómo obtenerlo

Solicitarlo a la Dirección de Control Escolar de la UAEMéx a través del director de tesis (Dr. Jorge Rodríguez Arce). Una vez obtenido, copiarlo en esta carpeta (`data/`) con el mismo nombre.

## Archivos que se generan aquí

`notebooks/01_limpieza.ipynb` escribe en esta carpeta:

- `base_limpia.csv`: 188,019 trayectorias × 56 columnas, con la etiqueta `y` (1 = abandono, 0 = egreso)
- `diccionario_variables.csv`
- `conteo_2020_por_espacio.csv`

Los tres están en `.gitignore`.
