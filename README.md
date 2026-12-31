# Calibración, detección de errores y abstención: comparación de cinco métodos de incertidumbre

Comparación reproducible de cinco métodos de estimación de incertidumbre en dos escenarios independientes de clasificación: **datos tabulares de riesgo crediticio** e **imágenes médicas**. El objetivo es medir qué tan bien calibrados están los modelos, si su incertidumbre permite **detectar errores** y cuánto baja el error cuando el modelo **se abstiene** en los casos más inciertos.

> **Estado: Hito 2 entregado (16 de diciembre de 2026); Hito 3 en preparación (entrega el 18 de enero de 2027).** Trabajo de Fin de Máster, Maestría en Inteligencia Artificial, curso 2026-27. Entorno reproducible, datos, EDA, métricas propias, los cinco métodos de incertidumbre y el pipeline completo de entrenamiento, evaluación, tablas y figuras con 5 semillas. Añade el precio de cada método, la curva de decisión y la sensibilidad de las cifras, y `scripts/run_all.py` regenera todo con un comando. Los resultados están en `results/runs/`, las tablas en `results/tables/` y las figuras en `results/figures/` (ver [Estado del proyecto](#estado-del-proyecto)). La memoria del Hito 3 incorpora la discusión, las conclusiones y las líneas futuras.

## Resumen

Un clasificador entrega una probabilidad junto a su predicción, pero esa confianza no siempre refleja la realidad: muchos modelos dicen "99 % seguro" y aciertan mucho menos. En decisiones críticas (por ejemplo, riesgo crediticio o diagnóstico por imagen) es importante saber **cuándo un modelo no está seguro** para poder derivar el caso a una persona.

Este proyecto implementa y compara cinco métodos con el mismo protocolo experimental, las mismas particiones de datos y las mismas métricas, y publica el código para que cualquiera pueda reproducir los resultados o reutilizarlo en sus propios datos.

## Preguntas de investigación

1. ¿Qué método estima mejor la confianza de las predicciones (calibración)?
2. ¿La incertidumbre es mayor cuando el modelo se equivoca, de modo que sirva para detectar sus errores?
3. ¿Cuánto baja el error si el modelo se abstiene en los casos más inciertos y cuánto se pierde en cobertura?

## Qué se compara

| Método | Idea en una línea |
| --- | --- |
| Softmax (línea base) | Usa directamente la probabilidad máxima que entrega el modelo |
| *Temperature scaling* | Reescala los logits con un único parámetro ajustado en validación; corrige la sobreconfianza sin cambiar la clase predicha |
| MC Dropout | Mantiene el *dropout* activo al predecir y mide la dispersión entre varias pasadas |
| Deep Ensembles | Entrena varios modelos con semillas distintas y mide su desacuerdo |
| Predicción conforme (*split*) | Devuelve un conjunto de clases plausibles con garantía de cobertura bajo intercambiabilidad; variantes marginal y condicional por clase (Mondrian) |

Modelos base sobre los que se aplican, con la misma arquitectura y el mismo presupuesto de ajuste dentro de cada escenario:

- **Tabular:** un **MLP** (modelo principal, con *dropout* antes de la capa de salida) y una **regresión logística** como línea base simple, sin *dropout*. El MLP y la logística se entrenan por separado y se comparan con los mismos métodos y métricas. Sobre la logística no se aplica MC Dropout, porque no tiene unidades que desactivar; se reporta como no disponible.
- **Imágenes:** una **CNN pequeña** entrenada desde cero a 28×28, con *dropout* antes del clasificador.

## Escenarios y datos

Los dos escenarios se evalúan **por separado**; no se fusionan datos tabulares con imágenes.

| Escenario | Conjunto de datos | Tarea | Tamaño verificado |
| --- | --- | --- | --- |
| Tabular | UCI *Default of Credit Card Clients* ([DOI](https://doi.org/10.24432/C55S3H)) | Clasificación binaria (impago) | 30 000 clientes, 23 variables, 22,12 % de impagos |
| Imágenes médicas | PneumoniaMNIST — MedMNIST v2 ([DOI](https://doi.org/10.1038/s41597-022-01721-8)) | Clasificación binaria (normal / neumonía) | 5 856 radiografías 28×28 (4 708 / 524 / 624) |

- **No se incluyen datos en el repositorio.** `scripts/download_data.py` los descarga desde la fuente oficial en un solo comando y escribe un manifiesto con URL, licencia, *checksum* y formas.
- Licencias: crédito **CC BY 4.0**; MedMNIST **CC BY 4.0** (el código de `medmnist` es Apache-2.0). Este repositorio solo distribuye código (MIT).
- Solo se usan conjuntos de datos públicos.

### Hallazgos del EDA mínimo (generados por script)

- **Crédito:** sin valores faltantes, pero **56 filas duplicadas** exactas en las variables (ignorando la etiqueta). Se eliminan **antes** de partir los datos para evitar fuga de información entre entrenamiento y prueba.
- **Crédito:** desbalance moderado (22 % de impagos) y variables sensibles (`sex`, `education`, `marriage`, `age`) con tasas de impago distintas, lo que se documenta como sesgo potencial.
- **PneumoniaMNIST:** la proporción de clase positiva **no es la misma** en entrenamiento/validación (0,742) que en el conjunto de prueba oficial (0,625). Hay que tenerlo en cuenta al comparar exactitud y al fijar umbrales.
- **PneumoniaMNIST:** hay **27 grupos de imágenes idénticas** píxel a píxel (29 copias sobrantes). Ninguna imagen de prueba aparece en los datos de desarrollo, pero 3 de validación y 2 de calibración tienen una copia en entrenamiento. Se detectaron después de los experimentos: se declaran y no se han eliminado.
- Informe completo y figuras: `results/eda/report.md` (regenerable con `scripts/run_eda.py`).

## Métricas

Implementadas **desde cero** en `src/uq/metrics/`, con pruebas de respuesta conocida. La excepción son el AUROC y el AUPRC, que se calculan con scikit-learn:

- **Calibración:** ECE sobre la clase predicha (15 bins de ancho igual, con variante de igual masa), puntuación de Brier, NLL y curvas de fiabilidad.
- **Detección de errores:** AUROC y AUPRC de la puntuación de incertidumbre frente a "predicción errónea", más entropía predictiva en nats o bits.
- **Clasificación selectiva:** curva riesgo-cobertura, área bajo la curva, error a coberturas fijas y umbral correspondiente.
- **Predicción conforme:** cuantil con corrección de tamaño finito, conjuntos de predicción, cobertura empírica, tamaño medio del conjunto y cobertura por clase; umbral único (marginal) o uno por clase (condicional, Mondrian).
- **Variabilidad:** varias semillas por experimento, con media, desviación estándar e intervalos de confianza por *bootstrap* sobre el conjunto de prueba (1000 remuestreos). El contraste entre métodos se hace con la prueba de Wilcoxon pareada por semilla, acompañada del tamaño del efecto; con cinco semillas el valor *p* más pequeño posible es 0,0625, así que el test se declara sin potencia suficiente y nunca se lee un resultado no significativo como prueba de igualdad.

## Protocolo experimental

- Particiones de entrenamiento, validación, calibración y prueba, estratificadas y con índices guardados en `data/splits/*.json`. El conjunto de prueba solo se usa para evaluar: no ajusta ningún parámetro.
- **Crédito:** se excluyen las 56 filas duplicadas y se reparte 60/10/10/20 (17 966 / 2 994 / 2 994 / 5 990).
- **Imágenes:** el test oficial (624) queda intacto; los 5 232 de train+val se reparten 80/10/10 (4 185 / 523 / 524).
- El umbral de abstención y el parámetro de temperatura se ajustan con validación; la predicción conforme usa un conjunto de calibración separado.
- Mismos modelos base, mismas particiones y mismo presupuesto de ajuste para todos los métodos.
- Semillas fijas y registradas; versiones de las dependencias bloqueadas en un archivo de bloqueo.
- Todas las tablas y figuras se generan por script desde los resultados guardados.

## Requisitos

| Requisito | Detalle |
| --- | --- |
| Python | **3.13 o superior**. Desarrollado y probado con **3.14.10** (ver [decisiones técnicas](#decisiones-técnicas-y-por-qué)). |
| Gestor de entorno | [`uv`](https://docs.astral.sh/uv/) — crea el entorno y respeta `uv.lock`. |
| Sistema operativo | Windows, Linux o macOS. |
| GPU | **Opcional.** Sin GPU todo funciona (más lento en imágenes). Probado con NVIDIA RTX 3090 (24 GB) y CUDA 13.2. |
| Espacio en disco | ~5 GB (entorno con PyTorch CUDA) + ~50 MB de datos. |

## Instalación

```bash
# 1. Instalar uv (una sola vez)
#    Windows
winget install --id astral-sh.uv -e
#    macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Clonar el repositorio
git clone https://github.com/08edu02/uncertainty-estimation-tfm.git
cd uncertainty-estimation-tfm

# 3. Crear el entorno e instalar las versiones bloqueadas
uv sync

# 4. Comprobar que todo está en su sitio
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

En Windows y Linux, `uv sync` instala PyTorch desde el índice oficial de CUDA 13.2; en macOS instala la build estándar (MPS). Si el equipo no tiene GPU, el mismo entorno funciona en CPU: `torch.cuda.is_available()` devuelve `False` y no hay que cambiar nada más.

## Uso

```bash
# Todo de una vez: descarga, EDA, los dos escenarios, latencia, tablas y figuras
uv run python scripts/run_all.py

# Comprobar la cadena sin ejecutarla, o saltar los pasos ya hechos
uv run python scripts/run_all.py --dry-run
uv run python scripts/run_all.py --skip-download --skip-eda

# Descargar los datos desde la fuente oficial (una vez; escribe data/manifest.json)
uv run python scripts/download_data.py

# EDA mínimo: results/eda/*.json, results/eda/report.md y figuras
uv run python scripts/run_eda.py

# Un escenario completo: entrena, aplica los cinco métodos y escribe los resultados
uv run python scripts/run_experiment.py configs/credit.yaml --print-table
uv run python scripts/run_experiment.py configs/pneumonia.yaml --print-table

# Precio de cada método (entrenamientos, pasadas y latencia por caso)
uv run python scripts/benchmark_cost.py

# Tablas de la tesis (Markdown y CSV) desde results/runs y las predicciones por caso
uv run python scripts/make_tables.py
uv run python scripts/make_tables.py --scenarios credit --resamples 200

# Figuras de la memoria (PNG) desde las predicciones y las tablas
uv run python scripts/make_figures.py

# Calidad de código y pruebas
uv run ruff check .
uv run ruff format --check .
uv run pytest

# Exploración interactiva (abrir en VS Code / Jupyter con el kernel del .venv)
#   notebooks/01_eda_credit.ipynb
#   notebooks/02_eda_pneumonia.ipynb
```

Variables de entorno opcionales: `UQ_DATA_DIR`, `UQ_RESULTS_DIR`, `UQ_FIGURES_DIR` (por defecto `./data`, `./results` y `./results/figures`).

> `scripts/run_all.py` encadena la descarga, el EDA, los dos escenarios, la medición de latencia, las tablas y las figuras, y se para en el primer paso que falle. Las figuras salen de las predicciones por caso de `results/raw/predictions/` y de las tablas, así que van al final; si se saltan las tablas se rehacen con las que ya están en disco. `results/figures/` no se versiona: se regenera con el mismo comando.

## Estructura del repositorio

```text
uncertainty-estimation-tfm/
├── pyproject.toml            # dependencias, lint, pytest (PEP 621)
├── uv.lock                   # versiones exactas bloqueadas
├── .python-version           # 3.14
├── CITATION.cff
├── configs/                  # un YAML por escenario (semillas, ensemble, α, épocas)
├── src/uq/
│   ├── settings.py           # rutas y variables de entorno
│   ├── data/                 # credit.py, pneumonia.py, splits.py, preprocessing.py
│   ├── models/               # mlp.py, logistic.py (tabular), cnn.py (28×28)
│   ├── methods/              # softmax, temperature, mc_dropout, ensemble, conformal
│   ├── metrics/              # calibración, detección de errores, selectiva, conforme,
│   │                         #   stats.py (bootstrap y Wilcoxon), cost.py (precio),
│   │                         #   decision.py (beneficio neto)
│   ├── eda/                  # summary.py (JSON), figures.py (PNG)
│   ├── train.py              # bucle de entrenamiento con parada temprana
│   ├── evaluate.py           # un método -> una fila de resultados
│   ├── experiment.py         # datos + modelos + métodos + métricas + semillas
│   ├── predictions.py        # predicciones por caso en .npz (para el bootstrap)
│   ├── benchmark.py          # mide la latencia de cada método
│   ├── report.py             # tablas de la tesis (Markdown y CSV)
│   ├── subgroups.py          # cortes por sexo, educación, edad y clase sobre predicciones guardadas
│   ├── figures.py            # figuras de la tesis (PNG)
│   ├── pipeline.py           # la cadena de comandos que regenera todo
│   └── utils/                # semillas
├── scripts/
│   ├── run_all.py            # ejecuta la cadena de principio a fin
│   ├── download_data.py
│   ├── run_eda.py
│   ├── run_experiment.py
│   ├── benchmark_cost.py
│   ├── make_tables.py
│   └── make_figures.py
├── notebooks/                # EDA y exploración (sin lógica crítica)
├── tests/                    # datos, particiones, métricas, modelos, métodos, pipeline, tablas, subgrupos y figuras
├── results/
│   ├── eda/                  # resúmenes JSON + informe (versionados)
│   ├── runs/                 # agregado por escenario (versionado)
│   ├── cost/                 # latencia medida por método (versionada)
│   ├── tables/               # tablas .md y .csv de la tesis (versionadas)
│   ├── raw/                  # detalle por semilla y predicciones por caso (regenerable, ignorado por git)
│   └── figures/              # figuras (regenerables, ignoradas por git)
└── .github/workflows/ci.yml  # lint + pruebas + lockfile
```

Pendiente: la memoria final. El análisis por subgrupos se calcula sobre las predicciones de test ya guardadas, sin reentrenar. Las tablas se generan con `scripts/make_tables.py`, las figuras con `scripts/make_figures.py` y la cadena completa con `scripts/run_all.py`.

El código y los nombres de variables están en inglés (para que el repositorio sea reutilizable fuera del ámbito hispanohablante); la documentación de usuario, los informes generados y la tesis están en español.

## Versiones

Verificadas en las fuentes oficiales (PyPI y python.org) el **18 de noviembre de 2026**. `uv.lock` es la fuente de verdad: fija las versiones exactas que se usan en cada resultado.

| Componente | Versión | Nota |
| --- | --- | --- |
| Python | 3.14.10 | 3.15.2 es la última estable, pero `scikit-image` (dependencia de `medmnist`) aún no publica *wheels* para ella |
| PyTorch | 2.15.0+cu132 | Instalado desde el índice oficial CUDA 13.2 |
| torchvision | 0.29.2 | |
| NumPy | 2.5.5 | |
| pandas | 3.1.1 | |
| scikit-learn | 1.9.1 | |
| SciPy | 1.18.1 | |
| Matplotlib | 3.11.2 | |
| seaborn | 0.13.2 | |
| medmnist | 3.0.2 | |
| pytest | 9.2.0 | |
| Ruff | 0.17.5 | |
| uv | 0.13.9 | |

## Decisiones técnicas y por qué

- **Python 3.14 y no 3.15.** 3.15.2 es la última versión estable, pero al instalar el entorno `scikit-image` no tenía *wheel* para 3.15 y la compilación desde fuente fallaba. Se prefiere la versión más reciente que **todo el ecosistema soporta** antes que forzar compilaciones. Actualizar a 3.15 es una línea en `.python-version` cuando haya *wheels*.
- **PyTorch desde el índice CUDA 13.2.** En Windows, el `torch` que publica PyPI es la build de CPU (127 MB): no habilita la GPU. El índice oficial `pytorch-cu132` sí ofrece la build CUDA para esta versión de Python y es el canal más reciente con *wheels* publicados.
- **`engine="calamine"` para leer el Excel del UCI.** El archivo original es un `.xls` antiguo; en lugar de añadir `xlrd`, se usa `python-calamine`, el lector que pandas 3 recomienda para Excel.
- **Nada de lógica en los notebooks.** Los notebooks llaman a `uq.*`; los informes y figuras los generan los scripts, de modo que toda cifra de la tesis se regenera con un comando.

## Resultados

Los primeros resultados de los dos escenarios con **5 semillas** están en:

- `results/runs/credit.json` — escenario tabular.
- `results/runs/pneumonia.json` — escenario de imágenes.

Cada archivo guarda la configuración, las versiones del entorno, los tamaños y la prevalencia de cada partición, y la media, desviación y valores por semilla de cada métrica. Los resultados se organizan por **modelo base** (`aggregate["models"][modelo]`) y, dentro de cada uno, por método. El detalle de cada semilla y las predicciones por caso quedan en `results/raw/` (no versionado): se guardan en `.npz` para que el *bootstrap* recalcule las métricas sobre los mismos datos sin volver a entrenar.

Se regeneran con un comando:

```bash
uv run python scripts/run_experiment.py configs/credit.yaml --print-table
uv run python scripts/run_experiment.py configs/pneumonia.yaml --print-table
uv run python scripts/make_tables.py
```

Lo que muestran los resultados:

- **Temperature scaling no mejora lo que ya está calibrado.** En el escenario tabular el parámetro ajustado queda en torno a 1, así que exactitud, AURC y ECE apenas cambian. En imágenes tampoco mejora: la sobreconfianza aparece en prueba, pero no en validación, que es donde se ajusta la temperatura, y el ECE pasa de 0,0903 a 0,0917.
- **La predicción conforme depende de la intercambiabilidad.** En el escenario de imágenes, el test oficial no se parece a train+validación: cambian la prevalencia y también las imágenes de la clase normal. La cobertura empírica queda por debajo de la nominal (≈0,76 frente a 0,90) y aparecen conjuntos vacíos. Se reporta como resultado, con cobertura por clase.
- **La variante condicional por clase (Mondrian) reparte la cobertura, pero no recupera la garantía.** En el escenario tabular lleva la clase minoritaria del 54 % al 89 % de cobertura al precio de un conjunto medio más grande; en imágenes sube la clase normal del 42 % al 61 % y reduce los vacíos, pero la cobertura global sigue por debajo de la nominal. Como Mondrian ya neutraliza la prevalencia, ese 61 % indica que también cambia la distribución dentro de la clase. Ambas variantes se calculan y se reportan siempre, en los dos escenarios.
- **La regresión logística es peor que el MLP en todo.** En el escenario tabular pierde exactitud (0,8139 frente a 0,8220), tiene un ECE 2,5 veces mayor (0,0452 frente a 0,0178), peor Brier, peor NLL y peor detección de errores. Su ECE alto es real: el modelo es infraconfiado en casi todo el rango y sobreconfiado solo en los dos bins más altos, y la temperatura óptima (1,023) no lo corrige. Su *ensemble* tampoco mejora al modelo individual, lo que es esperable en un problema convexo. Se reporta como resultado, no se oculta.
- **La incertidumbre tiene un precio, y no siempre se paga con mejora.** En imágenes, MC Dropout (un entrenamiento, 50 pasadas, 131 µs por caso) baja el ECE de 0,0903 a 0,0832 y el NLL de 0,5577 a 0,5312, mientras que el *ensemble* (cinco entrenamientos, 14 µs por caso) lo baja menos y empeora la detección de errores (AUROC 0,7424). En crédito, con el modelo ya calibrado, el *ensemble* mejora el ECE cinco diezmilésimas a cambio de cinco entrenamientos y cinco pasadas: cabe dentro del intervalo de *bootstrap*. La latencia se mide sobre modelos sin entrenar, porque el tiempo de una pasada depende de las formas y del lote, no de los pesos.
- **El beneficio neto apenas distingue a los métodos.** Con el riesgo de error (`1 - max(p)`) como evento y «derivar» como acción, las curvas de los métodos quedan muy próximas: frente a «derivar a todos», la puntuación del MLP y de la CNN ya gana en un umbral de 0,10 (la regresión logística necesita 0,15), y «derivar a todos» deja de compensar frente a «derivar a nadie» justo en la tasa de error del modelo (17,8 % en crédito, 14,4 % en imágenes). Con el MLP y la CNN, el *ensemble* es el mejor entre 0,10 y 0,30, aunque la diferencia es pequeña: en un umbral de 0,10, 0,0946 frente a 0,0936 de softmax en crédito y 0,0548 frente a 0,0547 en imágenes. Pesan más las probabilidades del modelo base, tanto su orden como su calibración, y el umbral elegido que el método de incertidumbre. Es un resultado negativo y se reporta como tal.
- **El AURC no se lee sin la exactitud.** Un modelo más exacto puede tener un área mayor; por eso van siempre juntos.
- **El ECE depende de los bins, pero la comparación entre modelos no.** Con 10, 15, 20 y 30 bins, el ECE del MLP con softmax queda entre 0,0156 y 0,0198 y el de la regresión logística entre 0,0380 y 0,0473: el orden entre modelos no cambia. En crédito, la distancia entre métodos del mismo modelo (≤ 0,0031) es menor que el movimiento que provoca la rejilla (hasta 0,0070 en el MLP y 0,0099 en la regresión logística), y en imágenes MC Dropout y el *ensemble* intercambian el primer puesto según el recuento. Se puede afirmar qué modelo calibra mejor; no qué método.
- **La cobertura conforme no falla por falta de datos de calibración.** Submuestreando el conjunto de calibración (100 a 2 994 casos en crédito, 100 a 524 en imágenes, 50 submuestreos por semilla), la curva es plana: en crédito la cobertura marginal se queda en 0,89 y en imágenes en 0,76–0,77. Si el problema fuera de tamaño, la curva subiría hacia el 90 % al crecer. No sube. En imágenes eso apunta a que calibración y prueba son distintas, en la prevalencia (0,742 frente a 0,625) y dentro de la clase normal; en crédito, el 0,89 ya está muy cerca del nominal.
- **Una semilla produce siempre lo mismo, bit a bit.** El entrenamiento activa kernels deterministas de CUDA; dos ejecuciones del mismo escenario generan un JSON idéntico.
- **La media global esconde dónde falla el modelo.** El análisis por subgrupos (sin reentrenar, sobre las predicciones de test) muestra que en imágenes la clase normal (n = 234) tiene error 0,3624, ECE 0,2479 y AUROC de errores 0,4506, frente a 0,0133, 0,0129 y 0,9923 en neumonía. En crédito, el ECE del MLP con softmax va de 0,0158 (30–39 años) a 0,0407 (40–49); la cobertura Mondrian condiciona por clase y baja a 0,8534 en el grupo de 50 o más años.

Las tablas de la tesis se generan con `scripts/make_tables.py` a partir de esos resultados, las predicciones por caso y la latencia medida; quedan en `results/tables/` en dos formatos: `.csv` con números para graficar y `.md` con coma decimal y el formato de la memoria. Son nueve por escenario —métricas, sensibilidad del ECE a los bins, intervalos de *bootstrap*, clasificación selectiva, conforme, contraste pareado de Wilcoxon, precio de cada método, beneficio neto por umbral y cobertura conforme frente al tamaño de calibración— más las de subgrupos: dos en crédito (MLP y regresión logística) y una en imágenes (CNN). En total, 21 tablas. La tabla de precio solo se escribe si existe `results/cost/<escenario>.json` y la de tamaño solo si están guardadas las probabilidades de calibración; sin ellas, las demás se generan igual. Las nueve figuras de la memoria se generan con `scripts/make_figures.py` y quedan en `results/figures/`.

## Limitaciones y uso responsable

- Los conjuntos de datos son públicos y reducidos. **Los resultados son de investigación: no sustituyen una validación clínica ni deben usarse para decisiones reales de crédito.**
- El conjunto de crédito contiene variables sensibles (como sexo, edad o estado civil), que pueden introducir sesgos. No se extraen conclusiones sociales de este trabajo. El análisis por subgrupos (sexo, educación y edad en crédito; clase verdadera en imágenes) es descriptivo, no controla por el resto de variables y algunos grupos son pequeños.
- El estudio se limita a clasificación y no cubre datos fuera de distribución, regresión ni modelos de lenguaje.
- La predicción conforme ofrece una garantía **marginal** (en promedio sobre los datos) y, en su variante condicional, una garantía por clase bajo la misma hipótesis de intercambiabilidad; ninguna de las dos es una garantía condicional a subgrupos dentro de una clase, y cuando la hipótesis se rompe (escenario de imágenes) la cobertura puede quedar por debajo de la nominal.

## Estado del proyecto

- [x] Estructura del repositorio y entorno reproducible (Python 3.14, `uv`, CUDA verificado)
- [x] Análisis exploratorio mínimo de los dos conjuntos de datos
- [x] Métricas implementadas y probadas
- [x] Líneas base y *temperature scaling*
- [x] MC Dropout y Deep Ensembles
- [x] Predicción conforme
- [x] Entrenamiento, evaluación y pipeline por escenario con 5 semillas
- [x] Regresión logística como línea base y predicciones por caso
- [x] Intervalos de confianza por *bootstrap* y contraste pareado por semilla
- [x] Experimentos completos en los dos escenarios (5 semillas)
- [x] Tablas generadas por script
- [x] Precio de la incertidumbre: entrenamientos, pasadas y latencia por caso
- [x] Curva de decisión: beneficio neto por umbral y referencias
- [x] Sensibilidad de la calibración: ECE por número de bins y cobertura frente al tamaño de calibración
- [x] Análisis por subgrupos sobre las predicciones guardadas (sexo, educación y edad en crédito; clase verdadera en imágenes)
- [x] `scripts/run_all.py`: descarga, EDA, los dos escenarios, latencia, tablas y figuras con un comando
- [x] Memoria del Hito 1 (2 de diciembre de 2026) y del Hito 2 (16 de diciembre de 2026), etiquetadas `hito-1` y `hito-2`
- [x] Discusión y conclusiones (redactadas para la memoria del Hito 3; entrega el 18 de enero de 2027)
- [ ] Documentación final y versión etiquetada del trabajo entregado

## Hoja de ruta

- **2 de diciembre de 2026:** Hito 1, entregado. Introducción, objetivos, estado del arte, marco teórico y referencias.
- **16 de diciembre de 2026:** Hito 2. Metodología, resultados preliminares (ambos escenarios), precio de la incertidumbre, curva de decisión y sensibilidad de las cifras.
- **18 de enero de 2027:** Hito 3. Discusión, conclusiones y líneas futuras.
- **8 de febrero de 2027:** depósito de la memoria.
- **22 a 26 de febrero de 2027:** defensa.

Las fechas pueden variar según el calendario del trabajo.

## Cómo citar

Los metadatos están en [`CITATION.cff`](CITATION.cff). Mientras el trabajo no esté terminado:

```bibtex
@misc{uncertainty_estimation_tfm,
  author = {Carlos Eduardo Chavarria Mujica},
  title  = {Calibración, detección de errores y abstención: comparación de cinco métodos de incertidumbre},
  year   = {2027},
  note   = {Trabajo de Fin de Máster, VIU},
  url    = {https://github.com/08edu02/uncertainty-estimation-tfm}
}
```

## Licencia

Código bajo licencia **MIT**. Los conjuntos de datos tienen sus propias licencias (CC BY 4.0) y no forman parte de este repositorio.

## Referencias principales

- Guo, Pleiss, Sun y Weinberger (2017). *On Calibration of Modern Neural Networks*. ICML.
- Gal y Ghahramani (2016). *Dropout as a Bayesian Approximation*. ICML.
- Lakshminarayanan, Pritzel y Blundell (2017). *Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles*. NeurIPS.
- Angelopoulos y Bates (2021). *A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification*.
- Geifman y El-Yaniv (2017). *Selective Classification for Deep Neural Networks*. NeurIPS.
- Naeini, Cooper y Hauskrecht (2015). *Obtaining Well Calibrated Probabilities Using Bayesian Binning*. AAAI.
- Yang et al. (2023). *MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification*. Scientific Data.
- Yeh y Lien (2009). *The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients*. Expert Systems with Applications.

## Agradecimientos

A Albert Calvo, Ph.D., por su dirección de este Trabajo de Fin de Máster, y a la Universidad Internacional de Valencia (VIU), por el Máster en Inteligencia Artificial en el que se enmarca.
