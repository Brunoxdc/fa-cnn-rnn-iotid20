# Detección de intrusiones en redes IoT con deep learning

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow%20%2F%20Keras-FF6F00?logo=tensorflow&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
[![Licencia: MIT](https://img.shields.io/badge/Licencia-MIT-green.svg)](LICENSE)
[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Brunoxdc/fa-cnn-rnn-iotid20/blob/main/notebooks/replica_FA_CNN_RNN_IoTID20.ipynb)

Este proyecto detecta ataques en el tráfico de red de una casa inteligente. Reconstruye en Python el modelo **FA-CNN-RNN** de un artículo científico de 2026 y agrega controles propios para comprobar si sus métricas se sostienen: una auditoría de datos duplicados, una comparación con Random Forest y una repetición sin filas repetidas.

**Contenido:** [Qué hace](#qué-hace-el-modelo) · [Experimentos](#experimentos) · [Resultados](#resultados) · [Cómo ejecutarlo](#cómo-ejecutarlo) · [Datos](#datos) · [Supuestos](#supuestos-de-la-réplica) · [Limitaciones](#limitaciones) · [Estructura](#estructura)

> **In English:** Independent replication of a hybrid CNN-RNN intrusion detection model for IoT networks (IoTID20 dataset), with Firefly feature selection, a Random Forest baseline and a train/test leakage check.

## Artículo replicado

> Zayed, S. M., Alshathri, S., & El-Shafai, W. (2026). *Firefly Algorithm Optimized Hybrid Deep Learning Framework for Intrusion Detection in IoT Environments*. International Journal of Computational Intelligence Systems, 19, 158. https://doi.org/10.1007/s44196-026-01178-2

Curso **Propuesta de Investigación 2026-2**, Ingeniería de Sistemas, Universidad de Lima. Semana 13: replicar un artículo.

## Qué hace el modelo

Un IDS (sistema de detección de intrusiones) que clasifica cada flujo de red de una casa inteligente como **normal** o **ataque**:

1. **SMOTE** crea ejemplos sintéticos de la clase minoritaria, pero solo en entrenamiento.
2. El **Firefly Algorithm** busca qué columnas usar. Cada luciérnaga es un subconjunto de columnas, brilla más si detecta mejor con menos columnas, y las demás se mueven hacia las que brillan más.
3. La red **CNN-RNN** tiene dos ramas en paralelo. Una Conv1D busca patrones entre columnas vecinas y una RNN las lee como secuencia. Las dos se concatenan antes de la salida sigmoide.

![Workflow](docs/workflow.png)

## Experimentos

| ID | Qué prueba | Por qué |
|---|---|---|
| E0 | Auditoría: desbalance, duplicados exactos, % del test que ya aparece en train | Saber si la partición aleatoria infla las métricas |
| E1 | **Réplica fiel**: 70/30 + SMOTE + Firefly + CNN-RNN (10 épocas, batch 64) | Comparar con el 98.2% del paper |
| E2 | Ablación: CNN-RNN sin Firefly | El paper reporta 94.2% |
| E3 | Baseline: Random Forest con las mismas columnas | ¿Hace falta deep learning? |
| E4 | E1 y E3 **sin filas duplicadas** | Control de fuga de información |

## Resultados

<!-- RESULTADOS:INICIO -->
**Auditoría de IoTID20**

| Filas | Únicas | Duplicados | Normal | Ataque | Test visto en train (partición aleatoria) |
|---|---|---|---|---|---|
| 625,783 | 260,852 | 58.3% | 40,073 | 585,710 | 64.5% |

**Firefly:** eligió 31 de 69 columnas (fitness 0.9886, 30 s).

**Métricas en el conjunto de prueba** (clase positiva = ataque; batch 64, 10 épocas, SimpleRNN)

| experimento | modelo | particion | n_features | accuracy | precision | recall | f1 | f1_macro | recall_normal | mcc |
|---|---|---|---|---|---|---|---|---|---|---|
| E1 | FA-CNN-RNN | aleatoria | 31 | 0.9685 | 0.9961 | 0.9702 | 0.9830 | 0.8882 | 0.9439 | 0.7886 |
| E2 | CNN-RNN (sin FA) | aleatoria | 69 | 0.9689 | 0.9969 | 0.9698 | 0.9831 | 0.8901 | 0.9553 | 0.7935 |
| E3 | Random Forest (FA) | aleatoria | 31 | 0.9990 | 0.9993 | 0.9996 | 0.9995 | 0.9959 | 0.9900 | 0.9919 |
| E4 | FA-CNN-RNN | sin duplicados | 31 | 0.9659 | 0.9921 | 0.9695 | 0.9807 | 0.9166 | 0.9350 | 0.8376 |
| E4 | Random Forest (FA) | sin duplicados | 31 | 0.9967 | 0.9981 | 0.9982 | 0.9982 | 0.9913 | 0.9840 | 0.9827 |

Paper (IoTID20, binario): FA-CNN-RNN 98.2% · CNN-RNN 94.2% de accuracy.

![Comparación](figures/comparacion_paper_vs_replica.png)
<!-- RESULTADOS:FIN -->

### Qué muestran

- **La réplica se acerca al paper, pero no lo alcanza:** 96.9% de accuracy frente al 98.2% reportado.
- **Firefly no mejoró el resultado:** con y sin selección de columnas la red queda en 96.9%. Lo que sí logra es usar 31 columnas en vez de 69. El paper reporta una mejora de 94.2% a 98.2%.
- **Random Forest supera a la red** con las mismas columnas: 99.9% de accuracy y MCC de 0.99, frente a 0.79.
- **Hay muchos duplicados, pero su efecto en la accuracy es pequeño:** el 58.3% de las filas está repetido y el 64.5% del test ya aparece en train. Aun así, sin duplicados la red baja solo de 96.9% a 96.6%.
- **La accuracy sola engaña:** como el 93.6% de los flujos son ataques, responder siempre "ataque" ya daría 93.6%. Por eso se reportan también F1 macro, recall de la clase normal y MCC.

Son resultados de una sola corrida, así que las diferencias pequeñas pueden deberse al azar. Se obtuvieron con batch 64 y 10 épocas en una CPU de 4 núcleos, con Python 3.13, TensorFlow 2.22.1 y scikit-learn 1.10.0. Las tres redes se entrenaron en paralelo, por lo que los tiempos de `results/metrics.csv` son solo referenciales.

## Cómo ejecutarlo

### Opción A: Google Colab (recomendado)

Abre `notebooks/replica_FA_CNN_RNN_IoTID20.ipynb` en Colab, elige **Entorno de ejecución → GPU** y ejecuta todo. El notebook clona este repo, descarga IoTID20 de Kaggle con `kagglehub` (sin login) y corre los cinco experimentos.

### Opción B: local

```bash
pip install -r requirements.txt
python run_experiments.py                  # descarga IoTID20 de Kaggle
python run_experiments.py --data ruta.csv  # o usa tu CSV
python run_experiments.py --fast           # batch 256: ~4x más rápido, menos fiel
python scripts/update_readme.py            # pega los resultados en este README
```

Para probar el pipeline sin descargar el dataset:

```bash
python scripts/make_synthetic.py data/sint.csv 15000
python run_experiments.py --data data/sint.csv --fast
```

Los números que salen con estos datos sintéticos **no** son resultados. Ojo: reemplazan los archivos de `results/` y `figures/`; para recuperar los reales usa `git restore results figures`.

## Datos

**IoTID20** (Ullah & Mahmoud, 2020): 625,783 flujos extraídos con CICFlowMeter de una casa inteligente con un parlante SKT NUGU y una cámara EZVIZ. Es público para uso académico. Las copias usadas son [Kaggle `rohulaminlabid/iotid20-dataset`](https://www.kaggle.com/datasets/rohulaminlabid/iotid20-dataset) y [la página de los autores](https://sites.google.com/view/iot-network-intrusion-dataset).

El paper también usa NF-BoT-IoT-v2 (1.9 M flujos, Universidad de Queensland). Esta réplica se limita a IoTID20 por tiempo de cómputo.

## Supuestos de la réplica

El paper indica que el código y los datos están *"available upon request from the corresponding author"*, así que el pipeline se reconstruyó desde el texto. Lo que el paper **no especifica** se resolvió así (todo está en `src/config.py`):

| Detalle no especificado | Decisión |
|---|---|
| Tipo de RNN (LSTM/GRU/simple) | `SimpleRNN`; el paper solo menciona GRU como trabajo futuro |
| Clasificador del fitness del Firefly | Árbol de decisión (profundidad 10) sobre 10,000 filas |
| Fórmula del fitness | `0.99·accuracy + 0.01·(1 − k/n)` |
| β del Firefly | 0.1. El paper lo describe a la vez como aleatoriedad y como atracción |
| Columnas eliminadas | Flow_ID, Src_IP, Dst_IP, Timestamp y las columnas constantes |
| k de SMOTE | 5 |
| Normalización | MinMax ajustado solo en train |

## Limitaciones

- Solo clasifica normal o ataque; no distingue el tipo de ataque.
- Usa un solo dataset y una sola partición con semilla fija (42), sin validación cruzada.
- En E4 se reutilizan las columnas que Firefly eligió en E1, antes de quitar los duplicados. Las filas se separan de nuevo, así que esa selección pudo ver filas que en E4 están en el test.

## Estructura

```
├── run_experiments.py        # orquesta E0–E4
├── src/
│   ├── config.py             # hiperparámetros ([PAPER] vs [SUPUESTO])
│   ├── data.py               # carga, limpieza, auditoría, SMOTE
│   ├── firefly.py            # Firefly Algorithm binario
│   ├── model.py              # CNN-RNN en Keras
│   └── evaluate.py           # métricas y gráficas
├── notebooks/                # notebook para Colab
├── scripts/                  # datos sintéticos, diagrama, README
├── docs/                     # diagrama del pipeline
├── requirements.txt
├── results/                  # metrics.csv, summary.json
└── figures/                  # matrices de confusión, convergencia, comparación
```

## Referencias

- Zayed, S. M., Alshathri, S., & El-Shafai, W. (2026). Int. J. Comput. Intell. Syst., 19, 158.
- Ullah, I., & Mahmoud, Q. H. (2020). A Scheme for Generating a Dataset for Anomalous Activity Detection in IoT Networks. Canadian AI 2020.

## Autor y licencia

Autor de la réplica: Bruno Castillo (Universidad de Lima). Código bajo licencia [MIT](LICENSE). El modelo original es de Zayed, Alshathri y El-Shafai.
