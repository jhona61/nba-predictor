# 🏀 NBA Game Outcome Predictor

Proyecto de ciencia de datos que predice el resultado de partidos de la NBA usando estadísticas históricas de rendimiento de equipos, obtenidas directamente de la API oficial de la liga.

---

## 📋 Descripción del Proyecto

Este proyecto construye un pipeline completo de machine learning — desde la extracción de datos hasta la evaluación del modelo — para predecir si el equipo local gana o pierde un partido de NBA.

**Problem Statement:**
> Predecir si el equipo local gana un partido de NBA usando el promedio de estadísticas de rendimiento de los últimos 10 partidos de ambos equipos, como ejercicio de clasificación binaria con datos reales de la liga.

**Resultado del modelo ganador:**
- Accuracy: **61.1%** vs baseline tonto de 53.7%
- AUC-ROC: **0.672**
- Mejora sobre baseline: **+7.3 puntos porcentuales**

---

## 🗂️ Estructura del Proyecto

```
nba-predictor/
├── data/
│   ├── processed/          ← Datasets limpios y features engineered
│   │   ├── dataset_modelo.csv
│   │   └── dataset_modelo_v2.csv
│   └── raw/                ← Datos crudos de la API
│       └── partidos_raw.csv
├── models/                 ← Modelo final serializado (.pkl)
├── notebooks/
│   ├── 01_descarga_datos.ipynb   ← Extracción con nba_api
│   ├── 02_eda.ipynb              ← Análisis exploratorio completo
│   └── 03_modelo.ipynb           ← Modelado y evaluación
├── src/
│   └── features.py         ← Funciones de feature engineering
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 🔴 NBA Live Predictor (temporada 2026-27)

El modelo ya no es solo un ejercicio histórico: **predice cada día los partidos de la temporada en curso** y publica su accuracy real.

👉 **Dashboard en vivo:** https://jonathan-dev-pied.vercel.app/projects/nba-game-predictor/live

```
GitHub Actions (3 veces al día)
     ↓
API pública de ESPN → boxscores nuevos → data/live/team_games.csv
     ↓
Promedios móviles últimos 10 partidos (mismas features del modelo original)
     ↓
Regresión Logística congelada → predicciones de HOY → data/live/predictions_log.csv
     ↓
output/predictions.json  →  portafolio (Next.js, ISR cada 15 min)
```

**Reglas para que la evaluación sea honesta:**
- Solo se predicen partidos que **no han empezado**; cada predicción se guarda con su hora y **nunca se modifica**. El historial de commits del bot es la prueba.
- El modelo se entrena con temporadas completas anteriores y se **congela** toda la temporada.
- Los partidos jugados antes del lanzamiento se muestran aparte como **simulación** (cada uno usa solo datos previos a él), sin mezclarse con las predicciones en vivo.
- Cada predicción incluye los 3 factores que más la movieron (aporte de cada estadística al logit).

**Por qué ESPN y no `nba_api`:** stats.nba.com bloquea las peticiones desde servidores en la nube (como GitHub Actions); la API pública de ESPN responde de forma confiable y trae las mismas estadísticas de equipo.

### Correr el pipeline en local

```bash
pip install -r requirements-live.txt
python -m live.build_history 2024 2025 2026 2027   # historial (una vez)
python -m live.train --current 2027                # validación + modelo congelado
python -m live.update --backtest                   # simulación de lo ya jugado (una vez)
python -m live.update                              # corrida diaria
```

| Archivo | Qué hace |
|---|---|
| `live/espn.py` | Cliente de la API de ESPN (calendario y boxscores) |
| `live/features.py` | Promedios móviles y features local vs visitante (compartido entre entrenamiento y predicción) |
| `live/train.py` | Split temporal, validación y modelo final |
| `live/update.py` | Job diario: datos nuevos, predicciones, resultados y JSON para la web |
| `.github/workflows/daily-predictions.yml` | Programación en GitHub Actions |

---

## 📊 Pipeline de Datos

```
API (nba_api)
     ↓
Raw Data — 9,840 registros, 1 fila por equipo por partido
     ↓
Filtro temporada regular + codificación de variables
     ↓
Rolling Average — promedios móviles últimos 10 partidos
     ↓
Feature Engineering — variables diferenciales (LOCAL - VISITANTE)
     ↓
Merge local vs visitante por GAME_ID
     ↓
Dataset final — 4,837 partidos × 27 features
```

---

## 🔍 Análisis Exploratorio (EDA)

El EDA se realizó en 4 capas de profundidad:

**Capa 1 — Correlaciones:** Las features individuales tienen correlaciones bajas con el TARGET (máx. 0.133), lo cual es normal en predicción deportiva. Todas apuntan en la dirección correcta.

**Capa 2 — Features Diferenciales:** Las variables de diferencia (LOCAL - VISITANTE) tienen hasta 86% más poder predictivo que las variables individuales. `DIFF_FG_PCT`, `DIFF_PTS` y `DIFF_TOV` son las más importantes.

**Capa 3 — Evolución Temporal:** La ventaja local varía entre temporadas (53.4% en 2024 vs 57.3% en 2022), lo que motivó usar un split temporal en lugar de uno aleatorio.

**Capa 4 — Análisis por Equipo:** Existe alta heterogeneidad — los Boston Celtics ganan el 77.2% de sus partidos como locales mientras los Detroit Pistons solo el 31.1%.

---

## 🤖 Modelos Entrenados

Se entrenaron 3 modelos con hiperparámetro tuning usando `TimeSeriesSplit` para respetar la naturaleza temporal de los datos:

| Modelo | Accuracy | AUC-ROC |
|---|---|---|
| Baseline tonto (siempre local) | 0.537 | --- |
| Random Forest (tuneado) | 0.598 | 0.654 |
| XGBoost (tuneado) | 0.606 | 0.652 |
| **Regresión Logística** | **0.611** | **0.672** |

**Conclusión:** La Regresión Logística ganó porque el problema tiene estructura predominantemente lineal — las features diferenciales ya capturan la señal más importante de forma directa. Esto confirma el principio de la navaja de Occam: el modelo más simple que funcione, gana.

---

## 🛠️ Stack Tecnológico

- **Python 3.11**
- **nba_api** — extracción de datos de la NBA
- **pandas / numpy** — manipulación de datos
- **scikit-learn** — modelado y evaluación
- **XGBoost** — gradient boosting
- **matplotlib / seaborn** — visualización

---

## 🚀 Reproducir el Proyecto

### 1. Clona el repositorio
```bash
git clone https://github.com/jhona61/nba-predictor.git
cd nba-predictor
```

### 2. Crea y activa el entorno virtual
```bash
python -m venv nba_env
.\nba_env\Scripts\Activate.ps1   # Windows
source nba_env/bin/activate       # Mac/Linux
```

### 3. Instala dependencias
```bash
pip install -r requirements.txt
```

### 4. Ejecuta los notebooks en orden
```
notebooks/01_descarga_datos.ipynb  ← descarga datos de la API
notebooks/02_eda.ipynb             ← análisis exploratorio
notebooks/03_modelo.ipynb          ← entrenamiento y evaluación
```

---

## 📈 Resultados Visuales

| Distribuciones por clase | Correlaciones |
|---|---|
| ![EDA Distribuciones](data/processed/eda_distribuciones.png) | ![EDA Correlaciones](data/processed/eda_correlaciones.png) |

| Ventaja local por equipo | Modelo baseline |
|---|---|
| ![EDA Equipos](data/processed/eda_equipos.png) | ![Modelo](data/processed/modelo_baseline_resultados.png) |

---

## 🧠 Lecciones Aprendidas

- **Data leakage** es el error más costoso en ML — usar `.shift(1)` antes del rolling average es crítico para no "ver el futuro"
- **Split temporal** es obligatorio en datos de series de tiempo — el split aleatorio infla artificialmente las métricas
- **Feature engineering supera a la complejidad del modelo** — los diferenciales aportaron más que pasar de Regresión Logística a XGBoost
- **Las correlaciones bajas no significan mala señal** — en deportes, 0.10-0.15 ya es significativo

---

## 🔮 Trabajo Futuro

- Incorporar datos de lesiones y back-to-back games
- Modelado por tier de equipo (élite vs reconstrucción)
- Agregar features de momentum (racha de victorias/derrotas)
- Implementar una API REST con FastAPI para predicciones en tiempo real
- Dashboard interactivo con Streamlit

---

## 👤 Autor

**Jhonathan** — Estudiante de Ingeniería en Ciencias de la Computación  
Interés en ciencia de datos aplicada a analítica deportiva  
[GitHub](https://github.com/jhona61)

---

*Datos obtenidos de stats.nba.com via nba_api. Temporadas 2021-22 a 2024-25.*
