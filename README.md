# 🛡️ Click Fraud Detection System (ML-01)

Este proyecto implementa un pipeline de aprendizaje automático de extremo a extremo diseñado para identificar el fraude de clics en campañas publicitarias digitales. El sistema está optimizado para la **medibilidad** y la **interpretabilidad**, permitiendo una auditoría clara de cada decisión tomada por el modelo.

## 📊 Medibilidad y KPIs (Super Medible)

El éxito de este sistema se mide a través de métricas críticas que impactan directamente el ROI publicitario:

### 1. Métricas de Rendimiento del Modelo (Resultados Finales)
Tras las iteraciones de optimización, el modelo alcanzó los siguientes niveles de rendimiento:

| Métrica | Valor Alcanzado | Impacto en el Negocio |
| :--- | :--- | :--- |
| **ROC-AUC** | **0.9229** | Excelente capacidad de discriminación entre fraude y tráfico real. |
| **Recall (Clase 1)** | **67%** | Captura la gran mayoría del fraude inyectado en el sistema. |
| **Precision (Clase 1)** | **52%** | Eficiencia operativa: 1 de cada 2 alertas es fraude real. |
| **F1-Score** | **0.58** | Balance óptimo para la detección automatizada. |
| **Accuracy** | **92%** | Fiabilidad general del sistema. |

### 2. KPIs de Ingeniería de Características
Monitoreamos variables clave que delatan patrones robóticos:
- **Click Velocity:** Número de clics por IP en ventanas de 60 segundos. (Umbrales de sospecha > 10).
- **IP Repetition:** Frecuencia acumulada de una IP específica.
- **Time-Between-Clicks:** Latencia entre interacciones del mismo usuario.

### 3. Explicabilidad (SHAP)
Cada predicción es medible en términos de influencia:
- **SHAP Summary:** Identifica qué características (ej. `click_velocity`) están impulsando globalmente las alertas de fraude.
- **SHAP Waterfall:** Desglose exacto de por qué un clic individual fue marcado como sospechoso.

---

## 🏗️ Arquitectura del Pipeline

El pipeline se divide en cuatro etapas modulares y medibles:

1.  **Generación de Datos (`data_generator.py`):** Simula tráfico publicitario real con inyección controlada de patrones de fraude (velocidad, repetición de IPs).
2.  **Ingeniería de Características (`features.py`):** Transforma timestamps brutos en métricas de comportamiento (velocidad de clic, huella digital del dispositivo).
3.  **Entrenamiento del Modelo (`model.py`):** Entrena un clasificador de alto rendimiento y genera un informe de clasificación detallado.
4.  **Explicación del Modelo (`explain.py`):** Genera visualizaciones SHAP para auditar el "razonamiento" del modelo.

---

## 🚀 Instalación y Uso

### Requisitos Previos
- Python 3.9+
- Pip (gestor de paquetes)

### Configuración
```bash
pip install -r requirements.txt
```

### Ejecución
Para ejecutar el pipeline completo:
```bash
python main.py
```

## Demo Interactiva (Backend + Frontend)

Además del pipeline de entrenamiento, el proyecto incluye una demo en tiempo real que visualiza la detección mientras ocurre.

### Levantar con Docker (recomendado)

```bash
# Desde ml-01/
DOCKER_USER=tu_usuario docker compose up --build
```

| Servicio | URL |
|---|---|
| Frontend (demo) | http://localhost:3000 |
| API (Swagger) | http://localhost:8001/docs |

### Levantar manualmente

```bash
# Terminal 1 — Backend API
cd backend && bash start.sh   # :8001

# Terminal 2 — Frontend
cd frontend && bash start.sh  # :3000 (abre el browser automáticamente)
```

### Flujo de la demo

1. Haz clic manual en los banners → el modelo clasifica **LEGÍTIMO**
2. Activa **Bot Agent** → `click_velocity_1m`, `ip_repetitions` y `time_between_clicks` se disparan → **FRAUDE**
3. Observa en el Panel de Features cómo cambian las 16 variables del modelo en tiempo real

---

## 📁 Estructura del Proyecto

```text
ml-01/
├── main.py                  # Orquestador del pipeline de entrenamiento
├── model.py                 # Entrenamiento y evaluación (GridSearchCV)
├── features.py              # Ingeniería de las 16 características
├── data_generator.py        # Generación de datos sintéticos
├── explain.py               # Gráficos SHAP
├── click_fraud_model.pkl    # Modelo entrenado (artefacto)
├── docker-compose.yml       # Orquestación backend + frontend
├── backend/
│   ├── main.py              # FastAPI — POST /click, GET /health
│   ├── Dockerfile
│   └── requirements.txt
├── frontend/
│   ├── index.html           # Demo interactiva (HTML/CSS/JS puro)
│   ├── Dockerfile           # nginx:alpine
│   └── start.sh
└── memoria/
    └── index.html           # Memoria técnica (imprimible a PDF)
```

---

## 📈 Resultados Esperados
Al finalizar la ejecución, el sistema generará el archivo `click_fraud_model.pkl` y los reportes visuales en el directorio raíz. Estos artefactos permiten a los equipos de marketing y seguridad tomar decisiones basadas en datos cuantificables.
