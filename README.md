# 🏦 Fintech Portfolio - Elias Mercado

**Portfolio profesional de 3 proyectos fintech production-ready**

Desarrollado para demostrar habilidades en Data Science, Machine Learning y Backend Development.

---

## 📂 Proyectos

### 1️⃣ Credit Scoring System
**Objetivo:** Predecir riesgo de default en préstamos

- ✅ **Métrica clave:** AUC 0.78
- 🛠️ **Stack:** scikit-learn, pandas, numpy
- 🎯 **Features:** División temporal, optimización de threshold basada en costos
- 📝 [Ver documentación completa](./01-credit-scoring/README.md)

```bash
cd 01-credit-scoring
python src/train.py
```

---

### 2️⃣ Payment Processing API
**Objetivo:** API REST segura para procesamiento de pagos

- ✅ **Features:** JWT auth, validación Luhn, idempotencia, reembolsos
- 🛠️ **Stack:** FastAPI, SQLAlchemy, Pydantic, JWT
- 🎯 **Capacidades:** Autenticación, pagos, reembolsos, health checks
- 📝 [Ver documentación completa](./02-payment-api/README.md)

```bash
cd 02-payment-api
uvicorn app.main:app --reload
# Documentación en: http://localhost:8000/docs
```

---

### 3️⃣ Fraud Detection Engine
**Objetivo:** Detección en tiempo real de transacciones fraudulentas

- ✅ **Métricas:** ROC-AUC 0.87, PR-AUC 0.68
- 🛠️ **Stack:** scikit-learn, pandas, numpy
- 🎯 **Features:** Feature engineering temporal, optimización de costos
- 📝 [Ver documentación completa](./03-fraud-detection/README.md)

```bash
cd 03-fraud-detection
python src/train.py
```

---

## 🚀 Quick Start

### Instalación

```bash
# Clonar repositorio
git clone https://github.com/TU_USUARIO/fintech-portfolio.git
cd fintech-portfolio

# Instalar dependencias generales
pip install -r requirements.txt

# O instalar por proyecto:
pip install -r 01-credit-scoring/requirements.txt
pip install -r 02-payment-api/requirements.txt
pip install -r 03-fraud-detection/requirements.txt
```

### Ejecutar proyectos

```bash
# Credit Scoring
cd 01-credit-scoring
python src/train.py

# Payment API
cd 02-payment-api
uvicorn app.main:app --reload
# Abre http://localhost:8000/docs

# Fraud Detection
cd 03-fraud-detection
python src/train.py
```

---

## 📊 Métricas de Rendimiento

| Proyecto | Métrica | Target | Descripción |
|----------|---------|--------|-------------|
| Credit Scoring | AUC-ROC | 0.78 | Capacidad de discriminación |
| Credit Scoring | Sensibilidad | 0.70 | Detección de defaults |
| Fraud Detection | ROC-AUC | 0.87 | Clasificación general |
| Fraud Detection | PR-AUC | 0.68 | Precisión en fraudes |
| Payment API | Latency | <200ms | Tiempo de respuesta |

---

## 🔧 Tecnologías Utilizadas

### Machine Learning & Data Science
- **scikit-learn**: Modelos de ML
- **pandas**: Manipulación de datos
- **numpy**: Operaciones numéricas

### Backend & API
- **FastAPI**: Framework web moderno
- **SQLAlchemy**: ORM para bases de datos
- **Pydantic**: Validación de datos
- **JWT**: Autenticación segura

---

## 📁 Estructura del Proyecto

```
fintech-portfolio/
├── 01-credit-scoring/       # Sistema de scoring crediticio
│   ├── src/
│   │   ├── data.py          # Carga de datos
│   │   ├── features.py      # Feature engineering
│   │   ├── model.py         # Modelo ML
│   │   └── train.py         # Pipeline de entrenamiento
│   └── requirements.txt
│
├── 02-payment-api/          # API de procesamiento de pagos
│   ├── app/
│   │   ├── main.py          # Endpoints principales
│   │   ├── auth.py          # Autenticación JWT
│   │   ├── database.py      # Modelos de BD
│   │   └── models.py        # Modelos Pydantic
│   └── requirements.txt
│
├── 03-fraud-detection/      # Motor de detección de fraude
│   ├── src/
│   │   ├── data.py          # Generación de datos
│   │   ├── features.py      # Feature engineering
│   │   ├── model.py         # Modelo de detección
│   │   └── train.py         # Pipeline de entrenamiento
│   └── requirements.txt
│
├── requirements.txt         # Dependencias generales
├── .gitignore
└── README.md
```

---

## 💼 Habilidades Demostradas

✅ **Machine Learning**
- Modelos de clasificación (Logistic Regression)
- Feature engineering
- Optimización de hiperparámetros
- Métricas de negocio (ROC-AUC, PR-AUC)

✅ **Backend Development**
- APIs REST con FastAPI
- Autenticación JWT
- Bases de datos SQL (SQLAlchemy)
- Validación de datos (Pydantic)

✅ **Software Engineering**
- Código modular y mantenible
- Separación de responsabilidades
- Documentación clara
- Buenas prácticas de Python

✅ **Data Science**
- Análisis exploratorio
- División temporal de datos
- Prevención de data leakage
- Evaluación de modelos

---

## 👤 Sobre Mí

**Elias Mercado**

- 📚 Licenciado en Administración
- 💻 Programador Python especializado en Data Science
- 🎯 **Stack:** Python, SQL, FastAPI, scikit-learn, pandas
- 🚀 **Objetivo:** Data Scientist / ML Engineer en **Globant** o **Mercado Libre**

---

## 📫 Contacto

- GitHub: [Tu GitHub]
- LinkedIn: [Tu LinkedIn]
- Email: [Tu Email]

---

## 📝 Licencia

Este proyecto es de código abierto bajo la licencia MIT.
