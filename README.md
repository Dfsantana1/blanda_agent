# Módulo de Inferencia de Iluminación

Este proyecto implementa un módulo de inferencia basado en redes neuronales para predecir el valor de 'iluminación' cuando el sensor falla, utilizando las demás variables del sistema.

## Archivos del Proyecto

- `modelo_inferencia_iluminacion.py`: Script principal que entrena el modelo y realiza búsqueda de hiperparámetros
- `usar_modelo.py`: Script para usar el modelo entrenado y hacer predicciones
- `historico_percepciones.csv`: Dataset con las percepciones históricas del agente

## Requisitos

### Instalación de dependencias

**Opción 1: Usando entorno virtual (recomendado)**

```bash
# Crear entorno virtual
python3 -m venv venv

# Activar entorno virtual
source venv/bin/activate  # En macOS/Linux
# o
venv\Scripts\activate  # En Windows

# Instalar dependencias
pip install torch pandas numpy scikit-learn
```

**Opción 2: Instalación directa (si tienes pip configurado)**

```bash
pip install torch pandas numpy scikit-learn
# o
pip3 install torch pandas numpy scikit-learn
```

## Uso

### 1. Entrenar el modelo

**Importante:** Asegúrate de tener el entorno virtual activado antes de ejecutar.

```bash
# Activar entorno virtual (si no está activado)
source venv/bin/activate  # En macOS/Linux

# Ejecutar el script principal para entrenar el modelo
python modelo_inferencia_iluminacion.py
```

Este script:
- Carga y preprocesa los datos del CSV
- Prueba 8 configuraciones diferentes de hiperparámetros
- Selecciona el mejor modelo basado en R²
- Guarda el modelo entrenado y los escaladores

**Archivos generados:**
- `mejor_modelo_iluminacion.pth`: Modelo entrenado
- `escaladores.pkl`: Normalizadores de datos
- `info_modelo.json`: Información del modelo
- `resultados_hiperparametros.json`: Resultados de todas las configuraciones probadas

### 2. Usar el modelo entrenado

**Importante:** Asegúrate de tener el entorno virtual activado.

```bash
# Activar entorno virtual (si no está activado)
source venv/bin/activate  # En macOS/Linux

# Ejecutar script de uso
python usar_modelo.py
```

O importar en tu código:

```python
from usar_modelo import cargar_modelo, predecir_iluminacion

# Cargar modelo
modelo, scaler_X, scaler_y, features = cargar_modelo()

# Hacer predicción
iluminacion = predecir_iluminacion(
    dia=3, hora='12:00', zona=2,
    estadoled1=1, lmled1=5000,
    estadoled2=1, lmled2=8000,
    movimiento=1, temperatura=22,
    modelo=modelo, scaler_X=scaler_X, scaler_y=scaler_y
)
print(f"Iluminación predicha: {iluminacion:.2f} lux")
```

## Estructura de Datos

### Variables de Entrada:
- `día`: [1-5] - Lunes a viernes
- `hora`: [06:00 - 19:00] - Formato 'HH:MM'
- `zona`: [1-3]
- `estadoled1`, `estadoled2`: [0-1] - Apagado/Encendido
- `lmled1`, `lmled2`: [0-10,000] - Lúmenes
- `movimiento`: [0-1] - Inactivo/Activo
- `temperatura`: [8-26] - Grados Celsius

### Variable de Salida:
- `iluminación`: [100-100,000] - Lux

## Características del Modelo

- **Arquitectura**: Red neuronal feedforward con múltiples capas ocultas
- **Función de pérdida**: MSE (Mean Squared Error)
- **Optimizador**: Adam
- **Regularización**: Dropout y Early Stopping
- **Métricas evaluadas**: MSE, MAE, RMSE, R², MAPE

## Configuraciones Probadas

El script prueba 8 configuraciones diferentes:
1. Red pequeña (64, 32)
2. Red mediana (128, 64, 32)
3. Red grande (256, 128, 64, 32)
4. Red con activación Tanh
5. Red con activación ELU
6. Red profunda (256, 256, 128, 64)
7. Red ancha (512, 256)
8. Red balanceada (128, 128, 64)

El mejor modelo se selecciona automáticamente basado en el coeficiente de determinación (R²).

## Notas

- El modelo se entrena en CPU por defecto, pero usa GPU si está disponible
- Los datos se dividen en: 64% entrenamiento, 16% validación, 20% prueba
- Se aplica normalización estándar a las características y MinMaxScaler al target
- El modelo incluye early stopping para evitar sobreentrenamiento

