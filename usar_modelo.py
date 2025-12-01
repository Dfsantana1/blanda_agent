"""
Script para usar el modelo entrenado de inferencia de iluminación
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import pickle
import json

def cargar_modelo(ruta_modelo='mejor_modelo_iluminacion.pth', ruta_escaladores='escaladores.pkl'):
    """Carga el modelo y los escaladores"""
    # Cargar escaladores
    with open(ruta_escaladores, 'rb') as f:
        escaladores = pickle.load(f)
    
    # Cargar modelo (weights_only=False porque el checkpoint contiene objetos numpy)
    checkpoint = torch.load(ruta_modelo, map_location='cpu', weights_only=False)
    
    # Recrear arquitectura del modelo
    # Definir la clase RedNeuronal localmente
    class RedNeuronal(nn.Module):
        def __init__(self, input_size, hidden_sizes, dropout_rate=0.0, activation='relu'):
            super(RedNeuronal, self).__init__()
            layers = []
            prev_size = input_size
            for hidden_size in hidden_sizes:
                layers.append(nn.Linear(prev_size, hidden_size))
                if activation == 'relu':
                    layers.append(nn.ReLU())
                elif activation == 'tanh':
                    layers.append(nn.Tanh())
                elif activation == 'elu':
                    layers.append(nn.ELU())
                else:
                    layers.append(nn.ReLU())
                if dropout_rate > 0:
                    layers.append(nn.Dropout(dropout_rate))
                prev_size = hidden_size
            layers.append(nn.Linear(prev_size, 1))
            self.network = nn.Sequential(*layers)
        def forward(self, x):
            return self.network(x)
    
    modelo = RedNeuronal(
        input_size=checkpoint['input_size'],
        hidden_sizes=checkpoint['model_config']['hidden_sizes'],
        dropout_rate=checkpoint['model_config']['dropout_rate'],
        activation=checkpoint['model_config']['activation']
    )
    
    modelo.load_state_dict(checkpoint['model_state_dict'])
    modelo.eval()
    
    return modelo, escaladores['scaler_X'], escaladores['scaler_y'], checkpoint['feature_names']


def predecir_iluminacion(dia, hora, zona, estadoled1, lmled1, estadoled2, lmled2, 
                         movimiento, temperatura, modelo, scaler_X, scaler_y):
    """
    Predice la iluminación basada en las características de entrada
    
    Parámetros:
    - dia: [1-5] - Lunes a viernes
    - hora: string formato 'HH:MM' o número
    - zona: [1-3]
    - estadoled1, estadoled2: [0-1]
    - lmled1, lmled2: [0-10000]
    - movimiento: [0-1]
    - temperatura: [8-26]
    
    Retorna:
    - Predicción de iluminación en lux
    """
    # Convertir hora a numérico
    if isinstance(hora, str) and ':' in hora:
        h, m = hora.split(':')
        hora_numerica = int(h) + int(m) / 60.0
    else:
        hora_numerica = float(hora)
    
    # Crear vector de características
    features = np.array([[
        dia,
        hora_numerica,
        zona,
        estadoled1,
        lmled1,
        estadoled2,
        lmled2,
        movimiento,
        temperatura
    ]])
    
    # Normalizar
    features_scaled = scaler_X.transform(features)
    
    # Predecir
    with torch.no_grad():
        features_tensor = torch.FloatTensor(features_scaled)
        prediccion_scaled = modelo(features_tensor).squeeze().numpy()
    
    # Desnormalizar
    prediccion = scaler_y.inverse_transform(prediccion_scaled.reshape(-1, 1))[0, 0]
    
    return max(100, min(100000, prediccion))  # Asegurar rango válido


# Ejemplo de uso
if __name__ == "__main__":
    print("Cargando modelo...")
    modelo, scaler_X, scaler_y, feature_names = cargar_modelo()
    
    print("Modelo cargado exitosamente!")
    print(f"Características: {feature_names}")
    
    # Ejemplo 1: Día laboral, mediodía, zona 2
    print("\n--- Ejemplo 1 ---")
    print("Día: 3 (Miércoles)")
    print("Hora: 12:00")
    print("Zona: 2")
    print("LED1: Encendido (1), 5000 lm")
    print("LED2: Encendido (1), 8000 lm")
    print("Movimiento: Activo (1)")
    print("Temperatura: 22°C")
    
    prediccion1 = predecir_iluminacion(
        dia=3, hora='12:00', zona=2,
        estadoled1=1, lmled1=5000,
        estadoled2=1, lmled2=8000,
        movimiento=1, temperatura=22,
        modelo=modelo, scaler_X=scaler_X, scaler_y=scaler_y
    )
    print(f"\nPredicción de iluminación: {prediccion1:.2f} lux")
    
    # Ejemplo 2: Noche, zona 1
    print("\n--- Ejemplo 2 ---")
    print("Día: 5 (Viernes)")
    print("Hora: 19:00")
    print("Zona: 1")
    print("LED1: Apagado (0), 0 lm")
    print("LED2: Encendido (1), 2000 lm")
    print("Movimiento: Activo (1)")
    print("Temperatura: 15°C")
    
    prediccion2 = predecir_iluminacion(
        dia=5, hora='19:00', zona=1,
        estadoled1=0, lmled1=0,
        estadoled2=1, lmled2=2000,
        movimiento=1, temperatura=15,
        modelo=modelo, scaler_X=scaler_X, scaler_y=scaler_y
    )
    print(f"\nPredicción de iluminación: {prediccion2:.2f} lux")
    
    # Ejemplo 3: Mañana temprano
    print("\n--- Ejemplo 3 ---")
    print("Día: 1 (Lunes)")
    print("Hora: 06:00")
    print("Zona: 3")
    print("LED1: Apagado (0), 0 lm")
    print("LED2: Apagado (0), 0 lm")
    print("Movimiento: Inactivo (0)")
    print("Temperatura: 10°C")
    
    prediccion3 = predecir_iluminacion(
        dia=1, hora='06:00', zona=3,
        estadoled1=0, lmled1=0,
        estadoled2=0, lmled2=0,
        movimiento=0, temperatura=10,
        modelo=modelo, scaler_X=scaler_X, scaler_y=scaler_y
    )
    print(f"\nPredicción de iluminación: {prediccion3:.2f} lux")

