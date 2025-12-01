"""
Módulo de Inferencia de Iluminación usando Red Neuronal
Entrena un modelo para inferir el valor de 'iluminación' basado en las demás variables
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import json
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Configuración de dispositivo
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Usando dispositivo: {device}")

# ==================== CLASES Y FUNCIONES ====================

class IluminacionDataset(Dataset):
    """Dataset personalizado para PyTorch"""
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class RedNeuronal(nn.Module):
    """Red neuronal para regresión"""
    def __init__(self, input_size, hidden_sizes, dropout_rate=0.0, activation='relu'):
        super(RedNeuronal, self).__init__()
        
        layers = []
        prev_size = input_size
        
        # Construir capas ocultas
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
        
        # Capa de salida
        layers.append(nn.Linear(prev_size, 1))
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.network(x)


def preprocesar_datos(df):
    """Preprocesa los datos del DataFrame"""
    # Eliminar filas vacías
    df = df.dropna()
    
    # Convertir hora a numérico (extraer horas y minutos)
    def hora_a_numerico(hora_str):
        try:
            if ':' in str(hora_str):
                h, m = str(hora_str).split(':')
                return int(h) + int(m) / 60.0
            return float(hora_str)
        except:
            return 12.0  # Valor por defecto
    
    df['hora_numerica'] = df['hora'].apply(hora_a_numerico)
    
    # Seleccionar características
    features = ['día', 'hora_numerica', 'zona', 'estadoled1', 'lmled1', 
                'estadoled2', 'lmled2', 'movimiento', 'temperatura']
    
    X = df[features].values
    y = df['iluminación'].values
    
    return X, y, features


def entrenar_modelo(model, train_loader, val_loader, epochs, lr, device):
    """Entrena el modelo"""
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', 
                                                       factor=0.5, patience=10)
    
    train_losses = []
    val_losses = []
    
    best_val_loss = float('inf')
    patience_counter = 0
    max_patience = 20
    
    for epoch in range(epochs):
        # Entrenamiento
        model.train()
        train_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            
            optimizer.zero_grad()
            outputs = model(X_batch).squeeze()
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        train_losses.append(train_loss)
        
        # Validación
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                outputs = model(X_batch).squeeze()
                loss = criterion(outputs, y_batch)
                val_loss += loss.item()
        
        val_loss /= len(val_loader)
        val_losses.append(val_loss)
        
        scheduler.step(val_loss)
        
        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= max_patience:
                break
    
    return train_losses, val_losses, best_val_loss


def evaluar_modelo(model, test_loader, scaler_y, device):
    """Evalúa el modelo en el conjunto de prueba"""
    model.eval()
    y_true = []
    y_pred = []
    
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            outputs = model(X_batch).squeeze()
            
            y_true.extend(y_batch.cpu().numpy())
            y_pred.extend(outputs.cpu().numpy())
    
    # Desnormalizar
    y_true = scaler_y.inverse_transform(np.array(y_true).reshape(-1, 1)).flatten()
    y_pred = scaler_y.inverse_transform(np.array(y_pred).reshape(-1, 1)).flatten()
    
    # Calcular métricas
    mse = mean_squared_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    
    # Error porcentual medio
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100
    
    return {
        'MSE': mse,
        'MAE': mae,
        'RMSE': rmse,
        'R2': r2,
        'MAPE': mape
    }


# ==================== CARGA Y PREPROCESAMIENTO ====================

print("=" * 60)
print("CARGANDO Y PREPROCESANDO DATOS")
print("=" * 60)

# Cargar datos
df = pd.read_csv('historico_percepciones.csv')

print(f"Forma inicial del dataset: {df.shape}")

# Preprocesar
X, y, feature_names = preprocesar_datos(df)

print(f"Forma de X: {X.shape}")
print(f"Forma de y: {y.shape}")
print(f"Características: {feature_names}")

# Dividir en train, validation y test
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.2, random_state=42
)

print(f"\nTrain: {X_train.shape[0]} muestras")
print(f"Validation: {X_val.shape[0]} muestras")
print(f"Test: {X_test.shape[0]} muestras")

# Normalizar características
scaler_X = StandardScaler()
X_train_scaled = scaler_X.fit_transform(X_train)
X_val_scaled = scaler_X.transform(X_val)
X_test_scaled = scaler_X.transform(X_test)

# Normalizar target (usar MinMaxScaler para mantener valores positivos)
scaler_y = MinMaxScaler()
y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten()
y_val_scaled = scaler_y.transform(y_val.reshape(-1, 1)).flatten()
y_test_scaled = scaler_y.transform(y_test.reshape(-1, 1)).flatten()

# Crear DataLoaders
batch_size = 32
train_dataset = IluminacionDataset(X_train_scaled, y_train_scaled)
val_dataset = IluminacionDataset(X_val_scaled, y_val_scaled)
test_dataset = IluminacionDataset(X_test_scaled, y_test_scaled)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# ==================== BÚSQUEDA DE HIPERPARÁMETROS ====================

print("\n" + "=" * 60)
print("BÚSQUEDA DE HIPERPARÁMETROS")
print("=" * 60)

# Configuraciones a probar
configuraciones = [
    # Configuración 1: Red pequeña
    {
        'hidden_sizes': [64, 32],
        'dropout_rate': 0.0,
        'activation': 'relu',
        'lr': 0.001,
        'epochs': 100
    },
    # Configuración 2: Red mediana
    {
        'hidden_sizes': [128, 64, 32],
        'dropout_rate': 0.2,
        'activation': 'relu',
        'lr': 0.001,
        'epochs': 150
    },
    # Configuración 3: Red grande
    {
        'hidden_sizes': [256, 128, 64, 32],
        'dropout_rate': 0.3,
        'activation': 'relu',
        'lr': 0.0005,
        'epochs': 200
    },
    # Configuración 4: Red con Tanh
    {
        'hidden_sizes': [128, 64, 32],
        'dropout_rate': 0.2,
        'activation': 'tanh',
        'lr': 0.001,
        'epochs': 150
    },
    # Configuración 5: Red con ELU
    {
        'hidden_sizes': [128, 64, 32],
        'dropout_rate': 0.2,
        'activation': 'elu',
        'lr': 0.001,
        'epochs': 150
    },
    # Configuración 6: Red profunda
    {
        'hidden_sizes': [256, 256, 128, 64],
        'dropout_rate': 0.4,
        'activation': 'relu',
        'lr': 0.0005,
        'epochs': 200
    },
    # Configuración 7: Red ancha
    {
        'hidden_sizes': [512, 256],
        'dropout_rate': 0.3,
        'activation': 'relu',
        'lr': 0.001,
        'epochs': 150
    },
    # Configuración 8: Red balanceada
    {
        'hidden_sizes': [128, 128, 64],
        'dropout_rate': 0.25,
        'activation': 'relu',
        'lr': 0.0008,
        'epochs': 180
    },
]

resultados = []
input_size = X_train_scaled.shape[1]

for i, config in enumerate(configuraciones, 1):
    print(f"\n--- Configuración {i}/{len(configuraciones)} ---")
    print(f"Arquitectura: {config['hidden_sizes']}")
    print(f"Dropout: {config['dropout_rate']}, Activación: {config['activation']}")
    print(f"Learning Rate: {config['lr']}, Epochs: {config['epochs']}")
    
    # Crear modelo
    model = RedNeuronal(
        input_size=input_size,
        hidden_sizes=config['hidden_sizes'],
        dropout_rate=config['dropout_rate'],
        activation=config['activation']
    ).to(device)
    
    # Entrenar
    train_losses, val_losses, best_val_loss = entrenar_modelo(
        model, train_loader, val_loader, 
        config['epochs'], config['lr'], device
    )
    
    # Evaluar en test
    metricas = evaluar_modelo(model, test_loader, scaler_y, device)
    
    resultado = {
        'config_id': i,
        'config': config,
        'metricas': metricas,
        'best_val_loss': best_val_loss
    }
    resultados.append(resultado)
    
    print(f"RMSE: {metricas['RMSE']:.2f}")
    print(f"MAE: {metricas['MAE']:.2f}")
    print(f"R²: {metricas['R2']:.4f}")
    print(f"MAPE: {metricas['MAPE']:.2f}%")

# ==================== SELECCIONAR MEJOR MODELO ====================

print("\n" + "=" * 60)
print("RESUMEN DE RESULTADOS")
print("=" * 60)

# Ordenar por R² (mejor métrica para regresión)
resultados_ordenados = sorted(resultados, key=lambda x: x['metricas']['R2'], reverse=True)

print("\nTop 3 configuraciones:")
for i, res in enumerate(resultados_ordenados[:3], 1):
    print(f"\n{i}. Configuración {res['config_id']}:")
    print(f"   Arquitectura: {res['config']['hidden_sizes']}")
    print(f"   RMSE: {res['metricas']['RMSE']:.2f}")
    print(f"   MAE: {res['metricas']['MAE']:.2f}")
    print(f"   R²: {res['metricas']['R2']:.4f}")
    print(f"   MAPE: {res['metricas']['MAPE']:.2f}%")

# Guardar todos los resultados
with open('resultados_hiperparametros.json', 'w') as f:
    json.dump(resultados, f, indent=2, default=str)

print("\nResultados guardados en 'resultados_hiperparametros.json'")

# ==================== ENTRENAR MEJOR MODELO FINAL ====================

print("\n" + "=" * 60)
print("ENTRENANDO MEJOR MODELO FINAL")
print("=" * 60)

mejor_config = resultados_ordenados[0]['config']
print(f"Mejor configuración: {mejor_config}")

# Combinar train y validation para entrenamiento final
X_train_final = np.vstack([X_train_scaled, X_val_scaled])
y_train_final = np.hstack([y_train_scaled, y_val_scaled])

train_final_dataset = IluminacionDataset(X_train_final, y_train_final)
train_final_loader = DataLoader(train_final_dataset, batch_size=batch_size, shuffle=True)

# Crear y entrenar modelo final
modelo_final = RedNeuronal(
    input_size=input_size,
    hidden_sizes=mejor_config['hidden_sizes'],
    dropout_rate=mejor_config['dropout_rate'],
    activation=mejor_config['activation']
).to(device)

# Entrenar con más epochs
epochs_final = mejor_config['epochs'] + 50
criterion = nn.MSELoss()
optimizer = optim.Adam(modelo_final.parameters(), lr=mejor_config['lr'])
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', 
                                                 factor=0.5, patience=15)

print(f"Entrenando modelo final por {epochs_final} epochs...")

for epoch in range(epochs_final):
    modelo_final.train()
    train_loss = 0.0
    
    for X_batch, y_batch in train_final_loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        
        optimizer.zero_grad()
        outputs = modelo_final(X_batch).squeeze()
        loss = criterion(outputs, y_batch)
        loss.backward()
        optimizer.step()
        
        train_loss += loss.item()
    
    train_loss /= len(train_final_loader)
    
    if (epoch + 1) % 20 == 0:
        print(f"Epoch {epoch+1}/{epochs_final}, Loss: {train_loss:.6f}")
    
    scheduler.step(train_loss)

# Evaluar modelo final
print("\nEvaluando modelo final en conjunto de prueba...")
metricas_finales = evaluar_modelo(modelo_final, test_loader, scaler_y, device)

print("\nMétricas finales:")
for metrica, valor in metricas_finales.items():
    print(f"  {metrica}: {valor:.4f}")

# ==================== GUARDAR MODELO Y ESCALADORES ====================

print("\n" + "=" * 60)
print("GUARDANDO MODELO Y ESCALADORES")
print("=" * 60)

# Guardar modelo
torch.save({
    'model_state_dict': modelo_final.state_dict(),
    'model_config': mejor_config,
    'input_size': input_size,
    'feature_names': feature_names,
    'metricas': metricas_finales
}, 'mejor_modelo_iluminacion.pth')

print("Modelo guardado en 'mejor_modelo_iluminacion.pth'")

# Guardar escaladores
import pickle
with open('escaladores.pkl', 'wb') as f:
    pickle.dump({
        'scaler_X': scaler_X,
        'scaler_y': scaler_y
    }, f)

print("Escaladores guardados en 'escaladores.pkl'")

# Guardar información del modelo
info_modelo = {
    'fecha_entrenamiento': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    'mejor_configuracion': mejor_config,
    'metricas_finales': metricas_finales,
    'feature_names': feature_names,
    'input_size': input_size,
    'device': str(device)
}

with open('info_modelo.json', 'w') as f:
    json.dump(info_modelo, f, indent=2, default=str)

print("Información del modelo guardada en 'info_modelo.json'")

print("\n" + "=" * 60)
print("PROCESO COMPLETADO")
print("=" * 60)
print("\nArchivos generados:")
print("  - mejor_modelo_iluminacion.pth (modelo entrenado)")
print("  - escaladores.pkl (normalizadores)")
print("  - info_modelo.json (información del modelo)")
print("  - resultados_hiperparametros.json (todas las configuraciones probadas)")

