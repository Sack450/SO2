import matplotlib.pyplot as plt
import numpy as np

# 1. DEFINICIÓN DE DATOS
tiempos_1 = [195.98, 195.98, 195.96, 195.98, 195.98]
tiempos_2 = [195.99,	196.01,	196.01,	195.99,	196.01]

# Convertir a milisegundos
tiempos_1_ms = [t * 1000 for t in tiempos_1]
tiempos_2_ms = [t * 1000 for t in tiempos_2]

# Calcular promedios
promedio_1 = np.mean(tiempos_1_ms)
promedio_2 = np.mean(tiempos_2_ms)

# Eje X: Repeticiones + Promedio
repeticiones = ['Rep 1', 'Rep 2', 'Rep 3', 'Rep 4', 'Rep 5']
datos_1 = tiempos_1_ms 
datos_2 = tiempos_2_ms 

# 2. CREACIÓN DE LA FIGURA
plt.figure(figsize=(10, 6))

# 3. GRAFICAR LAS 2 LÍNEAS
plt.plot(repeticiones, datos_1, marker='o', linestyle='-', color='b', label='long')
plt.plot(repeticiones, datos_2, marker='s', linestyle='-', color='red', label='float')

# 4. DECORACIÓN
plt.title('Uso de memoria en multiplicación de matriz long vs float (secuencial)')
plt.xlabel('Repeticiones ')
plt.ylabel('memoria mgb')
plt.grid(True)
plt.legend()

# 5. MOSTRAR
plt.show()
