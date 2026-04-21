import numpy as np
import matplotlib.pyplot as plt

# 1. Configuración de parámetros
fs = 1000                 # Frecuencia de muestreo (Hz)
t = np.arange(0, 1, 1/fs) # Vector de tiempo (1 segundo de duración)
f_señal = 40              # Frecuencia de la señal dada

# 2. Generación de la señal x = sin (2 * pi * 40 * t)
x = np.sin(2 * np.pi * f_señal * t)

# 3. Análisis de Frecuencia (FFT)
n = len(x)
fft_x = np.fft.fft(x)              # Calculamos la FFT
fft_mag = np.abs(fft_x) / n         # Magnitud normalizada
frecuencias = np.fft.fftfreq(n, 1/fs) # Vector de frecuencias

# 4. Visualización
plt.figure(figsize=(12, 5))

# Gráfico de la señal en el tiempo
plt.subplot(1, 2, 1)
plt.plot(t[:100], x[:100]) # Mostramos solo los primeros 100 puntos para ver la forma
plt.title("Señal x(t) en el tiempo")
plt.xlabel("Tiempo (s)")
plt.ylabel("Amplitud")
plt.grid(True)

# Gráfico del espectro (FFT)
plt.subplot(1, 2, 2)
# Solo graficamos la parte positiva del espectro (0 a fs/2)
mitad = n // 2
plt.plot(frecuencias[:mitad], fft_mag[:mitad] * 2) 
plt.title("Espectro de Frecuencias (FFT)")
plt.xlabel("Frecuencia (Hz)")
plt.ylabel("Magnitud")
plt.xlim(0, 100) # Hacemos zoom en el área de interés
plt.grid(True)

plt.tight_layout()
plt.show()