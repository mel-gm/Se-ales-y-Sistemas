import numpy as np
import matplotlib.pyplot as plt

# Parámetros
fs = 1000
t = np.arange(0, 1, 1/fs)

# Señal con dos frecuencias: 50Hz y 200Hz
f1, f2 = 50, 200
x = np.sin(2 * np.pi * f1 * t) + np.sin(2 * np.pi * f2 * t)

# Calcular FFT
n = len(x)
fft_x = np.fft.fft(x)
frecuencias = np.fft.fftfreq(n, 1/fs)

# --- PROCESAMIENTO: Eliminar la frecuencia de 50Hz ---
# Creamos una copia para no destruir la original
fft_filtrada = fft_x.copy()
# Buscamos los índices donde la frecuencia es 50Hz (y -50Hz)
indices_a_eliminar = np.where(np.abs(frecuencias) == 50)
fft_filtrada[indices_a_eliminar] = 0

# Reconstruir la señal en el tiempo (IFFT) para ver el resultado
x_filtrada = np.fft.ifft(fft_filtrada).real

# Visualización
plt.figure(figsize=(12, 6))

plt.subplot(2, 1, 1)
plt.plot(frecuencias[:n//2], np.abs(fft_x[:n//2]) / n * 2)
plt.title("Espectro Original (Picos en 50Hz y 200Hz)")
plt.grid(True)

plt.subplot(2, 1, 2)
plt.plot(frecuencias[:n//2], np.abs(fft_filtrada[:n//2]) / n * 2)
plt.title("Espectro Filtrado (Frecuencia de 50Hz eliminada)")
plt.xlabel("Frecuencia (Hz)")
plt.grid(True)

plt.tight_layout()
plt.show()