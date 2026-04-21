import numpy as np
import matplotlib.pyplot as plt

# Parámetros
fs = 1000
t = np.arange(0, 1, 1/fs)
f_señal = 60  # Cambio a 60 Hz según la consigna

# Generación de la señal con ruido
# Señal pura + Ruido Gaussiano (amplitud 0.5)
ruido = 0.5 * np.random.randn(len(t))
x = np.sin(2 * np.pi * f_señal * t) + ruido

# FFT
n = len(x)
fft_x = np.fft.fft(x)
fft_mag = np.abs(fft_x) / n
frecuencias = np.fft.fftfreq(n, 1/fs)

# Gráficos
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(t[:100], x[:100])
plt.title("Señal x(t) con Ruido (Tiempo)")
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(frecuencias[:n//2], fft_mag[:n//2] * 2)
plt.title("Espectro de Frecuencia (FFT)")
plt.xlim(0, 150) # Zoom para ver el pico de 60Hz
plt.grid(True)

plt.show()