import numpy as np
import matplotlib.pyplot as plt

# CASO A: Fs baja (Aliasing)
fs_bajo = 500
t_bajo = np.arange(0, 1, 1/fs_bajo)
f1, f2 = 250, 1000

# Generar señal
x_bajo = np.sin(2 * np.pi * f1 * t_bajo) + np.sin(2 * np.pi * f2 * t_bajo)

# FFT Caso A
n_bajo = len(x_bajo)
fft_bajo = np.abs(np.fft.fft(x_bajo)) / n_bajo
freqs_bajo = np.fft.fftfreq(n_bajo, 1/fs_bajo)

# CASO B: Fs alta (3000 Hz)
fs_alto = 3000
t_alto = np.arange(0, 1, 1/fs_alto)
x_alto = np.sin(2 * np.pi * f1 * t_alto) + np.sin(2 * np.pi * f2 * t_alto)

# FFT Caso B
n_alto = len(x_alto)
fft_alto = np.abs(np.fft.fft(x_alto)) / n_alto
freqs_alto = np.fft.fftfreq(n_alto, 1/fs_alto)

# Graficar comparativa
plt.figure(figsize=(12, 8))

plt.subplot(2, 1, 1)
plt.plot(freqs_bajo[:n_bajo//2], fft_bajo[:n_bajo//2] * 2)
plt.title(f"Espectro con Fs = {fs_bajo} Hz (Presencia de Aliasing)")
plt.xlabel("Frecuencia (Hz)")
plt.grid(True)

plt.subplot(2, 1, 2)
plt.plot(freqs_alto[:n_alto//2], fft_alto[:n_alto//2] * 2)
plt.title(f"Espectro con Fs = {fs_alto} Hz (Señal correcta)")
plt.xlabel("Frecuencia (Hz)")
plt.grid(True)

plt.tight_layout()
plt.show()