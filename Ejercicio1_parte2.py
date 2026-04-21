import numpy as np
import matplotlib.pyplot as plt
import librosa
from scipy.fft import rfft, rfftfreq
 
# ============================================================
#  EJERCICIO 1 — Cargar audio, calcular FFT y mostrar espectro
# ============================================================
 
# --- 1. Cargar el archivo de audio ---
# Cambiá 'audio.wav' por el nombre de tu archivo
archivo = 'lung-sound.wav'
x, fs = librosa.load(archivo, sr=None)   # sr=None conserva la Fs original
N = len(x)
 
print(f"Frecuencia de muestreo (Fs): {fs} Hz")
print(f"Número de muestras (N):       {N}")
print(f"Duración:                      {N/fs:.2f} segundos")
 
# --- 2. Calcular la FFT ---
# rfft = FFT para señales reales (solo devuelve frecuencias positivas)
X = rfft(x)
frecuencias = rfftfreq(N, 1/fs)   # Eje de frecuencias en Hz
 
# --- 3. Calcular la magnitud del espectro ---
magnitud = np.abs(X)
 
# --- 4. Encontrar la frecuencia dominante ---
idx_max = np.argmax(magnitud)
frecuencia_dominante = frecuencias[idx_max]
print(f"\n>>> Frecuencia dominante: {frecuencia_dominante:.1f} Hz")
 
# --- 5. Graficar ---
fig, axes = plt.subplots(2, 1, figsize=(12, 7))
 
# Gráfica 1: Señal en el tiempo
axes[0].plot(np.linspace(0, N/fs, N), x, color='steelblue', linewidth=0.5)
axes[0].set_title("Señal de audio original (dominio del tiempo)", fontsize=13)
axes[0].set_xlabel("Tiempo [s]")
axes[0].set_ylabel("Amplitud")
axes[0].grid(True, alpha=0.3)
 
# Gráfica 2: Espectro de frecuencias
axes[1].plot(frecuencias, magnitud, color='darkorange', linewidth=1)
axes[1].axvline(x=frecuencia_dominante, color='red', linestyle='--', linewidth=1.5,
                label=f'Frecuencia dominante: {frecuencia_dominante:.1f} Hz')
axes[1].set_title("Espectro de frecuencias (FFT)", fontsize=13)
axes[1].set_xlabel("Frecuencia [Hz]")
axes[1].set_ylabel("Magnitud")
axes[1].set_xlim(0, fs/2)
axes[1].legend()
axes[1].grid(True, alpha=0.3)
 
plt.tight_layout()
plt.savefig('ejercicio1_fft_audio.png', dpi=150)
plt.show()
print("Gráfica guardada: ejercicio1_fft_audio.png")