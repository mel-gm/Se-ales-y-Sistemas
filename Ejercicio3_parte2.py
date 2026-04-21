import numpy as np
import matplotlib.pyplot as plt
import librosa
import soundfile as sf
from scipy.signal import butter, sosfilt
from scipy.fft import rfft, rfftfreq

# --- Cargar audio ---
x, fs = librosa.load('audio_con_ruido.wav', sr=None)
N = len(x)
frecuencias = rfftfreq(N, 1/fs)

# --- Frecuencia dominante de la señal original ---
mag_original = np.abs(rfft(x))
idx_dom      = np.argmax(mag_original)
f_dominante  = frecuencias[idx_dom]
print(f"Frecuencia dominante: {f_dominante:.1f} Hz")

# --- Diseñar filtro pasa-bajo Butterworth ---
# Cutoff: frecuencia de corte — todo lo que esté ARRIBA de esto se elimina
cutoff_hz = 1000.0   # Podés cambiar este valor y observar el efecto
order     = 5        # Orden del filtro (más alto = corte más abrupto)

sos       = butter(order, cutoff_hz, fs=fs, btype='low', output='sos')
x_filtrado = sosfilt(sos, x)

# --- Guardar audio filtrado ---
sf.write('audio_filtrado.wav', x_filtrado, fs)
print("Audio filtrado guardado: audio_filtrado.wav")

# --- Calcular FFTs para comparar ---
mag_filtrada = np.abs(rfft(x_filtrado))

# --- Graficar: 4 subplots ---
fig, axes = plt.subplots(2, 2, figsize=(14, 9))
fig.suptitle(f"Ejercicio 3 — Filtro pasa-bajo (corte: {cutoff_hz} Hz)", fontsize=14)

t = np.linspace(0, N/fs, N)

# [0,0] Señal original en tiempo
axes[0, 0].plot(t, x, color='steelblue', linewidth=0.5)
axes[0, 0].set_title("Señal original — tiempo")
axes[0, 0].set_xlabel("Tiempo [s]")
axes[0, 0].set_ylabel("Amplitud")
axes[0, 0].grid(True, alpha=0.3)

# [0,1] Señal filtrada en tiempo
axes[0, 1].plot(t, x_filtrado, color='seagreen', linewidth=0.5)
axes[0, 1].set_title("Señal filtrada — tiempo")
axes[0, 1].set_xlabel("Tiempo [s]")
axes[0, 1].set_ylabel("Amplitud")
axes[0, 1].grid(True, alpha=0.3)

# [1,0] Espectro original
axes[1, 0].plot(frecuencias, mag_original, color='steelblue', linewidth=0.9, label='Original')
axes[1, 0].axvline(x=f_dominante, color='red', linestyle='--', linewidth=1.5,
                   label=f'Dominante: {f_dominante:.1f} Hz')
axes[1, 0].axvline(x=cutoff_hz, color='orange', linestyle=':', linewidth=2,
                   label=f'Corte: {cutoff_hz} Hz')
axes[1, 0].set_title("Espectro FFT — original")
axes[1, 0].set_xlabel("Frecuencia [Hz]")
axes[1, 0].set_ylabel("Magnitud")
axes[1, 0].set_xlim(0, min(fs/2, 8000))
axes[1, 0].legend(fontsize=9)
axes[1, 0].grid(True, alpha=0.3)

# [1,1] Espectro filtrado
axes[1, 1].plot(frecuencias, mag_filtrada, color='seagreen', linewidth=0.9, label='Filtrada')
axes[1, 1].axvline(x=cutoff_hz, color='orange', linestyle=':', linewidth=2,
                   label=f'Corte: {cutoff_hz} Hz')
axes[1, 1].set_title("Espectro FFT — filtrada (altas freq. eliminadas)")
axes[1, 1].set_xlabel("Frecuencia [Hz]")
axes[1, 1].set_ylabel("Magnitud")
axes[1, 1].set_xlim(0, min(fs/2, 8000))
axes[1, 1].legend(fontsize=9)
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
