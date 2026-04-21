import numpy as np
import matplotlib.pyplot as plt
import librosa
from scipy.fft import rfft, rfftfreq

# --- Cargar audio ---
x, fs = librosa.load('audio_con_ruido.wav', sr=None)
N = len(x)

# --- Tres niveles de ruido para comparar ---
niveles_ruido = [0.0, 0.05, 0.3]
etiquetas     = ['Sin ruido (original)', 'Ruido bajo (0.05)', 'Ruido alto (0.30)']
colores       = ['steelblue', 'darkorange', 'crimson']

frecuencias = rfftfreq(N, 1/fs)

fig, axes = plt.subplots(3, 2, figsize=(14, 10))
fig.suptitle("Ejercicio 2 — Efecto del ruido en el espectro FFT", fontsize=14)

for i, (nivel, etiqueta, color) in enumerate(zip(niveles_ruido, etiquetas, colores)):

    # Añadir ruido Gaussiano blanco
    ruido     = nivel * np.random.randn(len(x))
    x_ruido   = x + ruido
    mag_ruido = np.abs(rfft(x_ruido))

    idx_dom = np.argmax(mag_ruido)
    f_dom   = frecuencias[idx_dom]

    # Columna izquierda: dominio del tiempo
    axes[i, 0].plot(np.linspace(0, N/fs, N), x_ruido, color=color, linewidth=0.4)
    axes[i, 0].set_title(f"{etiqueta} — tiempo", fontsize=11)
    axes[i, 0].set_xlabel("Tiempo [s]")
    axes[i, 0].set_ylabel("Amplitud")
    axes[i, 0].grid(True, alpha=0.3)

    # Columna derecha: espectro FFT
    axes[i, 1].plot(frecuencias, mag_ruido, color=color, linewidth=0.8)
    axes[i, 1].axvline(x=f_dom, color='black', linestyle='--', linewidth=1,
                       label=f'Dominante: {f_dom:.1f} Hz')
    axes[i, 1].set_title(f"{etiqueta} — espectro FFT", fontsize=11)
    axes[i, 1].set_xlabel("Frecuencia [Hz]")
    axes[i, 1].set_ylabel("Magnitud")
    axes[i, 1].set_xlim(0, min(fs/2, 5000))
    axes[i, 1].legend(fontsize=9)
    axes[i, 1].grid(True, alpha=0.3)

    print(f"[{etiqueta}] Frecuencia dominante: {f_dom:.1f} Hz | Piso promedio: {np.mean(mag_ruido):.4f}")

plt.tight_layout()
plt.show()
 