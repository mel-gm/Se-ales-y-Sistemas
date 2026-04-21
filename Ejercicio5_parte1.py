import numpy as np
import matplotlib.pyplot as plt

# 1. Configuración del sistema
fs = 1000  # Frecuencia de muestreo (suficiente para Nyquist)
t = np.arange(0, 1, 1/fs)

# 2. Generación de la frecuencia aleatoria "desconocida"
f_desconocida = np.random.randint(50, 201) 
print(f"La frecuencia secreta es: {f_desconocida} Hz") # Solo para verificar

# 3. Creación de la señal
x = np.sin(2 * np.pi * f_desconocida * t)

# 4. Análisis con FFT
n = len(x)
fft_x = np.fft.fft(x)
fft_mag = np.abs(fft_x) / n
frecuencias = np.fft.fftfreq(n, 1/fs)

# --- IDENTIFICACIÓN AUTOMÁTICA ---
# Buscamos el índice del valor máximo en la mitad positiva del espectro
mitad = n // 2
indice_maximo = np.argmax(fft_mag[:mitad])
f_dominante = frecuencias[indice_maximo]

print(f"Frecuencia identificada por FFT: {f_dominante} Hz")

# 5. Visualización
plt.figure(figsize=(10, 5))
plt.plot(frecuencias[:mitad], fft_mag[:mitad] * 2)
plt.axvline(f_dominante, color='r', linestyle='--', label=f'Detectada: {f_dominante}Hz')
plt.title("Identificación de Frecuencia Dominante")
plt.xlabel("Frecuencia (Hz)")
plt.ylabel("Magnitud")
plt.legend()
plt.grid(True)
plt.show()