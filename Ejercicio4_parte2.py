import cv2
import numpy as np
import matplotlib.pyplot as plt

# --- Cargar imagen en escala de grises ---
# Cambiá 'imagen.jpg' por tu archivo de imagen
img = cv2.imread('caballos tuntun.jpg', 0)   # 0 = escala de grises
if img is None:
    raise FileNotFoundError("No se encontró 'imagen.jpg'. Colocá tu imagen en la misma carpeta.")

# --- FFT 2D ---
f      = np.fft.fft2(img)            # Transformada 2D
fshift = np.fft.fftshift(f)          # Mueve la componente DC (0,0) al centro

# Espectro de magnitud en escala logarítmica (para visualizar mejor)
magnitud_espectro = 20 * np.log(np.abs(fshift) + 1)

# --- Filtro pasa-bajo: máscara circular ---
# Solo conserva las frecuencias dentro del círculo (bajas frecuencias)
rows, cols = img.shape
crow, ccol = rows // 2, cols // 2    # Centro del espectro

radio = 30   # Podés cambiar este valor — más grande = más frecuencias pasan

mascara = np.zeros((rows, cols), np.uint8)         # Empieza todo en negro (cero)
cv2.circle(mascara, (ccol, crow), radio, 1, -1)    # Dibuja círculo blanco en el centro

# --- Aplicar máscara y reconstruir imagen ---
fshift_filtrado = fshift * mascara

# IFFT: volver al dominio espacial
f_inverso   = np.fft.ifftshift(fshift_filtrado)
img_filtrada = np.abs(np.fft.ifft2(f_inverso))

# --- Graficar: 2 filas × 3 columnas ---
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
fig.suptitle(f"Ejercicio 4 — Filtro pasa-bajo 2D con FFT (radio = {radio} px)", fontsize=14)

# Fila superior: imagen y espectro
axes[0, 0].imshow(img, cmap='gray')
axes[0, 0].set_title("Imagen original")
axes[0, 0].axis('off')

axes[0, 1].imshow(magnitud_espectro, cmap='gray')
axes[0, 1].set_title("Espectro de magnitud (FFT2)")
axes[0, 1].axis('off')

axes[0, 2].imshow(mascara, cmap='gray')
axes[0, 2].set_title(f"Máscara pasa-bajo (radio={radio})")
axes[0, 2].axis('off')

# Fila inferior: imagen filtrada y comparación
axes[1, 0].imshow(img_filtrada, cmap='gray')
axes[1, 0].set_title("Imagen filtrada (altas freq. eliminadas)")
axes[1, 0].axis('off')

# Diferencia entre original y filtrada (lo que se eliminó)
diferencia = np.abs(img.astype(np.float64) - img_filtrada)
axes[1, 1].imshow(diferencia, cmap='hot')
axes[1, 1].set_title("Lo eliminado (detalles / altas freq.)")
axes[1, 1].axis('off')

# Espectro del filtrado para ver qué quedó
fshift_resultado  = np.fft.fftshift(np.fft.fft2(img_filtrada))
mag_resultado     = 20 * np.log(np.abs(fshift_resultado) + 1)
axes[1, 2].imshow(mag_resultado, cmap='gray')
axes[1, 2].set_title("Espectro de la imagen filtrada")
axes[1, 2].axis('off')

plt.tight_layout()
plt.show()