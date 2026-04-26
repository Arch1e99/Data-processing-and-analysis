import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import cv2

print("\n ZAD 1 ")
def generate_signal(f, Fs):
    """
    Generuje zdyskretyzowany sygnał sinusoidalny.
    f - częstotliwość sygnału [Hz]
    Fs - częstotliwość próbkowania [Hz]
    """
    dt = 1 / Fs
    t = np.arange(0, 1, dt)
    s = np.sin(2 * np.pi * f * t)
    return t, s

print("\n ZAD 2 ")
f = 10
Fs_list = [20, 21, 30, 45, 50, 100, 150, 200, 250, 1000]

plt.figure(figsize=(15, 12))
for i, Fs in enumerate(Fs_list, 1):
    t, s = generate_signal(f, Fs)
    plt.subplot(5, 2, i)
    plt.plot(t, s, marker='o', markersize=3, linestyle='-')
    plt.title(f'Fs = {Fs} Hz')
    plt.xlabel('Czas [s]')
    plt.ylabel('Amplituda')
plt.tight_layout()
plt.show()

print("\n ZAD 3 ")
t_ref, s_ref = generate_signal(10, 1000)
t_samp, s_samp = generate_signal(10, 20)

plt.figure(figsize=(10, 5))
plt.plot(t_ref, s_ref, label='Referencyjny (Fs=1000 Hz)', color='blue')
plt.plot(t_samp, s_samp, marker='o', linestyle='-', color='orange', label='Próbkowany (Fs=20 Hz)')
plt.title('Porównanie sygnału referencyjnego i spróbkowanego (Fs=20 Hz)')
plt.xlabel('Czas [s]')
plt.ylabel('Amplituda')
plt.legend()
plt.show()

# Odpowiedzi na pytania:
# ODP: Twierdzenie Nyquista-Shannona (lub Kotielnikowa-Shannona).
# ODP: Aliasing.

print("\n ZAD 4 ")
grid = np.zeros((768, 1024, 3), dtype=np.uint8)
grid[::10, :] = 255
grid[:, ::10] = 255
img = np.array(Image.open('zad4.pn' \
'g'))
print(f"Liczba wymiarów macierzy (ndim): {img.ndim}")
print(f"Kształt macierzy (shape): {img.shape} -> (wysokość, szerokość, kanały)")
if img.ndim == 3:
    print(f"Liczba kanałów: {img.shape[2]}")
else:
    print("Liczba kanałów: 1")

plt.figure()
plt.imshow(img)
plt.title('Oryginalny obraz RGB (Zadanie 4)')
plt.show()

print("\n ZAD 5 ")
R = img[:, :, 0].astype(float)
G = img[:, :, 1].astype(float)
B = img[:, :, 2].astype(float)

gray_avg = (R + G + B) / 3
gray_light = (np.maximum.reduce([R, G, B]) + np.minimum.reduce([R, G, B])) / 2
gray_lum = 0.21 * R + 0.72 * G + 0.07 * B
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.imshow(gray_avg, cmap='gray', vmin=0, vmax=255)
plt.title('Średnia')

plt.subplot(1, 3, 2)
plt.imshow(gray_light, cmap='gray', vmin=0, vmax=255)
plt.title('Jasność')

plt.subplot(1, 3, 3)
plt.imshow(gray_lum, cmap='gray', vmin=0, vmax=255)
plt.title('Luminancja')

plt.tight_layout()
plt.show()

print("\n ZAD 6 ")
images = [gray_avg, gray_light, gray_lum]
titles = ['srednia', 'jasnosc', 'luminancja']

fig, axs = plt.subplots(3, 2, figsize=(12, 10))

for i, (gray_img, title) in enumerate(zip(images, titles)):

    axs[i, 0].hist(gray_img.flatten(), bins=256, range=(0, 255), color='gray')
    axs[i, 0].set_title(f'{title} - 256 poziomow')

    counts, edges = np.histogram(gray_img.flatten(), bins=16, range=(0, 255))

    axs[i, 1].hist(gray_img.flatten(), bins=16, range=(0, 255), color='gray', edgecolor='black')
    axs[i, 1].set_title(f'{title} - 16 poziomow')

    print(f"Przedziały dla metody '{title}' (16 bins):")
    print(edges)
    print("-" * 50)

plt.tight_layout()
plt.show()