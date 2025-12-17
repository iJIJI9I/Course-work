import os
import cv2
import numpy as np
import matplotlib.pyplot as plt


def calc_hsv_hist(src, mask=None):
    """
    Обчислює нормалізовану гістограму в просторі HSV.
    """
    src_hsv = cv2.cvtColor(src, cv2.COLOR_BGR2HSV)


    hist_hue = cv2.calcHist([src_hsv], [0], mask, [180], [0, 180])
    hist_sat = cv2.calcHist([src_hsv], [1], mask, [256], [0, 256])
    hist_val = cv2.calcHist([src_hsv], [2], mask, [256], [0, 256])


    cv2.normalize(hist_hue, hist_hue, 0, 255, cv2.NORM_MINMAX)
    cv2.normalize(hist_sat, hist_sat, 0, 255, cv2.NORM_MINMAX)
    cv2.normalize(hist_val, hist_val, 0, 255, cv2.NORM_MINMAX)

    return hist_hue, hist_sat, hist_val


def calc_rgb_hist(src, mask=None):
    """
    Обчислює нормалізовану гістограму в просторі RGB.
    """
    hist_b = cv2.calcHist([src], [0], mask, [256], [0, 256])
    hist_g = cv2.calcHist([src], [1], mask, [256], [0, 256])
    hist_r = cv2.calcHist([src], [2], mask, [256], [0, 256])

    cv2.normalize(hist_b, hist_b, 0, 255, cv2.NORM_MINMAX)
    cv2.normalize(hist_g, hist_g, 0, 255, cv2.NORM_MINMAX)
    cv2.normalize(hist_r, hist_r, 0, 255, cv2.NORM_MINMAX)

    return hist_r, hist_g, hist_b


def plot_histogram(hist_data, title, color):
    plt.plot(hist_data, color=color)
    plt.title(title)
    plt.xlim([0, 256])





path_r = 'C:\\Users\\ilyaa\\Desktop\\kursova\\everett_dining1\\'

if not os.path.exists(path_r):
    print(f"Папку {path_r} не знайдено!")
    exit()

files = [f for f in os.listdir(path_r) if f.endswith('.jpg')]
if not files:
    print("Зображень не знайдено.")
    exit()


ref_img_name = files[0]
ref_img = cv2.imread(os.path.join(path_r, ref_img_name))
ref_hist_r, ref_hist_g, ref_hist_b = calc_rgb_hist(ref_img)


ref_full_hist = np.concatenate((ref_hist_r, ref_hist_g, ref_hist_b))

print(f"Еталонне зображення: {ref_img_name}\n")
print(f"{'Файл':<30} | {'Кореляція (RGB)':<20}")
print("-" * 55)

results = []

for file_name in files:
    img_path = os.path.join(path_r, file_name)
    src = cv2.imread(img_path)

    if src is None:
        continue


    curr_r, curr_g, curr_b = calc_rgb_hist(src)
    curr_full_hist = np.concatenate((curr_r, curr_g, curr_b))


    correlation = cv2.compareHist(ref_full_hist, curr_full_hist, cv2.HISTCMP_CORREL)

    results.append((file_name, correlation))
    print(f"{file_name:<30} | {correlation:.4f}")




plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.title(f"Еталон: {ref_img_name}")
plt.plot(ref_hist_r, color='r', label='R')
plt.plot(ref_hist_g, color='g', label='G')
plt.plot(ref_hist_b, color='b', label='B')
plt.legend()

plt.subplot(1, 2, 2)
plt.title(f"Порівнюване: {file_name}\nCorr: {correlation:.2f}")
plt.plot(curr_r, color='r')
plt.plot(curr_g, color='g')
plt.plot(curr_b, color='b')

plt.show()