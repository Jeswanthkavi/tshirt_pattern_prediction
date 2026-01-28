import cv2
import numpy as np

def get_dominant_color(image_path):
    img = cv2.imread(image_path)
    img = cv2.resize(img, (100, 100))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    pixels = img.reshape((-1, 3))
    pixels = np.float32(pixels)

    _, labels, centers = cv2.kmeans(
        pixels, 1, None,
        (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0),
        10, cv2.KMEANS_RANDOM_CENTERS
    )

    return tuple(map(int, centers[0]))

def color_name(rgb):
    r, g, b = rgb

    if r > 200 and g > 200 and b > 200:
        return "White"
    if r < 50 and g < 50 and b < 50:
        return "Black"
    if abs(r-g) < 20 and abs(g-b) < 20:
        return "Gray"
    if r > g and r > b:
        return "Red"
    if g > r and g > b:
        return "Green"
    if b > r and b > g:
        return "Blue"
    return "Mixed"
