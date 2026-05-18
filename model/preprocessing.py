from PIL import Image, ImageOps
import numpy as np


IMAGE_SIZE = (64, 64)


def preprocess_image(image, image_size=IMAGE_SIZE):
    image = ImageOps.grayscale(image)
    image = ImageOps.autocontrast(image)
    image.thumbnail(image_size, Image.Resampling.LANCZOS)

    canvas = Image.new("L", image_size, 0)
    left = (image_size[0] - image.width) // 2
    top = (image_size[1] - image.height) // 2
    canvas.paste(image, (left, top))

    pixels = np.asarray(canvas, dtype=np.float32) / 255.0
    return pixels.reshape(1, -1)
