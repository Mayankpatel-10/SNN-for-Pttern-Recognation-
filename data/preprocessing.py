"""Image normalization helpers for dataset and user supplied images."""
import numpy as np
from PIL import Image, ImageOps

def preprocess_custom_image(image, size=(28,28)):
    """Convert a PIL image to normalized MNIST-sized ink-on-dark pixels.

    Bright paper backgrounds are inverted using the image border as a simple
    polarity heuristic; dark-background digit images retain their polarity.
    """
    gray=ImageOps.grayscale(image).resize(size,Image.Resampling.LANCZOS)
    x=np.asarray(gray,dtype=np.float32)/255.0
    border=np.concatenate((x[0],x[-1],x[1:-1,0],x[1:-1,-1]))
    if float(border.mean())>float(x.mean()): x=1.0-x
    return np.clip(x,0.0,1.0)
