"""Basic capture-quality checks; these are heuristics, not clinical validation."""
from PIL import Image, ImageStat, ImageFilter
import numpy as np


def assess_image(image: Image.Image):
    rgb = image.convert('RGB')
    arr = np.asarray(rgb, dtype=np.float32)
    brightness = float(arr.mean())
    gray = rgb.convert('L')
    sharpness = float(ImageStat.Stat(gray.filter(ImageFilter.FIND_EDGES)).var[0])
    issues = []
    if min(rgb.size) < 100:
        issues.append('Image resolution is very small; capture a closer, sharper image.')
    if brightness < 35:
        issues.append('Image may be too dark; improve lighting and recapture.')
    elif brightness > 225:
        issues.append('Image may be overexposed; reduce glare and recapture.')
    if sharpness < 8:
        issues.append('Image may be blurred; hold the camera steady and recapture.')
    return {"brightness": round(brightness, 1), "edge_variance": round(sharpness, 1), "issues": issues}
