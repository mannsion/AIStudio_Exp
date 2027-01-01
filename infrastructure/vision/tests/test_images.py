import io

import numpy as np
import pytest
from PIL import Image

from vision import images


def png(im, **kw):
    b = io.BytesIO()
    im.save(b, format="PNG", **kw)
    return b.getvalue()


def test_rgb_gray_and_16bit():
    assert images.decode(png(Image.new("RGB", (8, 6), (1, 2, 3)))).shape == (6, 8, 3)
    assert images.decode(png(Image.new("L", (8, 6), 7)))[0, 0].tolist() == [7, 7, 7]
    deep = Image.fromarray(np.full((6, 8), 65535, np.uint16))
    assert images.decode(png(deep))[0, 0].tolist() == [255, 255, 255]


def test_transparency_goes_over_grey():
    px = images.decode(png(Image.new("RGBA", (4, 4), (255, 0, 0, 0))))
    assert px[0, 0].tolist() == [114, 114, 114]


def test_errors():
    with pytest.raises(images.ImageError) as e:
        images.decode(b"not a picture")
    assert e.value.status == 415
    with pytest.raises(images.ImageError) as e:
        images.decode(png(Image.new("RGB", (1, 1))))
    assert e.value.status == 422
    with pytest.raises(images.ImageError) as e:
        images.decode(png(Image.new("RGB", (8, 6)))[:-30])  # truncated
    assert e.value.status == 422


def test_pixel_cap(monkeypatch):
    monkeypatch.setattr(images, "MAX_PIXELS", 100)
    with pytest.raises(images.ImageError) as e:
        images.decode(png(Image.new("RGB", (20, 20))))
    assert e.value.status == 422 and e.value.code == "too_large"
