# -*- coding: utf-8 -*-
"""
AI 识图相关测试（对应代码审阅 第 8、9 项与第五节前端/识图测试）。

覆盖：图片 MIME 识别、OCR 回退坐标不再被错误放大、图片像素上限。
"""
from __future__ import annotations

import cv2
import numpy as np
import pytest

import recognizer
from recognizer import ImageTooLargeError, _decode_image, _fallback_from_ocr, guess_image_mime


def _png_bytes(width: int, height: int) -> bytes:
    image = np.zeros((height, width, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".png", image)
    assert ok
    return buf.tobytes()


def test_guess_image_mime_png():
    assert guess_image_mime(b"\x89PNG\r\n\x1a\n" + b"rest") == "image/png"


def test_guess_image_mime_jpeg():
    assert guess_image_mime(b"\xff\xd8\xff\xe0" + b"rest") == "image/jpeg"


def test_guess_image_mime_bmp():
    assert guess_image_mime(b"BM" + b"rest") == "image/bmp"


def test_guess_image_mime_webp():
    assert guess_image_mime(b"RIFF\x00\x00\x00\x00WEBP") == "image/webp"


def test_guess_image_mime_unknown_defaults_to_png():
    assert guess_image_mime(b"???") == "image/png"


def test_fallback_ocr_uses_raw_pixel_coordinates():
    ocr = [{"text": "X1", "cx": 500.0, "cy": 300.0}]
    model = _fallback_from_ocr(ocr, 1000, 600)
    assert model is not None
    node = next(n for n in model["nodes"] if n["id"] == "X1")
    # 之前实现里 cx*3.0 会把 500 变成 1500 再被裁剪到右边界
    assert node["x"] == pytest.approx(500.0)
    assert node["y"] == pytest.approx(300.0)


def test_fallback_ocr_auto_top_is_centered():
    ocr = [{"text": "X1", "cx": 100.0, "cy": 200.0}]
    model = _fallback_from_ocr(ocr, 1000, 600)
    top = next(n for n in model["nodes"] if n["type"] == "top")
    assert top["x"] == pytest.approx(500.0)


def test_decode_image_rejects_huge_pixels(monkeypatch):
    monkeypatch.setattr(recognizer, "MAX_IMAGE_PIXELS", 100)
    with pytest.raises(ImageTooLargeError, match="分辨率过大"):
        _decode_image(_png_bytes(20, 20))


def test_decode_image_accepts_normal_image():
    image = _decode_image(_png_bytes(32, 32))
    assert image.shape[0] == 32 and image.shape[1] == 32


def test_decode_image_rejects_garbage():
    with pytest.raises(ValueError, match="无法解码图片"):
        _decode_image(b"not an image")
