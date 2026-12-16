import importlib
import importlib.util
import numpy as np
import pytest
import sys
import types
from pathlib import Path


def _load_helper_module(monkeypatch):
    try:
        import cv2  # noqa: F401
        import torch  # noqa: F401
        import torchvision  # noqa: F401
        return importlib.import_module('facexlib.utils.face_restoration_helper'), True
    except ImportError:
        pass

    repo_root = Path(__file__).resolve().parent.parent

    fake_cv2 = types.ModuleType('cv2')
    fake_cv2.COLOR_GRAY2BGR = 8
    fake_cv2.imread = lambda path: None
    fake_cv2.cvtColor = lambda img, code: np.repeat(img[:, :, None], 3, axis=2)

    fake_torch = types.ModuleType('torch')
    fake_tv = types.ModuleType('torchvision')
    fake_tv_transforms = types.ModuleType('torchvision.transforms')
    fake_tv_functional = types.ModuleType('torchvision.transforms.functional')
    fake_tv_functional.normalize = lambda *args, **kwargs: None

    fake_facexlib = types.ModuleType('facexlib')
    fake_facexlib.__path__ = [str(repo_root / 'facexlib')]
    fake_det = types.ModuleType('facexlib.detection')
    fake_det.init_detection_model = lambda *args, **kwargs: None
    fake_parsing = types.ModuleType('facexlib.parsing')
    fake_parsing.init_parsing_model = lambda *args, **kwargs: None
    fake_utils = types.ModuleType('facexlib.utils')
    fake_utils.__path__ = [str(repo_root / 'facexlib' / 'utils')]
    fake_misc = types.ModuleType('facexlib.utils.misc')
    fake_misc.img2tensor = lambda *args, **kwargs: None
    fake_misc.imwrite = lambda *args, **kwargs: True

    for mod_name in list(sys.modules):
        if mod_name == 'facexlib' or mod_name.startswith('facexlib.'):
            monkeypatch.delitem(sys.modules, mod_name, raising=False)

    monkeypatch.setitem(sys.modules, 'cv2', fake_cv2)
    monkeypatch.setitem(sys.modules, 'torch', fake_torch)
    monkeypatch.setitem(sys.modules, 'torchvision', fake_tv)
    monkeypatch.setitem(sys.modules, 'torchvision.transforms', fake_tv_transforms)
    monkeypatch.setitem(
        sys.modules, 'torchvision.transforms.functional', fake_tv_functional)
    monkeypatch.setitem(sys.modules, 'facexlib', fake_facexlib)
    monkeypatch.setitem(sys.modules, 'facexlib.detection', fake_det)
    monkeypatch.setitem(sys.modules, 'facexlib.parsing', fake_parsing)
    monkeypatch.setitem(sys.modules, 'facexlib.utils', fake_utils)
    monkeypatch.setitem(sys.modules, 'facexlib.utils.misc', fake_misc)

    mod_name = 'facexlib.utils.face_restoration_helper'
    mod_path = repo_root / 'facexlib' / 'utils' / 'face_restoration_helper.py'
    spec = importlib.util.spec_from_file_location(mod_name, mod_path)
    helper_mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, mod_name, helper_mod)
    spec.loader.exec_module(helper_mod)
    return helper_mod, False


def test_read_image_raises_value_error_for_unreadable_path(monkeypatch, tmp_path):
    helper_mod, _ = _load_helper_module(monkeypatch)
    helper = helper_mod.FaceRestoreHelper.__new__(helper_mod.FaceRestoreHelper)

    with pytest.raises(ValueError, match='Failed to read image'):
        helper.read_image(str(tmp_path))


def test_read_image_raises_value_error_for_none(monkeypatch):
    helper_mod, _ = _load_helper_module(monkeypatch)
    helper = helper_mod.FaceRestoreHelper.__new__(helper_mod.FaceRestoreHelper)

    with pytest.raises(ValueError, match='None'):
        helper.read_image(None)


def test_read_image_accepts_valid_arrays(monkeypatch):
    helper_mod, _ = _load_helper_module(monkeypatch)
    helper = helper_mod.FaceRestoreHelper.__new__(helper_mod.FaceRestoreHelper)

    bgr = np.zeros((8, 8, 3), dtype=np.uint8)
    helper.read_image(bgr)
    assert helper.input_img.shape == (8, 8, 3)

    rgba = np.zeros((8, 8, 4), dtype=np.uint8)
    helper.read_image(rgba)
    assert helper.input_img.shape == (8, 8, 3)

    gray = np.zeros((8, 8), dtype=np.uint8)
    helper.read_image(gray)
    assert helper.input_img.shape == (8, 8, 3)

    img16 = np.full((8, 8, 3), 65535, dtype=np.uint16)
    helper.read_image(img16)
    assert helper.input_img.shape == (8, 8, 3)
    assert np.allclose(helper.input_img, 255.0)
