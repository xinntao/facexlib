import importlib
import importlib.util
import pytest
import sys
import types
from pathlib import Path


class _FakeModel:

    def __init__(self, *args, **kwargs):
        self.dtype = 'float32'
        self.eval_called = False
        self.device = None
        self.loaded_state = None

    def load_state_dict(self, state_dict, strict=True):
        self.loaded_state = (state_dict, strict)

    def eval(self):
        self.eval_called = True
        return self

    def to(self, device):
        self.device = device
        return self

    def half(self):
        self.dtype = 'float16'
        return self


def _load_parsing_module(monkeypatch, tmp_path):
    try:
        import torch  # noqa: F401
        return importlib.import_module('facexlib.parsing'), True
    except ImportError:
        pass

    repo_root = Path(__file__).resolve().parent.parent
    fake_torch = types.ModuleType('torch')
    fake_torch.float16 = 'float16'
    fake_torch.float32 = 'float32'
    fake_torch.load = lambda path, map_location=None: {'weight': path}

    fake_facexlib = types.ModuleType('facexlib')
    fake_facexlib.__path__ = [str(repo_root / 'facexlib')]

    fake_utils = types.ModuleType('facexlib.utils')

    def _fake_load_file_from_url(url, model_dir=None, progress=True, file_name=None, save_dir=None):
        return str(tmp_path / Path(url).name)

    fake_utils.load_file_from_url = _fake_load_file_from_url

    fake_bisenet = types.ModuleType('facexlib.parsing.bisenet')
    fake_bisenet.BiSeNet = _FakeModel

    fake_parsenet = types.ModuleType('facexlib.parsing.parsenet')
    fake_parsenet.ParseNet = _FakeModel

    for mod_name in list(sys.modules):
        if mod_name == 'facexlib' or mod_name.startswith('facexlib.'):
            monkeypatch.delitem(sys.modules, mod_name, raising=False)

    monkeypatch.setitem(sys.modules, 'torch', fake_torch)
    monkeypatch.setitem(sys.modules, 'facexlib', fake_facexlib)
    monkeypatch.setitem(sys.modules, 'facexlib.utils', fake_utils)
    monkeypatch.setitem(sys.modules, 'facexlib.parsing.bisenet', fake_bisenet)
    monkeypatch.setitem(sys.modules, 'facexlib.parsing.parsenet', fake_parsenet)

    spec = importlib.util.spec_from_file_location(
        'facexlib.parsing', repo_root / 'facexlib' / 'parsing' / '__init__.py')
    parsing_mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, 'facexlib.parsing', parsing_mod)
    spec.loader.exec_module(parsing_mod)
    return parsing_mod, False


@pytest.mark.parametrize('model_name,filename', [
    ('bisenet', 'parsing_bisenet.pth'),
    ('parsenet', 'parsing_parsenet.pth'),
])
def test_init_parsing_model_half_precision(monkeypatch, tmp_path, model_name, filename):
    parsing_mod, has_real_torch = _load_parsing_module(monkeypatch, tmp_path)

    if has_real_torch:
        import torch

        if model_name == 'bisenet':
            dummy = parsing_mod.BiSeNet(num_class=19)
        else:
            dummy = parsing_mod.ParseNet(in_size=512, out_size=512, parsing_ch=19)
        torch.save(dummy.state_dict(), tmp_path / filename)

        model_fp32 = parsing_mod.init_parsing_model(
            model_name=model_name,
            half=False,
            device='cpu',
            model_rootpath=str(tmp_path),
        )
        model_fp16 = parsing_mod.init_parsing_model(
            model_name=model_name,
            half=True,
            device='cpu',
            model_rootpath=str(tmp_path),
        )
        assert next(model_fp32.parameters()).dtype == torch.float32
        assert next(model_fp16.parameters()).dtype == torch.float16
    else:
        model_fp32 = parsing_mod.init_parsing_model(
            model_name=model_name,
            half=False,
            device='cpu',
            model_rootpath=str(tmp_path),
        )
        model_fp16 = parsing_mod.init_parsing_model(
            model_name=model_name,
            half=True,
            device='cpu',
            model_rootpath=str(tmp_path),
        )
        assert model_fp32.dtype == 'float32'
        assert model_fp16.dtype == 'float16'
