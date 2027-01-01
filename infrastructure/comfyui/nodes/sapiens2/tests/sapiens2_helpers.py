"""Load the pack's pure processing modules by path, without ComfyUI."""

import importlib.util
from pathlib import Path
import sys

PACKAGE_PATH = Path(__file__).resolve().parents[1]


def load(name):
    module_name = f"sapiens2_processing_{name}"
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, PACKAGE_PATH / "processing" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module
