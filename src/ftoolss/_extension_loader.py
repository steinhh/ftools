"""Load a compiled extension using only suffixes supported by this interpreter."""

import importlib.machinery
import importlib.util
import os


def load_extension(module_name, search_directories):
    for directory in search_directories:
        for suffix in importlib.machinery.EXTENSION_SUFFIXES:
            path = os.path.join(directory, module_name + suffix)
            if not os.path.isfile(path):
                continue
            loader = importlib.machinery.ExtensionFileLoader(module_name, path)
            spec = importlib.util.spec_from_loader(module_name, loader)
            if spec is None:
                raise ImportError(f"Could not create module spec for {module_name}")
            module = importlib.util.module_from_spec(spec)
            loader.exec_module(module)
            return module

    locations = ", ".join(search_directories)
    raise ImportError(
        f"Could not locate a compatible compiled extension for {module_name} in {locations}"
    )
