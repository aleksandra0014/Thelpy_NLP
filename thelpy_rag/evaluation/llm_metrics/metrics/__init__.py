"""Metryki: każdy moduł w tym katalogu jest importowany automatycznie i rejestruje się przez @register."""
import importlib
import pkgutil

for _m in pkgutil.iter_modules(__path__):
    importlib.import_module(f"{__name__}.{_m.name}")
