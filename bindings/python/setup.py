# © 2026 Tony dev web. SPDX-License-Identifier: MIT
"""Wheel of the Python bindings, with the shared library inside.

    cargo build --release
    python3 bindings/python/build_wheel.py
"""
from setuptools import setup
from setuptools.dist import Distribution

try:
    from wheel.bdist_wheel import bdist_wheel

    class PlatformWheel(bdist_wheel):
        """ctypes, no extension module: any Python 3, but one platform."""

        def finalize_options(self):
            super().finalize_options()
            self.root_is_pure = False

        def get_tag(self):
            _, _, plat = super().get_tag()
            return "py3", "none", plat

    cmdclass = {"bdist_wheel": PlatformWheel}
except ImportError:
    cmdclass = {}


class BinaryDistribution(Distribution):
    def has_ext_modules(self):
        return True


setup(
    name="pioupiou-moteur-jepa",
    version="0.1.0",
    description="Python bindings of Pioupiou moteur JEPA (CPU inference of JEPA text encoders, GGUF files)",
    packages=["moteur_jepa"],
    package_data={"moteur_jepa": ["*.dylib", "*.so", "*.dll"]},
    python_requires=">=3.8",
    license="MIT",
    distclass=BinaryDistribution,
    cmdclass=cmdclass,
)
