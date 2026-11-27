from setuptools import setup
from pybind11.setup_helpers import Pybind11Extension, build_ext
import sys

ext_modules = [
    Pybind11Extension(
        "core",
        ["core.cpp"],
        cxx_std=17,
        extra_compile_args=['/O2', '/openmp'] if sys.platform == 'win32' else ['-O3', '-fopenmp']
    ),
]

setup(
    name="core",
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
)