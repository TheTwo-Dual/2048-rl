import sys

from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

if sys.platform == "win32":
    compile_args = ["/O2", "/openmp:llvm"]
    link_args = []
else:
    compile_args = ["-O3", "-fopenmp"]
    link_args = ["-fopenmp"]

ext_modules = [
    Pybind11Extension(
        "core",
        ["core.cpp"],
        cxx_std=17,
        extra_compile_args=compile_args,
        extra_link_args=link_args,
    ),
]

setup(
    name="core",
    version="2.0.2.0",
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
)
