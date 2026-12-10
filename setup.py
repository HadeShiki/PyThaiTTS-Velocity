# -*- coding: utf-8 -*-
import os
import sys

from setuptools import Extension, find_packages, setup

with open("README.md","r",encoding="utf-8-sig") as f:
    readme = f.read()

with open("requirements.txt","r",encoding="utf-8-sig") as f:
    requirements = [i.strip() for i in f.readlines()]

# The C++ accelerator is optional: the package is complete in pure Python.
# Declaring it `optional` means a machine without a compiler still installs
# normally instead of failing, while release workflows can set
# PYTHAITTS_REQUIRE_NATIVE=1 to turn a missing accelerator into a hard error.
require_native = os.environ.get("PYTHAITTS_REQUIRE_NATIVE", "").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)

try:
    import pybind11
except ImportError:
    ext_modules = []
    if require_native:
        raise
    print(
        "warning: pybind11 is not installed, so the C++ accelerator "
        "(pythaitts._core) will not be built; the pure-Python fallback is used. "
        "Install pybind11 to enable it.",
        file=sys.stderr,
    )
else:
    compile_args = ["/std:c++17", "/O2"] if os.name == "nt" else ["-std=c++17", "-O3"]
    ext_modules = [Extension(
        "pythaitts._core",
        ["pythaitts/_core.cpp"],
        include_dirs=[pybind11.get_include()],
        language="c++",
        extra_compile_args=compile_args,
        optional=not require_native,
    )]

setup(
    name="PyThaiTTS-Velocity",
    version="1.0.0",
    description="High-quality Thai TTS built for speed.",
    long_description=readme,
    long_description_content_type="text/markdown",
    author="HadeShiki",
    url="https://github.com/HadeShiki/PyThaiTTS-Velocity",
    packages=find_packages(exclude=("tests", "tests.*")),
    ext_modules=ext_modules,
    package_data={
        "pythaitts.pretrained.fastthaig2p": ["data/*", "data/fallback/*"],
        "pythaitts.pretrained.makham": ["data/*"],
    },
    # Runtime data is declared explicitly above for wheels and collected by
    # MANIFEST.in for sdists; letting setuptools also treat every data
    # directory as package data produces spurious warnings and ships _core.cpp.
    include_package_data=False,
    python_requires=">=3.9",
    install_requires=requirements,
    extras_require={
        "build": ["pybind11>=2.10"],
        "vachanatts": ["vachanatts"],
        "vachana": ["vachanatts"],
        "realtime": ["RealtimeTTS"],
    },
    license="Apache Software License 2.0",
    zip_safe=False,
    keywords=[
        "Thai",
        "NLP",
        "natural language processing",
        "text analytics",
        "text processing",
        "localization",
        "computational linguistics",
        "text-to-speech",
    ],
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Programming Language :: Python :: 3",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: Apache Software License",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Text Processing",
        "Topic :: Text Processing :: General",
        "Topic :: Text Processing :: Linguistic",
    ],
    project_urls={
        "Documentation": "https://github.com/pythainlp/pythaitts",
        "Source": "https://github.com/pythainlp/pythaitts",
        "Bug Reports": "https://github.com/pythainlp/pythaitts/issues",
    },
)
