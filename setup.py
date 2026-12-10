# -*- coding: utf-8 -*-
from setuptools import find_packages, setup, Extension
from setuptools.command.build_ext import build_ext
import os

with open("README.md","r",encoding="utf-8-sig") as f:
    readme = f.read()

with open("requirements.txt","r",encoding="utf-8-sig") as f:
    requirements = [i.strip() for i in f.readlines()]

try:
    import pybind11
    compile_args = ["/std:c++17", "/O2"] if os.name == "nt" else ["-std=c++17", "-O3"]
    ext_modules = [Extension(
        "pythaitts._core",
        ["pythaitts/_core.cpp"],
        include_dirs=[pybind11.get_include()],
        language="c++",
        extra_compile_args=compile_args,
    )]
except ImportError:
    ext_modules = []

setup(
    name="PyThaiTTS-Velocity",
    version="1.0.0",
    description="High-quality Thai TTS built for speed.",
    long_description=readme,
    long_description_content_type="text/markdown",
    author="HadeShiki",
    url="https://github.com/HadeShiki/PyThaiTTS-Velocity",
    packages=find_packages(),
    ext_modules=ext_modules,
    package_data={
        "pythaitts.pretrained.fastthaig2p": ["data/*", "data/fallback/*"],
        "pythaitts.pretrained.makham": ["data/*"],
    },
    include_package_data=True,
    python_requires=">=3.6",
    install_requires=requirements,
    extras_require={
        "vachanatts": ["vachanatts"],
        "vachana": ["vachanatts"],
        "realtime": ["RealtimeTTS"],
        "voice-style": ["librosa>=0.10"],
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
