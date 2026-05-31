"""
DQW-Net: Dirac-Operator Driven Quantum Walk Network for Accelerated MRI Reconstruction
IEEE Signal Processing Letters

Setup configuration for the dqwnet package.
"""

from setuptools import setup, find_packages
from pathlib import Path

# Read long description from README
long_description = (Path(__file__).parent / "README.md").read_text(encoding="utf-8")

setup(
    name="dqwnet",
    version="1.0.0",
    author="DQW-Net Authors",
    description=(
        "DQW-Net: Dirac-Operator Driven Quantum Walk Reconstruction "
        "for Accelerated MRI — IEEE Signal Processing Letters"
    ),
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/your-username/DQW-Net",
    packages=find_packages(exclude=["tests*", "notebooks*", "scripts*"]),
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.0.0",
        "torchdiffeq>=0.2.3",
        "numpy>=1.24.0",
        "scipy>=1.10.0",
        "scikit-learn>=1.2.0",
        "h5py>=3.8.0",
        "nibabel>=5.1.0",
        "torchmetrics>=0.11.0",
        "scikit-image>=0.20.0",
        "PyYAML>=6.0",
        "einops>=0.6.1",
        "tqdm>=4.65.0",
        "matplotlib>=3.7.0",
        "click>=8.1.0",
        "rich>=13.0.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "pytest-cov>=4.0.0",
            "black>=23.0.0",
            "isort>=5.12.0",
            "flake8>=6.0.0",
        ],
        "notebook": [
            "jupyter>=1.0.0",
            "ipywidgets>=8.0.0",
            "imageio>=2.31.0",
        ],
        "logging": [
            "tensorboard>=2.13.0",
            "wandb>=0.15.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "dqwnet-train=scripts.train:main",
            "dqwnet-eval=scripts.evaluate:main",
            "dqwnet-reconstruct=scripts.reconstruct:main",
        ],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Medical Science Apps.",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    keywords=[
        "MRI reconstruction",
        "accelerated MRI",
        "quantum walk",
        "Dirac operator",
        "Clifford algebra",
        "graph neural network",
        "adjoint state method",
        "deep learning",
        "IEEE Signal Processing Letters",
    ],
)
