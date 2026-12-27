from setuptools import find_packages, setup

setup(
    name="dircnet",
    version="1.0.0",
    description="Direction-aware convolution with centreline connectivity supervision "
                "for fine netting segmentation",
    packages=find_packages(include=["dircnet", "dircnet.*"]),
    python_requires=">=3.8",
    install_requires=[
        "torch>=1.13",
        "mmengine>=0.10.0",
        "mmcv>=2.0.0",
        "scikit-image",
        "scipy",
    ],
)
