import os
from pathlib import Path
from setuptools import setup, find_packages

def read_long_description():
    for candidate in ("README.rst", "README.md"):
        p = Path(__file__).with_name(candidate)
        if p.exists():
            return p.read_text(encoding="utf-8")
    return "Package description."

def prerelease_local_scheme(version):
    from setuptools_scm.version import get_local_node_and_date
    return '' if os.getenv('CIRCLE_BRANCH') in {'master'} else get_local_node_and_date(version)

setup(
    name='digit_AB',
    use_scm_version={'local_scheme': prerelease_local_scheme},
    description='A Python toolkit for Histopathology Image Analysis',
    long_description=read_long_description(),
    long_description_content_type='text/x-rst',
    author='Anish Tatke',
    author_email='anish.tatke@ufl.edu',
    url='https://github.com/SarderLab/DigitAb_DA',
    license='Apache Software License 2.0',
    packages=find_packages(exclude=['tests', '*_test']),
    package_dir={'FrozenGlomSegmentation': 'FrozenGlomSegmentation'},
    include_package_data=True,
    python_requires=">=3.12,<3.13",
    # Keep heavy GPU stack (torch/vision/audio) in Dockerfile for CUDA pinning.
    install_requires=[
        "numpy>=2.0,<3.0",
        "pandas>=2.3,<3.0",
        "scipy>=1.13,<2.0",
        "matplotlib>=3.10.1",
        "Pillow>=11.0.0,<12",
        "opencv-python>=4.7",
        "scikit-image>=0.24",
        "tiffslide>2.5.0",
        "tifffile>=2025.3.30,<2025.5.21",
        "zarr>=2.18.7,<3.0",
        "tqdm>=4.66",
        "tensorboard>=2.18.0,<2.20.0",
        "czifile>=2019.7.2",
        "girder-slicer-cli-web",
        "girder-client",
        "ctk-cli",
        "lxml>=5.0",
        "joblib>=1.3",
        "openpyxl>=3.1.5",
        "xlrd<2.0.0",
    ],

    classifiers=[
        'Development Status :: 5 - Production/Stable',
        'License :: OSI Approved :: Apache Software License',
        'Programming Language :: Python :: 3 :: Only',
        'Programming Language :: Python :: 3.12',
        'Topic :: Scientific/Engineering :: Artificial Intelligence',
        'Topic :: Software Development :: Libraries :: Python Modules',
    ],
    zip_safe=False,
)