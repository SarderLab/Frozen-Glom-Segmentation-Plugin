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
    # Same logic you had with setuptools_scm
    from setuptools_scm.version import get_local_node_and_date
    if os.getenv('CIRCLE_BRANCH') in {'master'}:
        return ''
    else:
        return get_local_node_and_date(version)

setup(
    name='podo',
    use_scm_version={'local_scheme': prerelease_local_scheme},
    description='A Python toolkit for Histopathology Image Analysis',
    long_description=read_long_description(),
    long_description_content_type='text/x-rst',
    author='Harishwar Reddy Kasireddy',
    author_email='harishwarreddy.k@ufl.edu',
    url='https://github.com/SarderLab/SC_seg',
    license='Apache Software License 2.0',

    # Project layout
    packages=find_packages(exclude=['tests', '*_test']),
    package_dir={'SC_seg': 'SC_seg'},
    include_package_data=True,

    # IMPORTANT: keep Python 3.9 floor to match base image & your prior TF1 tooling constraints
    python_requires=">=3.9,<3.12",

    install_requires=[
        "numpy>=2.0,<3.0",
        "scipy>=1.13,<2.0",
        "Pillow>=11.0.0,<12",
        "opencv-python>=4.7",
        "scikit-image>=0.24",
        "tiffslide>=2.0",
        "tqdm>=4.66",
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
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3 :: Only',
        'Programming Language :: Python :: 3.9',
        'Topic :: Scientific/Engineering :: Artificial Intelligence',
        'Topic :: Software Development :: Libraries :: Python Modules',
    ],
    zip_safe=False,
)