"""
Sanity check script to verify the dependencies needed by `predict_semi.py`.

Running this script will attempt to import every module used in `predict_semi.py`.
If a dependency is missing, Python will raise the corresponding ImportError.
"""


# Standard library imports
import argparse  # noqa: F401 - imported for dependency verification
import yaml  # noqa: F401
import os  # noqa: F401
import os.path as osp  # noqa: F401
import pprint  # noqa: F401
import warnings  # noqa: F401

# Third-party libraries
import numpy as np  # noqa: F401
from tqdm import tqdm  # noqa: F401
import tiffslide as openslide  # noqa: F401
import torch.backends.cudnn as cudnn  # noqa: F401
import torch  # noqa: F401
import torch.nn.functional as F  # noqa: F401
from torch.utils.tensorboard import SummaryWriter  # noqa: F401

# Project-specific modules
from imas.models.discriminator import FCDiscriminator, OutspaceDiscriminator  # noqa: F401
from imas.dataset.xml_output import xml_suey  # noqa: F401
from imas.dataset.builder import get_loader_pred  # noqa: F401
from imas.models.model_helper import ModelBuilder  # noqa: F401
from imas.utils.dist_helper import setup_distributed  # noqa: F401
from imas.utils.utils import load_state, set_random_seed, setup_default_logging  # noqa: F401
from imas.utils.cleanSegmentation import cleanPostProc  # noqa: F401

def main() -> None:
    """Entry point that reports the result of the import verification."""
    print("All predict_semi.py dependencies imported successfully.")


if __name__ == "__main__":
    main()
