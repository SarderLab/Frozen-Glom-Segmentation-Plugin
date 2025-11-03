"""
Sanity check script to verify the dependencies needed by `predict_semi.py`.

Running this script will attempt to import every module used in `predict_semi.py`.
If a dependency is missing, Python will raise the corresponding ImportError.
"""


def main() -> None:
    
    from imas.models import resnet
    print('imas OK, resnet symbols:', [n for n in dir(resnet) if n.startswith('resnet')][:3])

if __name__ == "__main__":
    main()
