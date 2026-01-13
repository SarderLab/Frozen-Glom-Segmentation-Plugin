import os, sys
import argparse

def get_file_list(path, out, exts):
    exts = {e.strip().lower().lstrip(".") for e in exts.split(",") if e.strip()}
    with open(out, "w") as out_f:
        for dirpath, _, filenames in os.walk(path):
            for fn in filenames:
                if os.path.splitext(fn)[1].lower().lstrip(".") in exts:
                    out_f.write(os.path.abspath(os.path.join(dirpath, fn)) + "\n")
    return os.path.join(path, out)

def main(args):
    out = os.path.join(args.path, args.out)
    print(get_file_list(args.path, out, args.exts))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create a text file listing image paths.")
    parser.add_argument("--path", dest="path", required=True, help="Root directory to search for images")
    parser.add_argument("--out", default="pred.txt", help="Output text file")
    parser.add_argument(
        "--exts",
        default="svs,tif,tiff,czi,scn",
        help="Comma-separated image extensions (no dots)"
    )
    args = parser.parse_args()
    main(args)

# python file_fill.py --path /orange/pinaki.sarder/anish.tatke/iMAS/Test_pred