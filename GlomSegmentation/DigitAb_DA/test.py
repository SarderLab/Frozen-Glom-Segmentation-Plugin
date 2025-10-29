import os, sys
import argparse

def checkppoint_content(path):
    #Check contents of the checkpoint file
    import torch
    checkpoint = torch.load(path, map_location="cpu")
    print("Checkpoint keys:")
    for key in checkpoint.keys():
        print(f" - {key}")

def main(args):
    checkppoint_content(args.path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create a text file listing image paths.")
    parser.add_argument("--path", dest="path", required=True, help="Model File")
    args = parser.parse_args()
    main(args)

# python test.py --path /orange/pinaki.sarder/anish.tatke/iMAS/Test_pred/checkpoints/ckpt_best.pth