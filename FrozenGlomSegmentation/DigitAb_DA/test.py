import os, sys, glob
import argparse

def checkppoint_content(path):
    #Check contents of the checkpoint file
    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state_dict = checkpoint['model_state']

    for k, v in state_dict.items():
        k = k.replace('module.', '')
        print(f"{k}: {v.shape}")


def main(args):
    checkppoint_content(args.path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create a text file listing image paths.")
    parser.add_argument("--path", dest="path", required=True, help="Model File")
    args = parser.parse_args()
    main(args)

# python test.py --path /orange/pinaki.sarder/anish.tatke/iMAS/Test_pred/checkpoints/ckpt_best.pth