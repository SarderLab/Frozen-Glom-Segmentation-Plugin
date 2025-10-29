import os, sys, glob
import argparse

def checkppoint_content(path):
    #Check contents of the checkpoint file
    import torch
    checkpoint = torch.load(path, map_location="cpu")
    print("Checkpoint keys:")
    for key in checkpoint.keys():
        print(f" - {key}")


def main(args):
    prediction_xmls = glob.glob(os.path.join(args.path, "*.xml"))
    for xml_file in prediction_xmls:
        print(f"Processing prediction XML: {xml_file}")
        image_name = os.path.basename(xml_file).rsplit(".", 1)[0]
        print(f"Image name: {image_name}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create a text file listing image paths.")
    parser.add_argument("--path", dest="path", required=True, help="Model File")
    args = parser.parse_args()
    main(args)

# python test.py --path /orange/pinaki.sarder/anish.tatke/iMAS/Test_pred/