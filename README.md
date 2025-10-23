# DigitAb_DA
Updated domain-adaptive segmentation model

## Conda Environment 
### i200_environment.yml works with the b200 gpus, and L4
### Singularity environment may be old, not sure if it still works or not

## Checkpoints
### Checkpoints for the glomerular segmentation network are located here:
#### /blue/pinaki.sarder/nlucarelli/iMAS/GLOM/checkpoints/
#### ckpt_best.pth is the model saved with best validation accuracy

## Data for predictions
### Located here:
#### /orange/pinaki.sarder/nlucarelli/GLOM/Unlabeled

## Running predictions
### predict_semi.py runs the predictions
### Runs based on yaml experiment file listed in the command line in the s_run.sh file
### yaml experiment file lists directory where slide files should be located 
### 'data_root' and 'data_list' should point to directory
### 'predictions' > 'output_fm' controls output type 
#### options = '.tif' or '.xml', with '.xml' being best for glom outputs
### 'confidence_threshold' controls the threshold softmax output for foreground pixels
#### Higher value = more pixels predicted as foreground (glomeruli)
### 'net' > 'num_classes' should be set to 2 for glomerular segmentation network

## Directory structure
### labeled.txt, unlabeled.txt, pred.txt, val.txt files list slides for each
### pred.txt lists files that will be loaded for predictions
