# -*- coding: utf-8 -*-
"""
Spyder Editor

This is a temporary script file.
"""

from glob import glob
from xml_to_mask_6 import xml_to_mask
import tiffslide as openslide
import os
import numpy as np
import tifffile as ti

def replace_file_extension(file_path, new_extension):
    # Split the file path into directory, base filename, and extension
    directory, filename_with_extension = os.path.split(file_path)
    filename, current_extension = os.path.splitext(filename_with_extension)

    # Replace the current extension with the new one
    new_filename = filename + new_extension

    # Join the directory and the new filename to get the new file path
    new_file_path = os.path.join(directory, new_filename)

    return new_file_path

slide_path = '/blue/pinaki.sarder/nlucarelli/BL_segmentation/slides_intestine/'

xmls = glob(slide_path + '*.xml')

for xml in xmls:
    slide = openslide.OpenSlide(replace_file_extension(xml, '.svs'))
    x,y = slide.dimensions
    
    mask = (xml_to_mask(xml, (0,0), (x,y))).astype(np.uint8)
    
    ti.imwrite(replace_file_extension(xml, '_ignore.tif'),mask,photometric='minisblack')
