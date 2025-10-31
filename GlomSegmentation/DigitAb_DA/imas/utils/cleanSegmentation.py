#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jul 29 16:24:57 2025

@author: nlucarelli
"""
################################################ IMPORTS #######################################################
from skimage.measure import regionprops, label
import numpy as np
from tqdm import tqdm


def cleanPostProc(mask):
    mask = mask[0,:,:]
    mask_ws = mask>0 
    li = label(mask_ws)
    new_mask = np.uint8(np.zeros_like(mask))
    mask_props = regionprops(li,intensity_image=mask)

    for prop in tqdm(mask_props,desc='cleaning...'):
        unel, counts = np.unique(prop.image_intensity[prop.image>0], return_counts=True)
        fin = unel[np.argmax(counts)]
        bbox = prop.bbox
        new_mask[bbox[0]:bbox[2],bbox[1]:bbox[3]] = np.uint8(prop.image>0)*fin

    return new_mask
