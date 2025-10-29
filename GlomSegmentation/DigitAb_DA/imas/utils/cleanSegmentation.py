#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jul 29 16:24:57 2025

@author: nlucarelli
"""

###
from time import time
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter
from skimage.morphology import (
    remove_small_objects, binary_opening, disk, binary_dilation
)
from skimage.segmentation import clear_border,watershed
from skimage.measure import regionprops, label
from skimage.morphology import reconstruction
from scipy.ndimage import binary_fill_holes
from tqdm import tqdm
from scipy import ndimage as ndi
import warnings

# def imextendedmax(image, h):
#     # Rough equivalent of imextendedmax using morphological reconstruction
#     h_image = image - h
#     h_image[h_image < 0] = 0
#     reconstructed = reconstruction(h_image, image, method='dilation')
#     return image - reconstructed > 0
#
#
# # from joblib import Parallel, delayed
#
# def split_nuclei_functional(nucleus_mask):
#     # Parameters
#     min_size = 50
#     gauss_sig = 1
#     peak_est_thr = 0.1
#     max_hole_size = 100
#
#     time0 = time()
#     print('Removing small objects...')
#     nuclear_individuals = remove_small_objects(nucleus_mask.astype(bool), min_size)
#     nuclear_individuals = clear_border(nuclear_individuals)
#     time1 = time()
#     print(f'Elapsed: {time1-time0:.2f}s')
#
#     print('Finding distance transform...')
#     ndt = distance_transform_edt(nuclear_individuals)
#     ndtf = gaussian_filter(ndt, sigma=gauss_sig)
#     time2 = time()
#     print(f'Elapsed: {time2-time1:.2f}s')
#
#     print('Detecting peaks...')
#     nuc_peaks = imextendedmax(ndtf, peak_est_thr * np.max(ndtf))
#     time3 = time()
#     print(f'Elapsed: {time3-time2:.2f}s')
#
#     print('Identifying clumped nuclei...')
#
#     clump_mask = nuclear_individuals & ~nuc_peaks
#     labeled_clumps = label(clump_mask)
#
#     # Parallel Euler number filtering
#     def is_clumped(region):
#         return region.label if region.euler_number < 1 else None
#
#     labels_to_keep = Parallel(n_jobs=-1,backend='threading')(
#         delayed(is_clumped)(region)
#         for region in regionprops(labeled_clumps, cache=True)
#     )
#
#     multiple_nucs = np.isin(labeled_clumps, list(filter(None, labels_to_keep)))
#     time4 = time()
#     print(f'Elapsed: {time4-time3:.2f}s')
#
#     print('Filling holes...')
#     # filled_image = binary_fill_holes(multiple_nucs)
#     # holes_filled = filled_image & ~multiple_nucs
#
#     # labeled_holes = label(holes_filled)
#     # for region in regionprops(labeled_holes, cache=True):
#     #     if region.area >= max_hole_size:
#     #         holes_filled[labeled_holes == region.label] = False
#
#     # multiple_nucs |= holes_filled
#     time5 = time()
#     print(f'Elapsed: {time5-time4:.2f}s')
#
#     print('Separating single and multiple nuclei...')
#     single_nucs = nuclear_individuals & ~multiple_nucs
#     whole_map = np.zeros_like(nucleus_mask, dtype=np.uint8)
#
#     label_matrix = label(multiple_nucs)
#     props = regionprops(label_matrix, cache=True)
#     time6 = time()
#     print(f'Elapsed: {time6-time5:.2f}s')
#
#     print(f"Splitting {len(props)} clumped nuclei (parallel)...")
#
#     # return props,label_matrix,nuc_peaks
#
#     def process_clump(prop):
#         minr, minc, maxr, maxc = prop.bbox
#         crop = (label_matrix[minr:maxr, minc:maxc] == prop.label)
#         crop = binary_fill_holes(crop)
#         peaks_crop = nuc_peaks[minr:maxr, minc:maxc]
#         mn_peaks = peaks_crop & crop
#         mn_dt = distance_transform_edt(crop)
#         markers = label(mn_peaks)
#         if np.max(markers) == 0:
#             return minr, minc, maxr, maxc, np.zeros_like(crop, dtype=bool)
#         with warnings.catch_warnings():
#             warnings.simplefilter("ignore")
#             L = watershed(-mn_dt, markers=markers, mask=crop)#, compactness=0.001)
#
#         border_mask = ndi.grey_dilation(L, size=(3, 3)) != ndi.grey_erosion(L, size=(3, 3))
#         L[border_mask] = 0
#
#         segmented = (L > 0) & crop
#         # segmented = remove_small_objects(segmented, min_size)
#         return minr, minc, maxr, maxc, segmented.astype(np.uint8)
#
#     results = Parallel(n_jobs=-1, backend='threading')(
#         delayed(process_clump)(prop) for prop in props
#     )
#
#
#     for minr, minc, maxr, maxc, segmented in results:
#         # print(np.max(segmented))
#         whole_map[minr:maxr, minc:maxc] |= segmented
#
#     # return whole_map
#
#
#     final_nuclei = (whole_map > 0) | single_nucs
#     time7 = time()
#     print(f'Elapsed: {time7-time6:.2f}s')
#     print(f'Total time: {time7 - time0:.2f}s')
#
#     return final_nuclei.astype(np.uint8)
#
#
#
#
# def split_nuclei_functional_old(nucleus_mask):
#     # Parameters
#     min_size = 10
#     gauss_sig = 1
#     peak_est_thr = 0.05
#
#     time0 = time()
#     # Step 1: Remove small objects and clear borders
#     print('Removing small objects...')
#     nuclear_individuals = remove_small_objects(nucleus_mask.astype(bool), min_size)
#     nuclear_individuals = clear_border(nuclear_individuals)
#
#     time1 = time()
#     print(f'Elapsed: {time1-time0}')
#
#     # Step 2: Distance transform and peak smoothing
#     print('Finding distance transform...')
#     ndt = distance_transform_edt(nuclear_individuals)
#     ndtf = gaussian_filter(ndt, sigma=gauss_sig)
#
#     time2 = time()
#     print(f'Elapsed: {time2-time1}')
#
#     # Step 3: Detect peaks using extended-maxima transform
#     print('Detecting peaks...')
#     nuc_peaks = imextendedmax(ndtf, peak_est_thr * np.max(ndtf))
#
#     time3 = time()
#     print(f'Elapsed: {time3-time2}')
#     # Step 4: Identify clumped nuclei
#     print('Identifying clumped nuclei')
#     clump_mask = (nuclear_individuals & ~nuc_peaks)
#     multiple_nucs = np.zeros_like(clump_mask)
#     labeled_clumps = label(clump_mask)
#     for region in regionprops(labeled_clumps):
#         if region.euler_number < 1:
#             multiple_nucs[labeled_clumps == region.label] = 1
#
#     time4 = time()
#     print(f'Elapsed: {time4-time3}')
#
#     # Step 5: Fill holes and remove small ones
#     print('Filling holes...')
#     filled_image = binary_fill_holes(multiple_nucs)
#     holes_filled = filled_image & ~multiple_nucs
#
#     labeled_holes = label(holes_filled)
#     stats = regionprops(labeled_holes)
#     max_hole_size = 25
#     for i, region in enumerate(stats):
#         if region.area >= max_hole_size:
#             holes_filled[labeled_holes == region.label] = 0
#     holes_filled = holes_filled.astype(bool)
#
#     multiple_nucs |= holes_filled
#
#     time5 = time()
#     print(f'Elapsed: {time5-time4}')
#
#     # Step 6: Separate single and multiple nuclei
#     print('Separating single and multiple nuclei...')
#     single_nucs = nuclear_individuals & ~multiple_nucs
#     whole_map = np.zeros_like(nucleus_mask, dtype=np.uint8)
#
#     label_matrix = label(multiple_nucs)
#     props = regionprops(label_matrix)
#
#     time6 = time()
#     print(f'Elapsed: {time6-time5}')
#
#
#     print(f"Splitting: {len(props)} nuclei")
#     step_size = max(len(props) // 10, 1)
#
#     for i, prop in enumerate(props, start=1):
#         if i % step_size == 0:
#             print(f"{(10 * i // step_size)}% complete")
#
#         minr, minc, maxr, maxc = prop.bbox
#         crop = (label_matrix[minr:maxr, minc:maxc] == prop.label)
#         nuc_peaks_crop = nuc_peaks[minr:maxr, minc:maxc]
#
#         mn_dt = distance_transform_edt(crop)
#         mn_peaks = nuc_peaks_crop & crop
#         mn_w = watershed(-mn_dt)
#         ridgelines = mn_w == 0
#
#         # Marker-based watershed
#         markers = np.zeros_like(mn_dt, dtype=int)
#         markers[mn_peaks] = 1
#         markers[ridgelines] = 2
#
#         with warnings.catch_warnings():
#             warnings.simplefilter("ignore")  # suppress watershed warnings
#             L = watershed(-mn_dt, markers=markers, mask=crop)
#
#         segmented_nuclei = (L > 0) & crop
#         segmented_nuclei = remove_small_objects(segmented_nuclei, min_size)
#         # segmented_nuclei = binary_opening(segmented_nuclei, disk(1))
#
#         whole_map[minr:maxr, minc:maxc] |= segmented_nuclei
#
#     final_nuclei = (whole_map > 0) | single_nucs
#
#     time7 = time()
#     print(f'Elapsed: {time7-time6}')
#     return final_nuclei.astype(np.uint8)


def cleanPostProc(mask):

    mask = mask[0,:,:]

    mask_ws = mask>0 #split_nuclei_functional(mask>0)

    # return mask_ws

    li = label(mask_ws)

    new_mask = np.uint8(np.zeros_like(mask))

    mask_props = regionprops(li,intensity_image=mask)

    for prop in tqdm(mask_props,desc='cleaning...'):
        # if prop.area > 1000:
        #     bbox = prop.bbox
        #     new_mask[bbox[0]:bbox[2],bbox[1]:bbox[3]] += np.uint8(prop.image)
        #     continue
        # idx = prop.label
        unel, counts = np.unique(prop.image_intensity[prop.image>0], return_counts=True)

        fin = unel[np.argmax(counts)]

        bbox = prop.bbox


        new_mask[bbox[0]:bbox[2],bbox[1]:bbox[3]] = np.uint8(prop.image>0)*fin

    return new_mask
