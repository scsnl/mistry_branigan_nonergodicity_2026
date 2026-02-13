"""Using "default mode_association-test_z_FDR_0.01.nii", which was retrieved 
from  https://neurosynth.org/analyses/terms/default%20mode/ on 2024-02-05 (A 
Neurosynth automatic metaanalysis of 777 studies for the term 
'default mode'), create a 6mm isotropic ROI for the PCC and another for the
mPFC.
"""


import numpy as np
from nilearn import image
from nilearn.regions import connected_regions


ns_img = '/oak/stanford/groups/menon/projects/branigan/2023_abcd_glm/data/brain_masks/default mode_association-test_z_FDR_0.01.nii.gz'
regions_value_img, _ = connected_regions(
    ns_img,
    extract_type='connected_components')
PCC = image.get_data(regions_value_img.slicer[:,:,:,3])
vmPFC = image.get_data(regions_value_img.slicer[:,:,:,4])

for name,roi in zip(['PCC','vmPFC'],[PCC,vmPFC]):
    peak = np.unravel_index(roi.argmax(), roi.shape)
    mask = np.zeros_like(roi,dtype='bool')
    for i in range(-3,4):
        for j in range(-3,4):
            for k in range(-3,4):
                mask[(peak[0]+i,peak[1]+j,peak[2]+k)] = 1
    image.new_img_like(ns_img,mask).to_filename(
        f'/oak/stanford/groups/menon/projects/branigan/2023_abcd_glm/data/brain_masks/{name}.nii')