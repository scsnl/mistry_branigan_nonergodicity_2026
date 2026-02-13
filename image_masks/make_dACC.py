"""Using error_association-test_z_FDR_0.01.nii, which was retrieved from 
https://www.neurosynth.org/analyses/terms/error/ on 2023-09-21 (A Neurosynth
automatic metaanalysis done of 464 studies for the term 'error'), create a 
6mm isotropic ROI for the dorsal ACC.
"""


import numpy as np
from nilearn import image

ns_img = ('/oak/stanford/groups/menon/projects/branigan/2023_abcd_glm/data/'
          'brain_masks/error_association-test_z_FDR_0.01.nii')
ns_data = image.get_data(ns_img)
mask = np.zeros_like(ns_data,dtype='bool')
peak = (45,74,55)
assert ns_data[peak] == np.max(ns_data)
for i in range(-3,4):
    for j in range(-3,4):
        for k in range(-3,4):
            mask[(peak[0]+i,peak[1]+j,peak[2]+k)] = 1
image.new_img_like(ns_img,mask).to_filename(
    '/oak/stanford/groups/menon/projects/branigan/2023_abcd_glm/data/'
    'brain_masks/dACC.nii')