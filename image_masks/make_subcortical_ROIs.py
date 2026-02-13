"""CIT168toMNI152-2009c_prob.nii contains the 16 ROIs from A high-resolution 
probabilistic in vivo atlas of human subcortical brain nuclei (Pauli et al., 
2018) in standard MNI152 2009c nonlinear asymmetric space (1 mm isotropic 
voxels). This script resamples these ROIs to our MNI space, thresholds the 
probabilistic ROIs at 0.5, and saves them. Then, it writes the names of the 
ROIs and their paths to a txt file. 
"""


from nilearn.image import load_img, get_data, resample_to_img, new_img_like


def main():
    with open('/oak/stanford/groups/menon/projects/branigan/2023_abcd_glm/'
              'data/brain_masks/pauli_2018/labels.txt') as f:
        labels = [l.split()[-1] for l in f.readlines()]

    EPI = load_img('/oak/stanford/groups/menon/toolboxes/spm12/toolbox/'
                   'OldNorm/EPI.nii')
    pauli = load_img('/oak/stanford/groups/menon/projects/branigan/'
                     '2023_abcd_glm/data/brain_masks/pauli_2018/'
                     'CIT168toMNI152-2009c_prob.nii')
    pauli_resampled = resample_to_img(pauli, EPI)
    pauli_resampled_data = get_data(pauli_resampled)
    pauli_resampled_data[pauli_resampled_data > 0.5] = 1
    pauli_resampled_data[pauli_resampled_data <= 0.5] = 0
    pauli_resampled_data = pauli_resampled_data.astype(bool)

    save_to = ('/oak/stanford/groups/menon/projects/branigan/2023_abcd_glm/'
               'data/brain_masks/pauli_2018')
    for label_idx, label in enumerate(labels):
        (new_img_like(pauli_resampled, pauli_resampled_data[:,:,:,label_idx])
        .to_filename(f'{save_to}/{label}.nii'))
        
    with open(f'{save_to}/ROIs_fullpaths.txt','w') as f:
        f.writelines([f'{label} {save_to}/{label}.nii\n' for label in labels])


if __name__ == '__main__':
    main()