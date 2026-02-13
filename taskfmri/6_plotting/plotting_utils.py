"""Utilities used for plotting."""


# Order of Shirer networks:
SHIRER_ORDER = ['AntSalience','PostSalience','lFPN','rFPN','DMN','RSC/PHG',
    'Precuneus','Visuospatial','Language','VisualAssoc','Visual','Auditory',
    'Sensorimotor','BasalGanglia']

# Mapping from network names used in code to network names used in plots:
MAPPING = {
        # Yeo-17
        'SalVentAttn-1':'SalVAttn-1',
        'SalVentAttn-2':'SalVAttn-2',
        # Shirer networks
        'anterior_Salience':'AntSalience',
        'post_Salience':'PostSalience',
        'LECN':'lFPN',
        'RECN':'rFPN',
        'dorsal_DMN':'DMN',
        'ventral_DMN':'RSC/PHG',
        'high_Visual':'VisualAssoc',
        'prim_Visual':'Visual',
        'Basal_Ganglia':'BasalGanglia',
    }

def final_roi_names(roi_names):
    return [MAPPING[roi] if roi in MAPPING else roi for roi in roi_names]