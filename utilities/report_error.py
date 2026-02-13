"""Scans the output files in jobs to check for jobs that ran with errors.
Prints the names of the files with errors.
"""


from os import listdir
import re


def natural_sort_key(s):
    return [int(text) if text.isdigit() else text.lower() 
            for text in re.split('([0-9]+)', s)]


where = '/oak/stanford/groups/menon/projects/branigan/2023_abcd_glm/jobs'
for directory in ['preprocess','design','individualstats','groupstats']:
    error = []
    for out in listdir(f'{where}/{directory}'):
        if out[-4:] != '.err':
            continue
        with open(f'{where}/{directory}/{out}') as f:
            lines = f.readlines()
            if lines != []:
                error.append(out)
                # was catching canceled due to time limit
                #for line in lines:
                #    if ('slurmstepd: error: ***' in line 
                #        and 'CANCELLED' in line): break
                #else:
                #    error.append(out)
                
    print(f'{directory}:', sorted(error,key=natural_sort_key))
