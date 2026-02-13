% Save cognitive model parameters in a normal .mat file that can be read using
% scipy.

clear; 
data = load('/oak/stanford/groups/menon/projects/percym/2020_ABCD_SST/results/dynamic2023z9413.mat');
save('/oak/stanford/groups/menon/projects/branigan/2022_abcd_glm/data/behavior/SST_pm_cog.mat', 'data');