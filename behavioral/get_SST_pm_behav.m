% Save important behavioral data from all extracted behavioral data for SST
% baseline year.

clear; 
data = load('/oak/stanford/groups/menon/projects/percym/2020_ABCD_SST/data/ABCD_SST_n9556_AUg2021.mat');
for i = 1:length(data.ABCD_SST)
    extract{i, 1} = data.ABCD_SST{i}.data.ID;
    extract{i, 2} = data.ABCD_SST{i}.data.stop;
    extract{i, 3} = data.ABCD_SST{i}.data.LR;
    extract{i, 4} = data.ABCD_SST{i}.data.stimLR;
    extract{i, 5} = data.ABCD_SST{i}.data.ssdM;
    extract{i, 6} = data.ABCD_SST{i}.data.RT;
end
save('/oak/stanford/groups/menon/projects/branigan/2023_abcd_glm/data/behavior/SST_pm_behav.mat', 'extract')