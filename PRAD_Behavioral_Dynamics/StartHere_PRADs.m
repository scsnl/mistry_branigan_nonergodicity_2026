clear;clc;

%This produces 4 .mat files.
% 1. Dynamics_Outputs_*: Contains the variables required for analysis in
    % 'Nonergodicity and Simpson's paradox in neurocognitive dynamics of cognitive control'
% 2. SummaryAll_cog_prad_*: Detailed summaries from JAGS output required for analysis in
    %'Computational Modeling of Proactive, Reactive, and Attentional Dynamics in Cognitive Control'
% 3. cog_prad_*: JAGS output
% 4. prepped_cog_*: Relevant data from raw data file to MATLAB for running JAGS code


%Raw data file
rawdata = 'synthdata';

%Model file
modelname = 'prad';

%------Testing
nSamples = 10;
nBurnIn = 10;
nThin = 1;
checkconvergence = 0;

%------Actual run
% nSamples = 2000;
% nBurnIn = 30000;
% nThin = 10;
% checkconvergence = 1;

%------Run model and save
destMatPath = sst_jags_and_save(sst_prepare_for_jags(rawdata), ...
              modelname, ...
              4, nSamples, nBurnIn, nThin);
[pth, dynamics] = SummarizeResults(destMatPath,chkconv(destMatPath, ...
    (1-checkconvergence).*(1e16)+checkconvergence.*1.1));

save(strcat('Dynamics_Outputs_',rawdata),'dynamics');

disp(dynamics)

