% File: sst_jags_and_save.m
function destMatPath = sst_jags_and_save(prep, modelfile, nChains, nSamples, nBurnin, nThin)
% SST_JAGS_AND_SAVE  Use PREP struct to run JAGS (matjagsRAND, parallel=0) and save outputs.

    if nargin < 2 || strlength(string(modelfile))==0, modelfile = "MainModel"; end
    if nargin < 3 || isempty(nChains),  nChains  = 3;     end
    if nargin < 4 || isempty(nSamples), nSamples = 1000;  end
    if nargin < 5 || isempty(nBurnin),  nBurnin  = 1000;  end
    if nargin < 6 || isempty(nThin),    nThin    = 1;     end

    modelfile = string(modelfile);

    % unpack
    subjID = asChar(prep.subjID);
    VT2 = prep.VT; S2 = prep.S;
    if isfield(prep,'lcnt'), VT2.lcnt = prep.lcnt; else, VT2.lcnt = computeLagAfterGo(VT2.stop); end
    if isfield(prep,'monitor'), monitor = prep.monitor; else
        monitor  = {'sd','pp','mu','deltaS','K','alphaS','betaS','deltaG','alphaG','betaG', ...
                    'xMin','sMin','stProc','delta','tauG','tau','pgoProc','pstProc','pones','cvar'};
    end

    % model staging
    modelSrc  = resolveModelFile(modelfile);
    destinationname = sprintf('cog_%s_%s', stripExt(modelSrc.name), subjID);
    workdir = fullfile(pwd, sprintf('tmp_delete_%s_%s', stripExt(modelSrc.name), subjID));
    if ~isfolder(workdir), mkdir(workdir); end
    modelPath = fullfile(workdir, 'model.txt');
    copyfile(modelSrc.full, modelPath, 'f');  % why: JAGS path issues

    % JAGS-friendly tweaks (kept local so PREP stays raw)
    VT2.ID = subjID;
    VT2.maxtime = 1+0.01;
    VT2.goProc(abs(VT2.goProc)>1)=nan;

    S2 = rmfieldIfExists(S2,'iK');
    S2.sd = zeros(180,2);
    S2.stProc(S2.stProc==1.8)=max(1.8,max(VT2.ssdT(:))+S2.isMin+0.1);
    S2.isMin = 0.0001; S2.ixMin = 0.001; S2.sMin = 0.0001; S2.xMin = 0.001;

    init0 = repmat(S2,1,nChains);

    tic;
    [samples, stats] = matjagsRAND( ...
        VT2, ...
        char(modelPath), ...
        init0, ...
        'doparallel', 0, ...
        'nchains', nChains, ...
        'modules' , {'dic','wiener'}, ...
        'nburnin', nBurnin, ...
        'nsamples', nSamples, ...
        'thin', nThin, ...
        'monitorparams', monitor, ...
        'savejagsoutput', 1, ...
        'verbosity', 1, ...
        'cleanup', 0, ...
        'workingdir', workdir);

    % summary payload
    d=VT2; ssd = d.ssdM; rt = abs(d.goProc); tr = d.tr;
    rt(tr==4)=nan;
    lrc = double(d.LR==d.stimLR); lrc(tr==4)=nan;
    datafile.a = struct('ssd',ssd,'lrc',lrc,'rt',rt,'dssd',diff(ssd),'dlrc',lrc(2:end));

    destMatPath = fullfile(pwd, destinationname + ".mat");
    fars.VT = VT2;
    fars.S = S2;
    fars.act = datafile.a;
    fars.nSamples = nSamples;
    fars.nChains = nChains;
    fars.nThin = nThin;
    fars.nBurnin = nBurnin;
    fars.timetaken = toc;
    save(strcat(destMatPath), 'fars','samples','stats','subjID','-v7.3');

    try, rmdir(workdir,'s'); catch, end
end

% ------------- Utilities (self-contained) -------------
function info = resolveModelFile(nameOrPath)
    p = string(nameOrPath);
    if ~endsWith(p,".txt"), ptxt = p + ".txt"; else, ptxt = p; end
    cands = [p, ptxt, fullfile(pwd,p), fullfile(pwd,ptxt)];
    full = "";
    for k=1:numel(cands)
        if isfile(cands(k)), full = which(cands(k)); if ~isempty(full), break; end, end
    end
    if strlength(full)==0, error('SST:ModelNotFound','Cannot find model for "%s".', nameOrPath); end
    [~,fname,fext] = fileparts(full);
    info = struct('full', full, 'name', string([fname fext]));
end
function s = stripExt(name), [~,n,~] = fileparts(char(name)); s = string(n); end
function S = rmfieldIfExists(S,f), if isfield(S,f), S=rmfield(S,f); end, end
function s = asChar(v)
    if isstring(v)||ischar(v), s=char(v);
    elseif iscellstr(v), s=v{1};
    elseif iscell(v)&&~isempty(v)&&ischar(v{1}), s=v{1};
    else, s=char(string(v));
    end
end
function lcnt = computeLagAfterGo(stop)
    [NN,RR] = size(stop); lcnt=zeros(NN,RR);
    for rr=1:RR, cnt=0
        for t=2:NN
            if stop(t-1,rr)==0, cnt=cnt+1; else, cnt=0; end
            lcnt(t,rr)=cnt;
        end
    end
end
