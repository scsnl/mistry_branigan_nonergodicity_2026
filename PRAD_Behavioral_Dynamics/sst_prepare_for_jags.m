function prep = sst_prepare_for_jags(csvFile)

    x = readtable(csvFile);
    req = ["subject","eventname","task","site","date", ...
           "sst_run","sst_primaryresp","sst_stimfile","sst_expcon", ...
           "sst_primaryrt","sst_ssd_dur","sst_choiceacc","sst_inhibitacc"];
    miss = setdiff(req, string(x.Properties.VariableNames));
    if ~isempty(miss), error('SST:MissingColumns','Missing: %s', strjoin(miss,', ')); end

    validateattributes(x.sst_run,{'numeric'},{'>=',1,'<=',2});
    x.sst_choiceacc  = double(x.sst_choiceacc);
    x.sst_inhibitacc = double(x.sst_inhibitacc);

    D = struct();
    D.subj   = uniqueOne(x.subject);
    D.event  = unique(x.eventname);
    D.task   = unique(x.task);
    D.site   = unique(x.site);
    D.date   = unique(x.date);
    D.source = string(csvFile);

    for rr=1:2
        rws = x.sst_run==rr;  if ~any(rws), error('SST:MissingRun','No rows for run %d',rr); end
        D.zresp{:,rr}  = x.sst_primaryresp(rws);
        D.zstim{:,rr}  = x.sst_stimfile(rws);
        D.zttype{:,rr} = x.sst_expcon(rws);
        D.rt(:,rr)     = col(x.sst_primaryrt(rws));      % ms
        D.ssd(:,rr)    = col(x.sst_ssd_dur(rws));        % ms
        D.chcacc(:,rr) = col(x.sst_choiceacc(rws));
        D.inhacc(:,rr) = col(x.sst_inhibitacc(rws));

        n = numel(D.zresp{:,rr});
        D.resp(:,rr) = -999*ones(n,1);
        D.resp(strcmp(D.zresp{:,rr},'left_arrow'),rr)=1;
        D.resp(strcmp(D.zresp{:,rr},'right_arrow'),rr)=2;
        D.resp(strcmp(D.zresp{:,rr},''),rr)=NaN;

        D.stim(:,rr) = -999*ones(n,1);
        D.stim(strcmp(D.zstim{:,rr},'images/Left_Arrow.bmp'),rr)=1;
        D.stim(strcmp(D.zstim{:,rr},'images/Right_Arrow.bmp'),rr)=2;

        D.ttype(:,rr)= -999*ones(n,1);
        D.ttype(strcmp(D.zttype{:,rr},'VariableStopTrial'),rr)=1;
        D.ttype(strcmp(D.zttype{:,rr},'GoTrial'),rr)=0;

        tmp1 = D.inhacc(D.ttype(:,rr)==1,rr);
        tmp2 = 1 - D.inhacc(D.ttype(:,rr)==1,rr);
        D.checks1(:,rr) = [ ...
            mean((D.resp(~isnan(D.resp(:,rr)),rr)==D.stim(~isnan(D.resp(:,rr)),rr))==D.chcacc(~isnan(D.resp(:,rr)),rr))
            mean(isnan(D.chcacc(isnan(D.resp(:,rr)),rr)))
            1-mean(isnan(D.ttype(:,rr)))
            1-mean(isnan(D.stim(:,rr)))
            mean(~isnan(D.ssd(D.ttype(:,rr)==1,rr)))
            mean(isnan(D.ssd(D.ttype(:,rr)==0,rr)))
            mean(isnan(D.inhacc(D.ttype(:,rr)==0,rr)))
            mean(1-isnan(D.inhacc(D.ttype(:,rr)==1,rr)))
            mean((D.inhacc(D.ttype(:,rr)==1,rr))==isnan(D.resp(D.ttype(:,rr)==1,rr)))
            mean(isnan(D.rt(:,rr))==isnan(D.resp(:,rr)))
            sum(D.stim(:,rr)==1)==90
            sum(D.stim(:,rr)==2)==90
            sum(D.ttype(:,rr)==0)==150
            sum(D.ttype(:,rr)==1)==30
            meanSafe(tmp1(1:min(29,numel(tmp1)))==(sign(diff(D.ssd(D.ttype(:,rr)==1,rr)))==1))
            meanSafe(tmp2(1:min(29,numel(tmp2)))==(sign(diff(D.ssd(D.ttype(:,rr)==1,rr)))==-1))
            mean(D.ssd(D.ttype(:,rr)==1,rr)>0)
        ]';
    end

    % ---- Interpret -> VT/S ----
    VT = struct(); S = struct();
    VT.UIDindex = 1; VT.ID = D.subj; VT.NN = 180;
    VT.RT   = D.rt/1000;             % s
    VT.stop = D.ttype;
    VT.maxtime = max(D.rt,[],'all','omitnan')/1000;

    VT.tr=nan(VT.NN,2); VT.gsAcc=nan(VT.NN,2); VT.goProc=nan(VT.NN,2);
    VT.LR=nan(VT.NN,2); VT.ssdT=nan(VT.NN,2); VT.meanSSD=nan(VT.NN,2);
    VT.ssdmarks=ones(VT.NN,2);
    VT.cumS=nan(VT.NN,2); VT.cumG=nan(VT.NN,2);
    VT.cumSS=zeros(VT.NN,2); VT.cumGS=zeros(VT.NN,2);
    VT.cumSG=zeros(VT.NN,2); VT.cumGG=zeros(VT.NN,2);
    S.stProc=nan(VT.NN,2); S.goProc=nan(VT.NN,2);

    VT.ssdT = D.ssd/1000;
    VT.LR   = (D.resp==1).*1 + (D.resp==2).*(-1);
    VT.LR(isnan(D.resp))=nan;
    VT.stimLR = (D.stim==1).*1 + (D.stim==2).*(-1);
    VT.goProc = VT.RT.*VT.LR;

    VT.gsAcc(VT.stop==1) = D.inhacc(VT.stop==1);
    VT.gsAcc(VT.stop==0) = ~isnan(D.rt(VT.stop==0));

    VT.tr(VT.stop==0 & VT.gsAcc==1)=1;
    VT.tr(VT.stop==1 & VT.gsAcc==0)=2;
    VT.tr(VT.stop==0 & VT.gsAcc==0)=3;
    VT.tr(VT.stop==1 & VT.gsAcc==1)=4;

    VT.meanSSD = cumsum(VT.ssdT,'omitnan')./cumsum(~isnan(VT.ssdT),'omitnan');
    VT.meanSSD(isnan(VT.meanSSD))=0;

    VT.cumS = cumsum(zeroNaN(VT.stop));
    VT.cumG = cumsum(zeroNaN(1-VT.stop));

    for rr=1:2
        for tt=2:VT.NN
            if VT.stop(tt-1,rr)==1
                if VT.stop(tt,rr)==1, VT.cumSS(tt,rr)=VT.cumSS(tt-1,rr)+1; else, VT.cumGS(tt,rr)=VT.cumGS(tt-1,rr)+1; end
                VT.cumSG(tt,rr)=VT.cumSG(tt-1,rr); VT.cumGG(tt,rr)=VT.cumGG(tt-1,rr);
            else
                if VT.stop(tt,rr)==1, VT.cumSG(tt,rr)=VT.cumSG(tt-1,rr)+1; else, VT.cumGG(tt,rr)=VT.cumGG(tt-1,rr)+1; end
                VT.cumSS(tt,rr)=VT.cumSS(tt-1,rr); VT.cumGS(tt,rr)=VT.cumGS(tt-1,rr);
            end
        end
    end

    VT.ossdT=VT.ssdT;
    VT.ssdmarks(isnan(VT.ssdT))=0;
    VT.ssdT(isnan(VT.ssdT))=max(VT.maxtime)+0.1;
    VT.ssdM=VT.ssdT.*VT.ssdmarks;
    VT.ominT = min(abs(VT.goProc),[],1,'omitnan');

    golow = 0.05; VT.golowcensored = mean(abs(VT.goProc)<golow,'omitnan');
    VT.goProc(abs(VT.goProc)<golow)=nan;

    VT.realmaxtime = max(abs(VT.RT),[],1,'omitnan');
    S.stProc(VT.tr==2) = abs(VT.goProc(VT.tr==2)) + unifrndLike(VT.ssdT(VT.tr==2),VT.ssdT(VT.tr==2)+0.2);
    S.stProc(VT.tr==4) = unifrndLike(VT.ssdT(VT.tr==4)+0.1,VT.ssdT(VT.tr==4)+0.5);
    S.goProc(VT.tr==3) = max(VT.maxtime)+0.11;
    S.goProc(VT.tr==4) = S.stProc(VT.tr==4) + 0.3;

    VT.ones = ones(VT.NN,2);
    S.tauG  = 0.01.*VT.ones;
    S.ptauG = S.tauG;

    VT.minT = min(abs(VT.goProc(:)),[],'omitnan');
    S.xMin  = unifrndLike(0.01, min(0.5,VT.minT));

    VT.maxtime = max(VT.maxtime(:));
    VT.checks  = D.checks1;

    subjID = asChar(VT.ID); VT.ID=[];
    VT.tcumS  = tdiff(VT.cumS);
    VT.tcumG  = tdiff(VT.cumG);
    VT.tcumSS = tdiff(VT.cumSS);
    VT.tcumSG = tdiff(VT.cumSG);
    VT.tcumGS = tdiff(VT.cumGS);
    VT.tcumGG = tdiff(VT.cumGG);
    VT.LRerr = 1 - (VT.LR==VT.stimLR);
    VT.GSerr = 1 - VT.gsAcc;
    VT.dur   = min(1,VT.RT).*(VT.stop==0) + min(VT.ssdT,VT.RT).*(VT.stop==1);

    for runx=1:2
        df1 = VT.tr(:,runx)==1 & isnan(VT.goProc(:,runx)) & ~isnan(VT.RT(:,runx));
        S.goProc(df1,runx) = (VT.minT+0.01).*VT.LR(df1,runx);
        df3 = VT.tr(:,runx)==3 & isnan(VT.goProc(:,runx)) & ~isnan(VT.RT(:,runx));
        S.goProc(df3,runx) = (VT.minT+0.01).*VT.LR(df3,runx);
    end
    if isfield(S,'tauG'),  S=rmfield(S,'tauG');  end
    if isfield(S,'ptauG'), S=rmfield(S,'ptauG'); end
    S.ixMin=S.xMin; S=rmfield(S,'xMin');
    S.iK=[1 1 1 1 12 0.05 0.0001 0.0001 0.0001 0.0001];
    S.stProc(isnan(S.stProc))=1.8;
    S.isMin=max(0.0001,S.ixMin-0.01);

    % ---- Fields explicitly required by JAGS stage ----
    monitor = {'sd','pp','mu','deltaS','K','alphaS','betaS','deltaG','alphaG','betaG', ...
               'xMin','sMin','stProc','delta','tauG','tau','pgoProc','pstProc','pones','cvar'};
    lcnt = computeLagAfterGo(VT.stop);

    prep = struct('subjID', subjID, 'VT', VT, 'S', S, 'monitor', {monitor}, 'lcnt', lcnt);

    destinationname = sprintf('cog_%s_%s', stripExt(csvFile));
    save(strcat('prepped_',destinationname,'.mat'),"prep",'-v7.3');
end

% ------------- Utilities (self-contained) -------------
function y = tdiff(C), y=NaN(size(C)); y(1,:)=C(1,:); if size(C,1)>1, y(2:end,:)=diff(C,1,1); end, end
function y = zeroNaN(x), y=x; y(isnan(y))=0; end
function v = col(v), v = v(:); end
function r = unifrndLike(a,b), r = a + (b-a).*rand(size(a)); end
function m = meanSafe(x), if isempty(x), m=NaN; else, m=mean(x(:),'omitnan'); end, end
function s = stripExt(name), [~,n,~] = fileparts(char(name)); s = string(n); end
function u = uniqueOne(v)
    uvals = unique(v);
    if numel(uvals)~=1, error('SST:SubjectAmbiguous','Found %d unique subjects.',numel(uvals)); end
    u = uvals(1);
end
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
