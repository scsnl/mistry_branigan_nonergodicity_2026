function [outSummaryPath, odyn] = SummarizeResults(destMatPath, sc)

    S0 = load(destMatPath);
    try
        VT = S0.fars.VT;
    catch
        VT = S0.VT;
    end

    samples = S0.samples;
    nC = numel(sc);
    nS = S0.fars.nSamples;

    % ---- Header fields (keep only info derivable or neutral wrt 'stats') ----
    datafil = struct();
    datafil.ID  = S0.subjID;
    datafil.fars  = S0.fars;
    datafil.sc = sc;  % record which chains were used

    % =======================================================
    % Parameter means (recomputed from SAMPLES over sc & all samples)
    %   scalar over (chain,sample): pp, mu, deltaS, alphaS, deltaG, betaG, xMin, sMin, cvar
    %   vector over 3rd dim: alphaG (.., .., 2), K (.., .., 5)
    % =======================================================
    pars = struct();
    pars.pp      = mean(samples.pp(sc,:),      'all','omitnan');
    pars.mu      = mean(samples.mu(sc,:),      'all','omitnan');
    pars.deltaS  = mean(samples.deltaS(sc,:),  'all','omitnan');
    pars.alphaS  = mean(samples.alphaS(sc,:),  'all','omitnan');
    pars.deltaG  = mean(samples.deltaG(sc,:),  'all','omitnan');
    pars.betaG   = mean(samples.betaG(sc,:),   'all','omitnan');
    pars.xMin    = mean(samples.xMin(sc,:),    'all','omitnan');
    pars.sMin    = mean(samples.sMin(sc,:),    'all','omitnan');
    pars.cvar    = mean(samples.cvar(sc,:),    'all','omitnan');


    % Utility: mean over chains & samples, preserve 3rd-dim variables
    avgCS = @(A, sc) reshape( ...
        squeeze(mean(mean(A(sc,:,:), 1, 'omitnan'), 2, 'omitnan')), ...
        1, []);  % -> 1 x nVars
    
    % alphaG: [chains x samples x 2] -> 1x2 (vars kept separate)
    if isfield(samples,'alphaG') && ndims(samples.alphaG) >= 3
        pars.alphaG = avgCS(samples.alphaG, sc);  % [1x2]
    else
        pars.alphaG = [];
    end
    
    % K: [chains x samples x 5] -> 1x5 (vars kept separate)
    if isfield(samples,'K') && ndims(samples.K) >= 3
        pars.K = avgCS(samples.K, sc);            % [1x5]
    else
        pars.K = [];
    end

    datafil.pars = pars;

    % =========================
    % Observed (actual) metrics
    % =========================
    d   = VT;
    ssd = d.ssdM;
    stop= d.stop;
    goProc = d.goProc;
    tr  = d.tr;

    go   = ~isnan(goProc);
    lrc  = double(sign(goProc)==d.stimLR); lrc(go==0)=nan;
    rt   = abs(goProc); rt(tr==4)=nan;

    adata = nan(1,29);
    adata(1)  = mean(1-go(stop(:)==1));        % corrstoprate
    adata(2)  = mean(go(stop(:)==0));          % corrGOrate
    adata(9)  = nanmean(rt(:));                % meanRT
    adata(10) = nanmedian(rt(:));              % medianRT
    adata(11) = nanmean(rt(stop(:)==0));       % meanRT_corrgo
    adata(12) = nanmedian(rt(stop(:)==0));     % medianRT_corrgo
    adata(13) = nanmean(rt(stop(:)==1));       % meanRT_incorrgo
    adata(14) = nanmedian(rt(stop(:)==1));     % medianRT_incorrgo
    adata(15) = nanmean(rt(lrc(:)==1));        % meanRT_corrlr
    adata(16) = nanmedian(rt(lrc(:)==1));      % medianRT_corrlr
    adata(17) = nanmean(rt(lrc(:)==0));        % meanRT_incorrlr
    adata(18) = nanmedian(rt(lrc(:)==0));      % medianRT_incorrlr
    adata(19) = nanmean(rt((stop(:)==0)&(lrc(:)==1)));
    adata(20) = nanmedian(rt((stop(:)==0)&(lrc(:)==1)));
    adata(21) = nanmean(rt((stop(:)==0)&(lrc(:)==0)));
    adata(22) = nanmedian(rt((stop(:)==0)&(lrc(:)==0)));
    adata(23) = nanmean(rt((stop(:)==1)&(lrc(:)==1)));
    adata(24) = nanmedian(rt((stop(:)==1)&(lrc(:)==1)));
    adata(25) = nanmean(rt((stop(:)==1)&(lrc(:)==0)));
    adata(26) = nanmedian(rt((stop(:)==1)&(lrc(:)==0)));
    adata(27) = nanmean(lrc(:));               % LR acc overall
    adata(28) = nanmean(lrc(stop(:)==0));      % LR acc corrgo
    adata(29) = nanmean(lrc(stop(:)==1));      % LR acc incorrstop
    datafil.act_vdata = adata;

    % ==========================================
    % Posterior trialwise metrics across chain subset sc
    % ==========================================
    vdata     = nan(nC*nS,35);
    godata    = nan(nC*nS,180,2);
    godata2   = nan(nC*nS,180,2);
    godata3   = nan(nC*nS,180,2);
    lrcpdata  = nan(nC*nS,180,2);
    lrcpdata2 = nan(nC*nS,180,2);
    lrcpdata3 = nan(nC*nS,180,2);
    rtpdata   = nan(nC*nS,180,2);
    rtpdata2  = nan(nC*nS,180,2);
    rtpdata3  = nan(nC*nS,180,2);

    for cc=1:nC
        for ss=1:nS
            pgoProc = squeeze(samples.pgoProc(sc(cc),ss,:,:)); % [180x2]
            stProc  = squeeze(samples.stProc(sc(cc),ss,:,:));  % [180x2]

            % std across trials
            vdata((cc-1)*nS+ss,30) = nanstd(stProc(:));
            % mean sd
            sd  = squeeze(samples.sd(sc(cc),ss,:,:));
            vdata((cc-1)*nS+ss,31) = nanmean(sd(:));
            % mean diffSD
            vdata((cc-1)*nS+ss,32) = mean(mean(abs(diff(round(sd))), 'omitnan'), 'omitnan');
            % mean betaS
            betaS  = squeeze(samples.betaS(sc(cc),ss,:,:));
            vdata((cc-1)*nS+ss,33) = nanmean(betaS(:));
            % stProc censored >1
            nstProc = stProc; nstProc(nstProc>1)=nan;
            vdata((cc-1)*nS+ss,34) = nanmean(nstProc(:));
            vdata((cc-1)*nS+ss,35) = nanstd (nstProc(:));

            lrcp = double(sign(pgoProc)==d.stimLR);
            rtp  = abs(pgoProc);
            rts  = stProc;

            pgo  = rtp < min(rts,1);
            pgo2 = rtp < min(rts,d.maxtime);
            pgo3 = ones(180,2); pgo3(d.stop==1) = rtp(d.stop==1) < rts(d.stop==1);

            rtp2=rtp; lrcp2=lrcp; rtp3=rtp; lrcp3=lrcp;
            rtp (pgo ==0)=nan; lrcp (pgo ==0)=nan;
            rtp2(pgo2==0)=nan; lrcp2(pgo2==0)=nan;
            rtp3(pgo3==0)=nan; lrcp3(pgo3==0)=nan;

            idx = (cc-1)*nS+ss;
            godata (idx,:,:)   = pgo;    godata2(idx,:,:)   = pgo2;  godata3(idx,:,:)   = pgo3;
            lrcpdata (idx,:,:) = lrcp;   lrcpdata2(idx,:,:) = lrcp2; lrcpdata3(idx,:,:) = lrcp3;
            rtpdata (idx,:,:)  = rtp;    rtpdata2(idx,:,:)  = rtp2;  rtpdata3(idx,:,:)  = rtp3;

            rts(stop==0)=nan;
            vdata(idx,1)  = mean(1-pgo(stop(:)==1));    % corrstoprate
            vdata(idx,2)  = mean(pgo(stop(:)==0));      % corrGOrate
            vdata(idx,3)  = nanmean(rts(:));
            vdata(idx,4)  = nanmedian(rts(:));
            vdata(idx,5)  = nanmean(rts(pgo(:)==0));
            vdata(idx,6)  = nanmedian(rts(pgo(:)==0));
            vdata(idx,7)  = nanmean(rts(pgo(:)==1));
            vdata(idx,8)  = nanmedian(rts(pgo(:)==1));
            vdata(idx,9)  = nanmean(rtp(:));
            vdata(idx,10) = nanmedian(rtp(:));
            vdata(idx,11) = nanmean(rtp(stop(:)==0));
            vdata(idx,12) = nanmedian(rtp(stop(:)==0));
            vdata(idx,13) = nanmean(rtp(stop(:)==1));
            vdata(idx,14) = nanmedian(rtp(stop(:)==1));
            vdata(idx,15) = nanmean(rtp(lrcp(:)==1));
            vdata(idx,16) = nanmedian(rtp(lrcp(:)==1));
            vdata(idx,17) = nanmean(rtp(lrcp(:)==0));
            vdata(idx,18) = nanmedian(rtp(lrcp(:)==0));
            vdata(idx,19) = nanmean(rtp((stop(:)==0) & (lrcp(:)==1)));
            vdata(idx,20) = nanmedian(rtp((stop(:)==0) & (lrcp(:)==1)));
            vdata(idx,21) = nanmean(rtp((stop(:)==0) & (lrcp(:)==0)));
            vdata(idx,22) = nanmedian(rtp((stop(:)==0) & (lrcp(:)==0)));
            vdata(idx,23) = nanmean(rtp((stop(:)==1) & (lrcp(:)==1)));
            vdata(idx,24) = nanmedian(rtp((stop(:)==1) & (lrcp(:)==1)));
            vdata(idx,25) = nanmean(rtp((stop(:)==1) & (lrcp(:)==0)));
            vdata(idx,26) = nanmedian(rtp((stop(:)==1) & (lrcp(:)==0)));
            vdata(idx,27) = nanmean(lrcp(:));
            vdata(idx,28) = nanmean(lrcp(stop(:)==0));
            vdata(idx,29) = nanmean(lrcp(stop(:)==1));
        end
    end


    % lrcp / pgo / rtp (means & quantiles across sc×samples)
    datafil.plrcp.mean  = squeeze(nanmean(lrcpdata,1));
    datafil.plrcp2.mean = squeeze(nanmean(lrcpdata2,1));
    datafil.plrcp3.mean = squeeze(nanmean(lrcpdata3,1));

    datafil.pgo.mean  = squeeze(nanmean(godata,1));
    datafil.pgo2.mean = squeeze(nanmean(godata2,1));
    datafil.pgo3.mean = squeeze(nanmean(godata3,1));

    datafil.prtp  = quant_and_moments(rtpdata);
    datafil.prtp2 = quant_and_moments(rtpdata2);
    datafil.prtp3 = quant_and_moments(rtpdata3);

    % ==========================
    % stProc / SSRT (over sc)
    % ==========================
    tmp = samples.stProc(sc,:,:,:);                     % [sc x S x 180 x 2]
    tmp = tmp(:,:,VT.stop==1);                          % [sc x S x Nstop]
    datafil.stProc.p0   = squeeze(nanmean(tmp<0,2));
    datafil.stProc.p1   = squeeze(nanmean(tmp>1,2));
    datafil.stProc.p7   = squeeze(nanmean(tmp>0.7,2));

    tmp2 = tmp; tmp2(tmp2<0)=nan;
    datafil.stProc.min  = squeeze(nanmin(tmp2,[],2));
    datafil.stProc.q1   = squeeze(quantile(tmp2,0.025,2));
    datafil.stProc.q2   = squeeze(quantile(tmp2,0.10 ,2));
    datafil.stProc.q3   = squeeze(quantile(tmp2,0.50 ,2));
    datafil.stProc.q4   = squeeze(quantile(tmp2,0.90 ,2));
    datafil.stProc.q5   = squeeze(quantile(tmp2,0.975,2));
    datafil.stProc.mean = squeeze(nanmean(tmp2,2));
    datafil.stProc.std  = squeeze(nanstd (tmp2,[],2));

    ssdStop = VT.ssdT(VT.stop==1); ssdStop = ssdStop(:);
    ssdn(1,1,1:numel(ssdStop)) = ssdStop; %#ok<NASGU,AGROW>
    ssds = repmat(ssdn,size(tmp,1),size(tmp,2),1);
    ntmp = sign(tmp).*(abs(tmp)-ssds);

    datafil.ssrt.p0   = squeeze(nanmean(ntmp<0,2));
    datafil.ssrt.p1   = squeeze(nanmean(ntmp>1,2));
    datafil.ssrt.p7   = squeeze(nanmean(ntmp>0.7,2));

    nt = ntmp; nt(nt<0)=nan;
    datafil.ssrt.min  = squeeze(nanmin(nt,[],2));
    datafil.ssrt.q1   = squeeze(quantile(nt,0.025,2));
    datafil.ssrt.q2   = squeeze(quantile(nt,0.10 ,2));
    datafil.ssrt.q3   = squeeze(quantile(nt,0.50 ,2));
    datafil.ssrt.q4   = squeeze(quantile(nt,0.90 ,2));
    datafil.ssrt.q5   = squeeze(quantile(nt,0.975,2));
    datafil.ssrt.mean = squeeze(nanmean(nt,2));
    datafil.ssrt.std  = squeeze(nanstd (nt,[],2));

    nt1 = nt; nt1(nt1>1)=nan;
    datafil.ssrt1.min  = squeeze(nanmin(nt1,[],2));
    datafil.ssrt1.q1   = squeeze(quantile(nt1,0.025,2));
    datafil.ssrt1.q2   = squeeze(quantile(nt1,0.10 ,2));
    datafil.ssrt1.q3   = squeeze(quantile(nt1,0.50 ,2));
    datafil.ssrt1.q4   = squeeze(quantile(nt1,0.90 ,2));
    datafil.ssrt1.q5   = squeeze(quantile(nt1,0.975,2));
    datafil.ssrt1.mean = squeeze(nanmean(nt1,2));
    datafil.ssrt1.std  = squeeze(nanstd (nt1,[],2));

    nt2 = sign(tmp).*(abs(tmp)-ssds);
    nt2(tmp<0)=nan;  % explicit trigger fails removed
    nt2(tmp>1)=nan;  % (SSD+SSRT)>1 removed
    datafil.ssrt2.min  = squeeze(nanmin(nt2,[],2));
    datafil.ssrt2.q1   = squeeze(quantile(nt2,0.025,2));
    datafil.ssrt2.q2   = squeeze(quantile(nt2,0.10 ,2));
    datafil.ssrt2.q3   = squeeze(quantile(nt2,0.50 ,2));
    datafil.ssrt2.q4   = squeeze(quantile(nt2,0.90 ,2));
    datafil.ssrt2.q5   = squeeze(quantile(nt2,0.975,2));
    datafil.ssrt2.mean = squeeze(nanmean(nt2,2));
    datafil.ssrt2.std  = squeeze(nanstd (nt2,[],2));

    % ==========================
    % Params over sc (chain subset)
    % ==========================
    tmpSD = samples.sd(sc,:,:,:);
    datafil.sd.mean = squeeze(nanmean(tmpSD,2));
    datafil.sd.std  = squeeze(nanstd (tmpSD,[],2));

    tmpSwitch = squeeze(abs(diff(tmpSD,[],3)));
    datafil.sdadiff.mean = squeeze(nanmean(tmpSwitch,2));
    datafil.sdadiff.std  = squeeze(nanstd (tmpSwitch,[],2));

    tmpB = samples.betaS(sc,:,:,:);
    datafil.betaS.q1   = squeeze(quantile(tmpB,0.025,2));
    datafil.betaS.q2   = squeeze(quantile(tmpB,0.10 ,2));
    datafil.betaS.q3   = squeeze(quantile(tmpB,0.50 ,2));
    datafil.betaS.q4   = squeeze(quantile(tmpB,0.90 ,2));
    datafil.betaS.q5   = squeeze(quantile(tmpB,0.975,2));
    datafil.betaS.mean = squeeze(nanmean(tmpB,2));
    datafil.betaS.std  = squeeze(nanstd (tmpB,[],2));

    tmpTG = samples.tauG(sc,:,:,:);
    datafil.tauG.q1   = squeeze(quantile(tmpTG,0.025,2));
    datafil.tauG.q2   = squeeze(quantile(tmpTG,0.10 ,2));
    datafil.tauG.q3   = squeeze(quantile(tmpTG,0.50 ,2));
    datafil.tauG.q4   = squeeze(quantile(tmpTG,0.90 ,2));
    datafil.tauG.q5   = squeeze(quantile(tmpTG,0.975,2));
    datafil.tauG.mean = squeeze(nanmean(tmpTG,2));
    datafil.tauG.std  = squeeze(nanstd (tmpTG,[],2));

    tmpT = samples.tau(sc,:,:,:);
    datafil.tau.q1   = squeeze(quantile(tmpT,0.025,2));
    datafil.tau.q2   = squeeze(quantile(tmpT,0.10 ,2));
    datafil.tau.q3   = squeeze(quantile(tmpT,0.50 ,2));
    datafil.tau.q4   = squeeze(quantile(tmpT,0.90 ,2));
    datafil.tau.q5   = squeeze(quantile(tmpT,0.975,2));
    datafil.tau.mean = squeeze(nanmean(tmpT,2));
    datafil.tau.std  = squeeze(nanstd (tmpT,[],2));

    absdelta = abs(samples.delta(sc,:,:,:));
    datafil.absdelta.q1   = squeeze(quantile(absdelta,0.025,2));
    datafil.absdelta.q2   = squeeze(quantile(absdelta,0.10 ,2));
    datafil.absdelta.q3   = squeeze(quantile(absdelta,0.50 ,2));
    datafil.absdelta.q4   = squeeze(quantile(absdelta,0.90 ,2));
    datafil.absdelta.q5   = squeeze(quantile(absdelta,0.975,2));
    datafil.absdelta.mean = squeeze(nanmean(absdelta,2));
    datafil.absdelta.std  = squeeze(nanstd (absdelta,[],2));

    absRT = abs(samples.pgoProc(sc,:,:,:));
    datafil.absRT.q1   = squeeze(quantile(absRT,0.025,2));
    datafil.absRT.q2   = squeeze(quantile(absRT,0.10 ,2));
    datafil.absRT.q3   = squeeze(quantile(absRT,0.50 ,2));
    datafil.absRT.q4   = squeeze(quantile(absRT,0.90 ,2));
    datafil.absRT.q5   = squeeze(quantile(absRT,0.975,2));
    datafil.absRT.mean = squeeze(nanmean(absRT,2));
    datafil.absRT.std  = squeeze(nanstd (absRT,[],2));

    absRT1 = abs(samples.pgoProc(sc,:,:,:)); absRT1(absRT1>1)=nan;
    datafil.absRT1.q1   = squeeze(quantile(absRT1,0.025,2));
    datafil.absRT1.q2   = squeeze(quantile(absRT1,0.10 ,2));
    datafil.absRT1.q3   = squeeze(quantile(absRT1,0.50 ,2));
    datafil.absRT1.q4   = squeeze(quantile(absRT1,0.90 ,2));
    datafil.absRT1.q5   = squeeze(quantile(absRT1,0.975,2));
    datafil.absRT1.mean = squeeze(nanmean(absRT1,2));
    datafil.absRT1.std  = squeeze(nanstd (absRT1,[],2));



    ntW.sd(:,:) = mean(datafil.sd.mean(sc,:,:));
    ntW.sd_round(:,:) = mean(round(datafil.sd.mean(sc,:,:)));
    ntW.sdadiff(:,:)  = mean(datafil.sdadiff.mean(sc,:,:));
    ntW.betaS(:,:) = mean(datafil.betaS.mean(sc,:,:));
    ntW.tauG(:,:) = mean(datafil.tauG.mean(sc,:,:));
    ntW.tau(:,:) = mean(datafil.tau.mean(sc,:,:));

    ntW.plrcp(:,:) = datafil.plrcp.mean;
    ntW.plrcp2(:,:) = datafil.plrcp2.mean;
    ntW.plrcp3(:,:) = datafil.plrcp3.mean;
    ntW.pgo(:,:) = datafil.pgo.mean;
    ntW.pgo2(:,:) = datafil.pgo2.mean;
    ntW.pgo3(:,:) = datafil.pgo3.mean;

    ntW.prtp(:,:) = datafil.prtp.mean;
    ntW.prtp2(:,:) = datafil.prtp2.mean;
    ntW.prtp3(:,:) = datafil.prtp3.mean;
    
    ntW.prtp_median(:,:) = datafil.prtp.q3;
    ntW.prtp2_median(:,:) = datafil.prtp2.q3;
    ntW.prtp3_median(:,:) = datafil.prtp3.q3;

    stW.stProc_mean(1:60) = nanmean(datafil.stProc.mean(sc,:));
    stW.stProc_p0(1:60) = nanmean(datafil.stProc.p0(sc,:));
    stW.stProc_p1(1:60) = nanmean(datafil.stProc.p1(sc,:));
    stW.stProc_p7(1:60) = nanmean(datafil.stProc.p7(sc,:));
    stW.stProc_median(1:60) = nanmean(datafil.stProc.q3(sc,:));
   
    stW.ssrt_mean(1:60) = nanmean(datafil.ssrt.mean(sc,:));
    stW.ssrt_p0(1:60) = nanmean(datafil.ssrt.p0(sc,:));
    stW.ssrt_p1(1:60) = nanmean(datafil.ssrt.p1(sc,:));
    stW.ssrt_p7(1:60) = nanmean(datafil.ssrt.p7(sc,:));
    stW.ssrt_median(1:60) = nanmean(datafil.ssrt.q3(sc,:));
    
    stW.ssrt1_mean(1:60) = nanmean(datafil.ssrt1.mean(sc,:));
    stW.ssrt1_median(1:60) = nanmean(datafil.ssrt1.q3(sc,:));
    stW.ssrt2_mean(1:60) = nanmean(datafil.ssrt2.mean(sc,:));
    stW.ssrt2_median(1:60) = nanmean(datafil.ssrt2.q3(sc,:));
 
    stW.ssrt_q1(1:60) = nanmean(datafil.ssrt.q1(sc,:));
    stW.ssrt_q2(1:60) = nanmean(datafil.ssrt.q2(sc,:));
    stW.ssrt_q4(1:60) = nanmean(datafil.ssrt.q4(sc,:));
    stW.ssrt_q5(1:60) = nanmean(datafil.ssrt.q5(sc,:));

    stW.ssrt1_q1(1:60) = nanmean(datafil.ssrt1.q1(sc,:));
    stW.ssrt1_q2(1:60) = nanmean(datafil.ssrt1.q2(sc,:));
    stW.ssrt1_q4(1:60) = nanmean(datafil.ssrt1.q4(sc,:));
    stW.ssrt1_q5(1:60) = nanmean(datafil.ssrt1.q5(sc,:));
    
    stW.ssrt2_q1(1:60) = nanmean(datafil.ssrt2.q1(sc,:));
    stW.ssrt2_q2(1:60) = nanmean(datafil.ssrt2.q2(sc,:));
    stW.ssrt2_q4(1:60) = nanmean(datafil.ssrt2.q4(sc,:));
    stW.ssrt2_q5(1:60) = nanmean(datafil.ssrt2.q5(sc,:));
    
    ntW.absdelta(:,:) = nanmean(datafil.absdelta.mean(sc,:,:));
    ntW.absRT(:,:) = nanmean(datafil.absRT.mean(sc,:,:));
    ntW.absRT1(:,:) = nanmean(datafil.absRT1.mean(sc,:,:));
    ntW.absRT_median(:,:) = nanmean(datafil.absRT.q3(sc,:,:));
    ntW.absRT1_median(:,:) = nanmean(datafil.absRT1.q3(sc,:,:));
    
    datafil.rt1E=nanmean(VT.RT(VT.RT(:)>1));
    datafil.rt1cens=sum(abs(VT.RT(:))>1);
    datafil.rt1cens12=sum(abs(VT.RT(:))>1.2);
    datafil.rt1cens15=sum(abs(VT.RT(:))>1.5);
    
    ntW.stop(:,:) =VT.stop;
    ntW.ssd(:,:) =VT.ssdM;
    ntW.ssd(VT.stop==0)=nan;    
    ntW.lcnt(:,:) =VT.lcnt;
    ntW.dur(:,:) =VT.dur;
    ntW.tr(:,:) =VT.tr;
    ntW.meanSSD(:,:) =VT.meanSSD;
    ntW.gsErr(:,:) =VT.GSerr;
    ntW.lrErr(1:180,1:2)=nan;
    ntW.lrErr(VT.tr<3) =VT.LRerr(VT.tr<3);
    ntW.lrErr(VT.tr>=3) = nan;
    ntW.RT(:,:) = abs(VT.goProc);
    ntW.RT2(:,:) = abs(VT.RT);
    
    dyn.ssd = ntW.ssd;
    dyn.RT = ntW.RT;
    dyn.RT2 = ntW.RT2;
    dyn.stop = ntW.stop;
    dyn.lcnt = ntW.lcnt;
    dyn.sd = ntW.sd;
    dyn.sd_round = ntW.sd_round;
    dyn.betaS = ntW.betaS;
    dyn.tauG = ntW.tauG;
    
    dyn.ssrt_median = nan(180,2);
    dyn.ssrt_median(find(dyn.stop(:,1)==1),1)=stW.ssrt_median(1:30);
    dyn.ssrt_median(find(dyn.stop(:,2)==1),2)=stW.ssrt_median(31:60);
    
    dyn.ssrt_mean = nan(180,2);
    dyn.ssrt_mean(find(dyn.stop(:,1)==1),1)=stW.ssrt_mean(1:30);
    dyn.ssrt_mean(find(dyn.stop(:,2)==1),2)=stW.ssrt_mean(31:60);

    datafil.ntW=ntW;
    datafil.stW=stW;
    datafil.dyn=dyn;
    
    odyn.RT = dyn.RT;
    odyn.stoptrials = dyn.stop;
    odyn.probability_proactive = dyn.sd;
    odyn.delay_tracking = dyn.tauG;
    odyn.proactive_delay = dyn.tauG.*round(odyn.probability_proactive);
    odyn.SSRT = dyn.ssrt_median;
    odyn.SSD = dyn.ssd;
    odyn.theta1 = datafil.pars.K(4);
    odyn.gamma1 = datafil.pars.K(3);

    
    % ---- Save ----
    [folder, base, ~] = fileparts(destMatPath);
    outSummaryPath = fullfile(folder, strcat('SummaryAll_',base,'.mat'));
    save(outSummaryPath,'datafil','-v7.3');
end

% ============ Utilities (self-contained) ============
function out = quant_and_moments(arr)
% arr: [K x 180 x 2]; returns quantiles + mean/std over dim1 (K = sc×samples)
    out.q1   = squeeze(quantile(arr,0.025,1));
    out.q2   = squeeze(quantile(arr,0.10 ,1));
    out.q3   = squeeze(quantile(arr,0.50 ,1));
    out.q4   = squeeze(quantile(arr,0.90 ,1));
    out.q5   = squeeze(quantile(arr,0.975,1));
    out.mean = squeeze(nanmean(arr,1));
    out.std  = squeeze(nanstd (arr,[],1));
end
