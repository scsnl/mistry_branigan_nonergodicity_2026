function [sc] = chkconv(filname,rthresh)

load(filname);

for nsc=1:11
    if nsc==1
    sc = [1 2 3 4];
    elseif nsc==2
    sc = [1 2 3];
    elseif nsc==3
    sc = [1 2 4];
    elseif nsc==4
    sc = [1 3 4];
    elseif nsc==5
    sc = [2 3 4];
    elseif nsc==6
    sc = [1 2];
    elseif nsc==7
    sc = [1 3];
    elseif nsc==8
    sc = [1 4];
    elseif nsc==9
    sc = [2 3];
    elseif nsc==10
    sc = [2 4];
    elseif nsc==11
    sc = [3 4];
    end
    x = squeeze(samples.pp(sc,:)); 
    scrh(1,nsc) =  callrhat(x);
    x = squeeze(samples.mu(sc,:));     
    scrh(2,nsc) =  callrhat(x);
    x = squeeze(samples.deltaS(sc,:));     
    scrh(3,nsc) =  callrhat(x);
    x = squeeze(samples.alphaS(sc,:));     
    scrh(4,nsc) =  callrhat(x);
    x = squeeze(samples.deltaG(sc,:));     
    scrh(5,nsc) =  callrhat(x);
    x = squeeze(samples.alphaG(sc,:,1));     
    scrh(6,nsc) =  callrhat(x);
    x = squeeze(samples.alphaG(sc,:,2));     
    scrh(7,nsc) =  callrhat(x);
    x = squeeze(samples.betaG(sc,:));     
    scrh(8,nsc) =  callrhat(x);
    x = squeeze(samples.sMin(sc,:));     
    scrh(9,nsc) =  callrhat(x);
    x = squeeze(samples.xMin(sc,:));     
    scrh(10,nsc) =  callrhat(x);
    x = squeeze(samples.cvar(sc,:));     
    scrh(11,nsc) =  callrhat(x);
    x = squeeze(samples.K(sc,:,1));     
    scrh(12,nsc) =  callrhat(x);
    x = squeeze(samples.K(sc,:,2));     
    scrh(13,nsc) =  callrhat(x);
    x = squeeze(samples.K(sc,:,3));     
    scrh(14,nsc) =  callrhat(x);
    x = squeeze(samples.K(sc,:,4));     
    scrh(15,nsc) =  callrhat(x);
    x = squeeze(samples.K(sc,:,5)); 
    scrh(16,nsc) =  callrhat(x);
    x = squeeze(samples.deviance(sc,:)); 
    scrh(17,nsc) =  callrhat(x);
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

dtmp = scrh; 
atmp = all(dtmp<=rthresh);
mtmp = mean(dtmp);
if atmp(1)==1
nsc=1;
elseif any(atmp(2:5)==1)
g=2:5;  
aatmp=atmp(g);
mmtmp=mtmp(g);
mmmtmp=mmtmp(aatmp==1);      
f2=find(mmmtmp==min(mmmtmp));
f1=find(aatmp==1);
nsc=g(f1(f2));
elseif any(atmp(6:11)==1)
g=6:11;  
aatmp=atmp(g);
mmtmp=mtmp(g);
mmmtmp=mmtmp(aatmp==1);      
f2=find(mmmtmp==min(mmmtmp));
f1=find(aatmp==1);
nsc=g(f1(f2));
else
nsc=nan;
end

if ~isnan(nsc)
    nscRhat = scrh(:,nsc);
    if nsc==1
    sc = [1 2 3 4];
    elseif nsc==2
    sc = [1 2 3];
    elseif nsc==3
    sc = [1 2 4];
    elseif nsc==4
    sc = [1 3 4];
    elseif nsc==5
    sc = [2 3 4];
    elseif nsc==6
    sc = [1 2];
    elseif nsc==7
    sc = [1 3];
    elseif nsc==8
    sc = [1 4];
    elseif nsc==9
    sc = [2 3];
    elseif nsc==10
    sc = [2 4];
    elseif nsc==11
    sc = [3 4];
    end
else
    nscRhat=scrh;
    sc = [];
end

end

function [ccr1] = callrhat(xx)
for i=1:size(xx,3)
x = squeeze(xx(:,:,i));
N = size(x,2);
M = size(x,1);
y = x(:);
muX = mean(x,2);
sdX = std(x,[],2);
muY = mean(y);
B1 = (N/(M-1)).*sum((muX-muY).^2);
B2 = (N/M-1) * sum((muX - repmat(muY, [M,1])).^2);
varPerChain = var(x, 0, 2);
W = (1/M) * sum(varPerChain);
vhat1 = ((N-1)/N) * W + (1/N) * B1;
vhat2 = ((N-1)/N) * W + (1/N) * B2;
Rhat1(i) = sqrt(vhat1./(W+eps));
Rhat2(i) = sqrt(vhat2./(W+eps));
end 
ccr1=Rhat1;
end

