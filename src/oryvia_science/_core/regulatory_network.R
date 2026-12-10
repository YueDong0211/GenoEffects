# Graphical horseshoe: the upstream GHS sampler receives an unnormalised scatter
# matrix and the residual contrast dimension, as required by its likelihood.
a<-commandArgs(trailingOnly=TRUE);here<-normalizePath(a[1],winslash='/',mustWork=TRUE)
work<-normalizePath(a[2],winslash='/',mustWork=TRUE)
source(file.path(work,'native_runtime.R'));oryvia_r_paths(here)
for(pkg in c('GHS','posterior','jsonlite'))oryvia_require(pkg)
stopifnot(as.character(packageVersion('GHS'))=='0.1')
req<-jsonlite::read_json(file.path(work,'input.json'),simplifyVector=TRUE)
p<-req$payload;c<-req$config;S<-as.matrix(p$scatter);q<-nrow(S)
edges<-which(lower.tri(S),arr.ind=TRUE);ne<-nrow(edges)
parameters<-c(paste0('rho_',seq_len(ne)),paste0('omega_diag_',seq_len(q)),
              'tau_squared',paste0('local_squared_',seq_len(ne)))
chains<-array(NA_real_,c(c$draws,c$chains,length(parameters)),dimnames=list(NULL,NULL,parameters))
precision_mean<-matrix(0,q,q);raw<-vector('list',c$chains)
for(chain in seq_len(c$chains)){
 set.seed(c$seed+chain-1L)
 fit<-GHS::GHS_est(S,n=p$residual_n,burnin=c$burnin,nmc=c$draws*c$thin)
 ix<-seq.int(c$thin,c$draws*c$thin,by=c$thin)
 omega<-fit[[1]][,,ix,drop=FALSE];raw[[chain]]<-fit
 precision_mean<-precision_mean+apply(omega,c(1,2),mean)/c$chains
 for(j in seq_len(ne)){
  i1<-edges[j,1];i2<-edges[j,2]
  chains[,chain,j]<- -omega[i1,i2,]/sqrt(omega[i1,i1,]*omega[i2,i2,])
 }
 for(j in seq_len(q))chains[,chain,ne+j]<-omega[j,j,]
 chains[,chain,ne+q+1]<-as.numeric(fit[[3]][,ix])
 for(j in seq_len(ne))chains[,chain,ne+q+1+j]<-fit[[2]][j,ix]
}
diagnostics<-as.data.frame(posterior::summarise_draws(posterior::as_draws_array(chains),
 posterior::default_summary_measures(),posterior::default_convergence_measures(),mcse_mean=posterior::mcse_mean))
alpha<-(1-c$credible_mass)/2
rows<-lapply(seq_len(ne),function(j){x<-as.numeric(chains[,,j]);list(i=edges[j,1]-1L,j=edges[j,2]-1L,
 mean=mean(x),sd=sd(x),lower=unname(quantile(x,alpha)),upper=unname(quantile(x,1-alpha)),
 probability_positive=mean(x>0),probability_above_delta=mean(abs(x)>c$effect_delta))})
saveRDS(list(chains=chains,raw_fits=raw,request=req,scatter=S),file.path(work,'network_chains.rds'))
out<-list(native=list(package='GHS',version=as.character(packageVersion('GHS')),R=R.version.string,
 library=getOption('oryvia.private_library')),edges=rows,precision_mean=unname(precision_mean),diagnostics=diagnostics)
jsonlite::write_json(out,file.path(work,'native_result.json'),auto_unbox=TRUE,digits=NA,pretty=TRUE,null='null',na='null')
