#!/usr/bin/env Rscript
# Native mashr fitting for new, identified effect/SE matrices.
options(warn=1, digits=17)
a <- commandArgs(trailingOnly=TRUE)
stopifnot(length(a)==3)
here <- normalizePath(a[1],winslash='/',mustWork=TRUE)
work <- normalizePath(a[2],winslash='/',mustWork=TRUE)
source(file.path(here,'r_runtime.R'));oryvia_r_paths(here)
oryvia_require('mashr');oryvia_require('jsonlite')
suppressPackageStartupMessages(library(mashr))
suppressPackageStartupMessages(library(jsonlite))
cfg <- fromJSON(a[3]); def <- function(k,v) if(is.null(cfg[[k]]))v else cfg[[k]]
set.seed(as.integer(def('seed',1)))
readmat <- function(fn) { x<-read.delim(file.path(work,fn),check.names=FALSE,row.names=1);as.matrix(x) }
B<-readmat('input_beta.tsv'); S<-readmat('input_se.tsv')
stopifnot(identical(dimnames(B),dimnames(S)),ncol(B)>=2,nrow(B)>ncol(B))
complete<-rowSums(!is.finite(B)|!is.finite(S)|S<=0)==0
if(sum(complete)<=ncol(B))stop('Need more complete Pattern rows than traits to learn multivariate error structure.')
exportfit<-function(fit,V,name) {
 g<-fit$fitted_g
 mats<-unlist(lapply(g$grid^2,function(v)lapply(g$Ulist,function(u)u*v)),recursive=FALSE)
 if(isTRUE(g$usepointmass))mats<-c(list(matrix(0,ncol(B),ncol(B))),mats)
 stopifnot(length(mats)==length(g$pi));keep<-which(g$pi>0)
 ans<-list(model=name,alpha=0,traits=colnames(B),weights=g$pi[keep],covariances=unname(mats[keep]),
  training_ids=rownames(B)[complete],reference_mean=get_pm(fit),reference_sd=get_psd(fit),reference_lfsr=get_lfsr(fit),
  loglik=get_loglik(fit),prior_components_total=length(g$pi),prior_components_positive=length(keep))
 if(length(dim(V))==3) {
  ans$V_by_effect<-lapply(seq_len(nrow(B)),function(j)unname(V[,,j]))
  ans$V_pattern_ids<-rownames(B);ans$V_layout<-'N_by_R_by_R'
 } else ans$V<-V
 write_json(ans,file.path(work,paste0(name,'_fit.json')),digits=17,auto_unbox=TRUE,pretty=FALSE)
 saveRDS(list(fit=fit,V=V,B=B,S=S,complete=complete),file.path(work,paste0(name,'_fit.rds')))
}
if(!is.null(cfg$effect_error_correlation_file)) {
 if(!identical(cfg$effect_error_correlation_file,'input_effect_error_correlation.json'))stop('Invalid effect-correlation input filename')
 ec<-fromJSON(file.path(work,cfg$effect_error_correlation_file),simplifyVector=FALSE)
 stopifnot(identical(unlist(ec$pattern_ids),rownames(B)),identical(unlist(ec$trait_ids),colnames(B)),
           identical(ec$matrix_type,'correlation'),identical(ec$effect_coordinate,'raw_association_beta'),
           isTRUE(ec$same_effect_definition_confirmed),length(ec$correlations)==nrow(B))
 V<-array(0,c(ncol(B),ncol(B),nrow(B)))
 for(j in seq_len(nrow(B))) {
  v<-do.call(rbind,lapply(ec$correlations[[j]],unlist))
  stopifnot(identical(dim(v),c(ncol(B),ncol(B))),all(is.finite(v)),
            max(abs(v-t(v)))<=64*.Machine$double.eps*ncol(B),
            max(abs(diag(v)-1))<=64*.Machine$double.eps*ncol(B))
  v<-(v+t(v))*.5;chol(v);V[,,j]<-v
 }
 d<-mash_set_data(B[complete,,drop=FALSE],S[complete,,drop=FALSE],V=V[,,complete,drop=FALSE],alpha=0)
 # mashr 0.2.79 explicitly does not support effect-specific V in Rcpp.
 # The R implementation supports the array in likelihood and posterior steps.
 U<-cov_canonical(d)
 fit<-mash(d,Ulist=U,outputlevel=2,verbose=FALSE,algorithm.version='R',pi_thresh=0)
 exportfit(fit,V,'SUPPLIED_V')
 write_json(list(status='NATIVE_MASH_FIT_COMPLETE',package=as.character(packageVersion('mashr')),R=R.version.string,
  models=list('SUPPLIED_V'),alpha=0,seed=as.integer(def('seed',1)),rows=nrow(B),traits=ncol(B),complete_rows=sum(complete),
  covariance_mode='supplied_effect_specific_measurement_error_correlation',algorithm_version='R',
  covariance_learning=list(canonical=TRUE,pca_n=0,ed=FALSE,
   scope='First supplied-V route uses native canonical prior shapes; mixture weights and scale grid are learned. No SIMPLE, EM, PCA or ED error/prior-shape learning is run.'),
  em_diagnostics=list(termination='not_run_supplied_effect_error_correlation',converged=NULL),
  prior='mashr nullbiased default',mixture_optimizer_status='native returned fit; convergence flag not exposed',
  likelihood='Gaussian fixed supplied V_j and estimated SE_j; df=Inf; finite-df scale uncertainty not integrated',
  correlation_source=ec$source,correlation_estimation_method=ec$estimation_method,
  declaration_verification='user_declared_not_independently_verified',
  reference_scope='Prior learned from complete effects; incomplete rows recovered from their observed-trait marginal likelihood.',
  sources=c('https://stephenslab.github.io/mashr/reference/mash_set_data.html','https://github.com/stephenslab/mashr/blob/master/R/mash.R')),
  file.path(work,'native_receipt.json'),digits=17,auto_unbox=TRUE,pretty=TRUE)
 cat('NATIVE_MASH_COMPLETE\n');quit(save='no',status=0)
}
d<-mash_set_data(B[complete,,drop=FALSE],S[complete,,drop=FALSE],alpha=0)
Vsimple<-estimate_null_correlation_simple(d,z_thresh=def('z_threshold',2))
if(min(eigen(Vsimple,symmetric=TRUE,only.values=TRUE)$values)<=0)stop('Weak-signal error correlation is singular; provide a less redundant trait matrix.')
d.simple<-mash_update_data(d,V=Vsimple)
U<-cov_canonical(d.simple)
one<-mash_1by1(d.simple)
strong<-get_significant_results(one,def('learning_lfsr',0.05))
# mashr::cov_pca accepts 2 <= npc <= number of traits. A full two-trait
# basis is permitted; limiting it to R-1 formerly disabled every two-trait ED fit.
pca_n<-max(0,min(def('pc_max',5),ncol(B),length(strong)-1))
cov_notes<-list(canonical=TRUE,strong_n=length(strong),strong_ids=rownames(B)[complete][strong],pca_n=0,ed=FALSE,
                requested_pcs=pca_n,status=if(pca_n==0)'no_data_driven_shape_requested_or_estimable' else 'pending')
if(pca_n>=1) {
  extra<-tryCatch({
    if(pca_n==1) {
      # Rank-one counterpart of cov_pca. ED uses these strong rows only.
      x<-d.simple$Bhat[strong,,drop=FALSE]
      principal<-svd(x,nu=0,nv=1)
      shape<-tcrossprod(principal$v[,1])*(principal$d[1]/sqrt(nrow(x)))^2
      dimnames(shape)<-list(colnames(B),colnames(B))
      up<-list(PC1=shape)
    } else up<-cov_pca(d.simple,pca_n,subset=strong)
    cov_ed(d.simple,up,subset=strong)
  },error=function(e)e)
  if(inherits(extra,'error')) {
    cov_notes$ed_message<-conditionMessage(extra)
    cov_notes$status<-'data_driven_shape_fit_failed'
  } else {
    U<-c(U,extra);cov_notes$pca_n<-pca_n;cov_notes$ed<-TRUE
    cov_notes$status<-'data_driven_shapes_fitted'
  }
}
fit.simple<-mash(d.simple,Ulist=U,outputlevel=2,verbose=FALSE)
em<-mash_estimate_corr_em(d,Ulist=U,init=Vsimple,max_iter=def('em_max_iter',30),tol=def('em_tol',1),details=TRUE,track_fit=TRUE)
em_before<-vapply(em$trace,function(x)get_loglik(x$mash.model),numeric(1))
em_final<-get_loglik(em$mash.model)
em_gain<-if(length(em_before))em_final-tail(em_before,1) else NA_real_
em_termination<-if(is.finite(em_gain)&&em_gain>1e-10&&em_gain<=def('em_tol',1))'likelihood_tolerance_reached' else if(length(em_before)>=def('em_max_iter',30)&&em_gain>def('em_tol',1))'iteration_limit_reached' else 'objective_guard_or_zero_gain_stop'
em_converged<-if(em_termination=='likelihood_tolerance_reached')TRUE else if(em_termination=='iteration_limit_reached')FALSE else NA
em_diagnostics<-list(termination=em_termination,converged=em_converged,attempted_iterations=length(em_before),reported_niter=em$niter,
 loglik_before_updates=em_before,returned_loglik=em_final,last_accepted_gain=em_gain,
 note='mashr stops before a likelihood decrease; its return does not distinguish that stop from an exactly zero accepted update. Such stops are recorded without asserting convergence.')
fit.em<-mash(mash_update_data(d,V=em$V),Ulist=U,outputlevel=2,verbose=FALSE)
exportfit(fit.simple,Vsimple,'SIMPLE');exportfit(fit.em,em$V,'EM')
write_json(list(status='NATIVE_MASH_FIT_COMPLETE',package=as.character(packageVersion('mashr')),R=R.version.string,
  alpha=0,seed=as.integer(def('seed',1)),seed_role='computational reproducibility only; not a biological threshold',rows=nrow(B),traits=ncol(B),complete_rows=sum(complete),covariance_learning=cov_notes,
  z_threshold=def('z_threshold',2),learning_lfsr=def('learning_lfsr',.05),pc_max=def('pc_max',5),
  em_max_iter=def('em_max_iter',30),em_tol=def('em_tol',1),em_diagnostics=em_diagnostics,
  mixture_optimizer_status='native mashr returned fitted mixture; optimizer convergence flag is not exposed by mashr fit object',
  prior='mashr nullbiased default',
  reference_scope='Prior learned from all complete rows; incomplete rows use their observed-trait marginal likelihood.',
  sources=c('https://stephenslab.github.io/mashr/articles/intro_correlations.html','https://stephenslab.github.io/mashr/articles/intro_mash_dd.html')),
  file.path(work,'native_receipt.json'),digits=17,auto_unbox=TRUE,pretty=TRUE)
cat('NATIVE_MASH_COMPLETE\n')
