# Retain posterior's ordinary summaries and convergence diagnostics when adding
# mean Monte Carlo error. Bulk ESS is not the effective size for the mean.
oryvia_draw_diagnostics<-function(x) {
 posterior::summarise_draws(posterior::as_draws_array(x),
  posterior::default_summary_measures(),posterior::default_convergence_measures(),
  mcse_mean=posterior::mcse_mean)
}
a<-commandArgs(trailingOnly=TRUE)
here<-normalizePath(a[1],winslash='/',mustWork=TRUE)
work<-normalizePath(a[2],winslash='/',mustWork=TRUE)
runtime_snapshot<-file.path(work,'native_runtime.R')
source(if(file.exists(runtime_snapshot))runtime_snapshot else file.path(here,'r_runtime.R'));oryvia_r_paths(here);oryvia_require('jsonlite')
req<-jsonlite::read_json(file.path(work,'input.json'),simplifyVector=TRUE)
p<-req$payload;c<-req$config
if(req$method=='bayesian_sparse') {
 oryvia_require('susieR');stopifnot(as.character(packageVersion('susieR'))=='0.14.2')
 X<-as.matrix(p$X);y<-as.numeric(p$y)
 set.seed(c$seed)
 # Python supplies an orthonormal residual contrast basis. No extra intercept
 # or recentering is allowed after that n-rank(C) dimensional transformation.
 # susieR 0.14.2 uses var(y), even with intercept=FALSE. That centered
 # variance changes under rotation of residual contrasts. Define the slot
 # scale by their invariant residual mean square instead.
 energy<-sum(y^2)/length(y);vy<-stats::var(y)
 if(!is.finite(energy)||energy<=0)stop('Residual contrast energy is not positive and finite')
 if(!is.finite(vy)||vy<=energy*.Machine$double.eps*64) {
  v<-y;v[1]<-v[1]+ifelse(v[1]>=0,1,-1)*sqrt(sum(y^2))
  v<-v/sqrt(sum(v^2));X<-X-2*v%*%crossprod(v,X);y<-as.numeric(y-2*v*sum(v*y));vy<-stats::var(y)
 }
 initial_scale<-c$scaled_prior_variance*energy/vy
 fit<-susieR::susie(X,y,L=c$L,intercept=FALSE,standardize=FALSE,
  scaled_prior_variance=initial_scale,
  estimate_prior_variance=c$estimate_prior_variance,
  estimate_residual_variance=c$estimate_residual_variance,
  residual_variance=c$residual_variance,
  coverage=c$credible_mass,min_abs_corr=0,
  max_iter=c$max_iter,tol=c$tol,refine=c$refine,verbose=FALSE)
 # Pearson correlation of the contrast rows is not invariant to the choice
 # of Q2: the columns need not have zero mean in that basis. Use the exact
 # likelihood Gram cosines, and never allocate a p-by-p matrix.
 rawsets<-susieR::susie_get_cs(fit,coverage=c$credible_mass)
 cs<-rawsets$cs;sets<-list();excluded<-list();purity_work<-0
 norms<-sqrt(colSums(X^2))
 if(length(cs)) for(i in seq_along(cs)) {
  ix<-as.integer(cs[[i]]);count<-length(ix);minimum<-1;limited<-FALSE;failed<-FALSE
  # A single pair below threshold disproves purity; broad weak-signal sets
  # usually fail in the first small block. Only a passing set needs all pairs.
  if(count>1L) for(ai in seq.int(1L,count,by=32L)) {
   ia<-ix[ai:min(count,ai+31L)]
   for(bi in seq.int(ai,count,by=128L)) {
    ib<-ix[bi:min(count,bi+127L)]
    need<-as.double(nrow(X))*length(ia)*length(ib)
    if(purity_work+need>4e8) {limited<-TRUE;break}
    purity_work<-purity_work+need
    similarity<-abs(crossprod(X[,ia,drop=FALSE],X[,ib,drop=FALSE])/outer(norms[ia],norms[ib]))
    minimum<-min(minimum,similarity)
    if(minimum+1e-12<c$min_abs_corr) {failed<-TRUE;break}
   }
   if(limited||failed)break
  }
  if(failed) {
   excluded[[length(excluded)+1L]]<-list(id=names(cs)[i],group_n=count,coverage=unname(rawsets$coverage[i]),reason='below_minimum_gls_absolute_correlation',minimum_abs_correlation_upper_bound=max(0,min(1,minimum)))
   next
  }
  if(limited) {
   excluded[[length(excluded)+1L]]<-list(id=names(cs)[i],group_n=count,coverage=unname(rawsets$coverage[i]),reason='purity_computation_budget',minimum_abs_correlation_upper_bound=max(0,min(1,minimum)))
   next
  }
  sets[[length(sets)+1L]]<-list(id=names(cs)[i],indices=ix-1L,coverage=unname(rawsets$coverage[i]),min_abs_corr=max(0,min(1,minimum)))
 }
 native_meta<-list(package='susieR',version=as.character(packageVersion('susieR')),R=R.version.string,prior_scale='residual_mean_square',credible_set_filter='exact_cosine_in_gls_residual_contrasts')
 fit$oryvia_gls_credible_sets<-sets;fit$oryvia_gls_credible_set_exclusions<-excluded
 fit$oryvia_native<-native_meta;fit$oryvia_requested_settings<-c
 out<-list(native=native_meta,
  mean=as.numeric(colSums(fit$alpha*fit$mu)),pip=as.numeric(fit$pip),alpha=unname(fit$alpha),
  conditional_mean=unname(fit$mu),conditional_second_moment=unname(fit$mu2),
  prior_variance=as.numeric(fit$V),residual_variance=fit$sigma2,elbo=as.numeric(fit$elbo),
  converged=isTRUE(fit$converged),iterations=fit$niter,credible_sets=sets,credible_set_exclusions=excluded)
 saveRDS(fit,file.path(work,'fit.rds'))
} else if(req$method=='bayesian_causal_forest') {
 oryvia_require('bcf');oryvia_require('posterior');stopifnot(as.character(packageVersion('bcf'))=='2.0.2')
 y<-as.numeric(p$outcome);z<-as.numeric(p$exposure);X<-as.matrix(p$covariates)
 fit<-bcf::bcf(y,z,X,X,as.numeric(p$propensity),nburn=c$burnin,nsim=c$draws,
  n_chains=c$chains,n_threads=1,random_seed=c$seed,ntree_control=c$trees_control,
  ntree_moderate=c$trees_effect,no_output=TRUE,save_tree_directory=NULL,
  include_pi='control',verbose=FALSE,update_interval=max(c$burnin,c$draws))
 # Retain draw-by-draw standardization; averaging marginal intervals is invalid.
 target<-if(c$estimand=='ATT')which(z==1) else seq_along(z)
 overall<-rowMeans(fit$tau[,target,drop=FALSE]);q<-(1-c$credible_mass)/2
 summarise<-function(x)list(mean=mean(x),sd=sd(x),lower=unname(quantile(x,q)),upper=unname(quantile(x,1-q)),prob_positive=mean(x>0))
 chains<-array(NA_real_,dim=c(c$draws,c$chains,2),dimnames=list(NULL,NULL,c('effect','sigma')))
 for(i in seq_len(c$chains)) {
  chains[,i,1]<-rowMeans(fit$raw_chains[[i]]$tau[,target,drop=FALSE])
  chains[,i,2]<-fit$raw_chains[[i]]$sigma
 }
 ds<-oryvia_draw_diagnostics(chains)
 # Assess individual contrasts too; a stable average can hide poorly mixed
 # heterogeneous effects. Process one variable at a time to bound memory.
 individual<-lapply(seq_along(y),function(j) {
  x<-array(NA_real_,dim=c(c$draws,c$chains,1),dimnames=list(NULL,NULL,paste0('CATE_',j)))
  for(i in seq_len(c$chains))x[,i,1]<-fit$raw_chains[[i]]$tau[,j]
  as.data.frame(oryvia_draw_diagnostics(x))
 })
 all_ds<-rbind(as.data.frame(ds),do.call(rbind,individual))
 fit$oryvia_sample_ids<-p$sample_ids;fit$oryvia_requested_settings<-c
 out<-list(native=list(package='bcf',version=as.character(packageVersion('bcf')),R=R.version.string),summary=summarise(overall),
  rows=lapply(seq_along(y),function(i)c(list(sample_id=p$sample_ids[i],exposure=z[i],propensity=p$propensity[i]),summarise(fit$tau[,i]))),
  chain_diagnostics=all_ds,draws_per_chain=c$draws,chains=c$chains)
 saveRDS(fit,file.path(work,'fit.rds'))
} else stop('Unsupported native Bayesian method')
jsonlite::write_json(out,file.path(work,'native_result.json'),auto_unbox=TRUE,digits=16,pretty=TRUE,null='null',na='null')
