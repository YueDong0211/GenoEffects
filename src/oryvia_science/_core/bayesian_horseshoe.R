# Native horseshoe 0.2.0; all retained coefficient draws are unscaled before QA.
a <- commandArgs(trailingOnly=TRUE)
here <- normalizePath(a[1],winslash='/',mustWork=TRUE)
work <- normalizePath(a[2],winslash='/',mustWork=TRUE)
source(file.path(work,'native_runtime.R')); oryvia_r_paths(here)
for(pkg in c('horseshoe','posterior','jsonlite')) oryvia_require(pkg)
stopifnot(as.character(packageVersion('horseshoe'))=='0.2.0')
req <- jsonlite::read_json(file.path(work,'input.json'),simplifyVector=TRUE)
p <- req$payload; cfg <- req$config
X <- as.matrix(p$X); y <- as.numeric(p$y); scales <- as.numeric(p$scales)
stopifnot(ncol(X)>=2L,cfg$burnin%%cfg$thin==0)
chains <- vector('list',cfg$chains)
for(chain in seq_len(cfg$chains)) {
 set.seed(cfg$seed+chain-1L)
 fit <- horseshoe::horseshoe(y,X,method.tau=cfg$tau_prior,tau=cfg$tau,
           method.sigma=cfg$sigma_prior,Sigma2=cfg$sigma2,
           burn=cfg$burnin,nmc=cfg$draws*cfg$thin,thin=cfg$thin,alpha=1-cfg$credible_mass)
 stopifnot(identical(dim(fit$BetaSamples),c(ncol(X),as.integer(cfg$draws))))
 b <- sweep(t(fit$BetaSamples),2,scales,'/')
 colnames(b) <- paste0('beta:',p$marker_ids)
 draws <- cbind(b,tau=as.numeric(fit$TauSamples),sigma2=as.numeric(fit$Sigma2Samples))
 if(any(!is.finite(draws)))stop('Native horseshoe produced nonfinite draws')
 fit$oryvia_requested_settings <- cfg; fit$oryvia_scales <- scales
 fit$oryvia_marker_ids <- p$marker_ids
 saveRDS(fit,file.path(work,paste0('chain_',chain,'.rds')))
 chains[[chain]] <- draws
}
arr <- array(NA_real_,dim=c(cfg$draws,cfg$chains,ncol(chains[[1]])),
             dimnames=list(NULL,NULL,colnames(chains[[1]])))
for(chain in seq_len(cfg$chains))arr[,chain,] <- chains[[chain]]
diagnose <- c(rep(TRUE,ncol(X)),cfg$tau_prior!='fixed',cfg$sigma_prior!='fixed')
ds <- as.data.frame(posterior::summarise_draws(posterior::as_draws_array(arr[,,diagnose,drop=FALSE]),
           posterior::default_summary_measures(),posterior::default_convergence_measures(),mcse_mean=posterior::mcse_mean))
pooled <- do.call(rbind,chains); alpha <- (1-cfg$credible_mass)/2
summarise <- function(j) {
 v <- pooled[,j]
 list(effect=mean(v),median=median(v),posterior_sd=sd(v),
      lower=unname(quantile(v,alpha)),upper=unname(quantile(v,1-alpha)),
      probability_positive=mean(v>0),local_false_sign_rate=min(mean(v<=0),mean(v>=0)),
      credible_mass=cfg$credible_mass,
      mcse_mean=if(diagnose[j])ds$mcse_mean[match(colnames(pooled)[j],ds$variable)]else NULL)
}
rows <- lapply(seq_len(ncol(X)),function(j)c(list(marker_id=p$marker_ids[j]),summarise(j)))
hyper <- lapply(seq.int(ncol(X)+1L,ncol(X)+2L),function(j)c(list(parameter=colnames(pooled)[j],
          fixed=!diagnose[j],scale=if(colnames(pooled)[j]=='tau')'global_standardized_scale'else'phenotype_variance'),summarise(j)))
saveRDS(arr,file.path(work,'posterior_draws.rds'))
out <- list(native=list(package='horseshoe',version=as.character(packageVersion('horseshoe')),
            R=R.version.string,platform=R.version$platform,package_path=find.package('horseshoe'),
            isolation='application_library_and_selected_R_base_only',
            algorithm=if(ncol(X)>nrow(X))'Bhattacharya2016'else'Rue2001',
            residual_dimension=nrow(X),candidate_n=ncol(X),chains=cfg$chains,
            retained_draws_per_chain=cfg$draws),rows=rows,hyperparameter_rows=hyper,chain_diagnostics=ds)
jsonlite::write_json(out,file.path(work,'native_result.json'),auto_unbox=TRUE,digits=16,
                     pretty=TRUE,null='null',na='null')
