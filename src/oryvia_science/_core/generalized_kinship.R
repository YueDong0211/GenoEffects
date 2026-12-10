# Snapshot worker: native MCMCglmm generalized mixed model, not a GLM surrogate.
a <- commandArgs(trailingOnly=TRUE)
here <- normalizePath(a[1],winslash='/',mustWork=TRUE)
work <- normalizePath(a[2],winslash='/',mustWork=TRUE)
source(file.path(work,'native_runtime.R')); oryvia_r_paths(here)
for(pkg in c('MCMCglmm','jsonlite','posterior')) oryvia_require(pkg)
stopifnot(as.character(packageVersion('MCMCglmm'))=='2.36')
req <- jsonlite::read_json(file.path(work,'input.json'),simplifyVector=TRUE)
p <- req$payload; cfg <- req$config
p$fixed_effect_names <- as.character(unlist(p$fixed_effect_names))
n <- length(p$outcome); q <- length(p$fixed_effect_names)
d <- data.frame(y=as.numeric(p$outcome),kinship_material=factor(p$sample_ids,levels=p$kinship_ids))
if(q) for(j in seq_len(q)) d[[paste0('x',j)]] <- as.numeric(p$fixed_effects[,j])
terms <- 'kinship_material'
if(isTRUE(cfg$repeat_intercept)) {
 d$material <- factor(p$sample_ids,levels=p$kinship_ids); terms <- c(terms,'material')
}
if(!is.null(p$block_ids)) {
 d$block <- factor(p$block_ids); terms <- c(terms,'block')
}
K <- as.matrix(p$kinship)
Kinv <- as(Matrix::forceSymmetric(Matrix::Matrix(solve(K),sparse=TRUE)),'generalMatrix')
dimnames(Kinv) <- list(p$kinship_ids,p$kinship_ids)
fixed <- if(q)stats::reformulate(paste0('x',seq_len(q)),response='y')else stats::as.formula('y~1')
random <- stats::reformulate(terms)
family <- if(cfg$family=='poisson') 'poisson' else 'threshold'
# Threshold outcomes are 1,...,C in the explicitly declared order.
if(cfg$family=='binary') d$y <- d$y+1
G <- lapply(terms,function(term)list(V=matrix(1),nu=cfg$random_prior_df,
                  alpha.mu=0,alpha.V=matrix(cfg$random_prior_scale^2)))
names(G) <- paste0('G',seq_along(G))
R <- if(family=='threshold')list(V=1,fix=1)else list(V=cfg$residual_prior_scale^2,nu=cfg$residual_prior_df)
prior <- list(B=list(mu=rep(0,q+1),V=diag(c(cfg$intercept_prior_sd^2,rep(cfg$fixed_prior_sd^2,q)),nrow=q+1)),G=G,R=R)
fits <- vector('list',cfg$chains); chains <- vector('list',cfg$chains)
warnings <- character()
for(chain in seq_len(cfg$chains)) {
 set.seed(cfg$seed+chain-1L)
 fit <- withCallingHandlers(MCMCglmm::MCMCglmm(fixed=fixed,random=random,family=family,data=d,
      ginverse=list(kinship_material=Kinv),prior=prior,
      nitt=cfg$burnin+cfg$draws*cfg$thin,burnin=cfg$burnin,thin=cfg$thin,
      pr=FALSE,pl=FALSE,verbose=FALSE,DIC=TRUE,singular.ok=FALSE,
      start=list(QUASI=FALSE)),warning=function(w){warnings <<- c(warnings,conditionMessage(w));invokeRestart('muffleWarning')})
 b <- as.matrix(fit$Sol)
 stopifnot(nrow(b)==cfg$draws,ncol(b)==q+1)
 if(q) {
  b[,-1] <- sweep(b[,-1,drop=FALSE],2,as.numeric(p$scales),'/')
  b[,1] <- b[,1]-as.numeric(b[,-1,drop=FALSE]%*%as.numeric(p$means))
 }
 colnames(b) <- paste0('beta:',c('(Intercept)',p$fixed_effect_names))
 v <- as.matrix(fit$VCV)
 keep <- colnames(v)!='units'
 if(family=='poisson') keep[] <- TRUE
 v <- v[,keep,drop=FALSE]
 vn <- c('kinship',if(isTRUE(cfg$repeat_intercept))'material',if(!is.null(p$block_ids))'block',if(family=='poisson')'observation')
 stopifnot(ncol(v)==length(vn)); colnames(v) <- paste0('variance:',vn)
 draws <- cbind(b,v)
 if(cfg$family=='ordinal' && !is.null(fit$CP)) {
  cp <- as.matrix(fit$CP)
  stopifnot(ncol(cp)==length(p$category_order)-2L)
  colnames(cp) <- paste0('cutpoint:',seq.int(2L,length(p$category_order)-1L))
  draws <- cbind(draws,cp)
 }
 fit$oryvia_requested_settings <- cfg; fit$oryvia_observation_ids <- p$observation_ids
 fit$oryvia_material_ids <- p$sample_ids; fit$oryvia_category_order <- p$category_order
 fit$oryvia_effective_kinship <- K
 saveRDS(fit,file.path(work,paste0('chain_',chain,'.rds')))
 chains[[chain]] <- draws
}
arr <- array(NA_real_,dim=c(cfg$draws,cfg$chains,ncol(chains[[1]])),
             dimnames=list(NULL,NULL,colnames(chains[[1]])))
for(i in seq_len(cfg$chains)) arr[,i,] <- chains[[i]]
draws <- posterior::as_draws_array(arr)
ds <- as.data.frame(posterior::summarise_draws(draws,
       posterior::default_summary_measures(),posterior::default_convergence_measures(),mcse_mean=posterior::mcse_mean))
alpha <- (1-cfg$credible_mass)/2
pooled <- do.call(rbind,chains)
summarise <- function(j) {
 v <- pooled[,j]
 list(effect=mean(v),posterior_sd=sd(v),lower=unname(quantile(v,alpha)),upper=unname(quantile(v,1-alpha)),
      probability_positive=mean(v>0),credible_mass=cfg$credible_mass,
      mcse_mean=ds$mcse_mean[match(colnames(pooled)[j],ds$variable)])
}
rows <- lapply(seq_len(q+1),function(j)c(list(term=c('(Intercept)',p$fixed_effect_names)[j],
       scale=if(cfg$family=='poisson')'log_expected_count'else'probit_liability',
       contrast='one original predictor unit, conditional on declared covariates and random effects'),summarise(j)))
vi <- grep('^variance:',colnames(pooled))
variances <- lapply(vi,function(j)c(list(component=sub('^variance:','',colnames(pooled)[j]),scale='latent_variance'),summarise(j)))
ci <- grep('^cutpoint:',colnames(pooled))
cutpoints <- if(cfg$family=='ordinal')c(list(list(threshold=1,lower_category=p$category_order[1],upper_category=p$category_order[2],effect=0,lower=0,upper=0,status='fixed_anchor')),
  lapply(ci,function(j){k<-as.integer(sub('^cutpoint:','',colnames(pooled)[j]));c(list(threshold=k,lower_category=p$category_order[k],upper_category=p$category_order[k+1],status='estimated'),summarise(j))}))else list()
saveRDS(arr,file.path(work,'posterior_draws.rds'))
out <- list(native=list(package='MCMCglmm',version=as.character(packageVersion('MCMCglmm')),
            R=R.version.string,platform=R.version$platform,
            package_path=find.package('MCMCglmm'),isolation='application_library_and_selected_R_base_only',
            family=family,random_formula=paste(deparse(random),collapse=''),
            retained_draws_per_chain=cfg$draws,chains=cfg$chains,warnings=unique(warnings)),
            rows=rows,variance_rows=variances,cutpoint_rows=cutpoints,chain_diagnostics=ds)
jsonlite::write_json(out,file.path(work,'native_result.json'),auto_unbox=TRUE,digits=16,
                     pretty=TRUE,null='null',na='null')
