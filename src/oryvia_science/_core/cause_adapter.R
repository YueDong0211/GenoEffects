#!/usr/bin/env Rscript
# ORYVIA orchestration; CAUSE is loaded as a separate GPL-licensed dependency.
a <- commandArgs(trailingOnly=TRUE)
stopifnot(length(a)==2)
here <- normalizePath(a[1],winslash='/',mustWork=TRUE)
dest <- normalizePath(a[2],winslash='/',mustWork=TRUE)
source(file.path(here,'r_runtime.R'))
oryvia_r_paths(here)
oryvia_require('cause'); oryvia_require('jsonlite')
if(packageVersion('cause')!=package_version('1.2.0.0335'))stop('The pinned CAUSE version is required')
if(packageVersion('loo')!=package_version('2.4.1'))stop('CAUSE requires the verified loo 2.4.1 comparison interface')
cfg <- jsonlite::read_json(file.path(dest,'cause_config.json'),simplifyVector=TRUE)
set.seed(cfg$seed)
X <- cause::new_cause_data(read.delim(file.path(dest,'cause_harmonized.tsv'),check.names=FALSE))
parameter_variants <- readLines(file.path(dest,'parameter_variants.txt'),warn=FALSE)
fit_variants <- readLines(file.path(dest,'fit_variants.txt'),warn=FALSE)
warnings <- character()
result <- withCallingHandlers({
  params <- cause::est_cause_params(X,parameter_variants)
  if(!isTRUE(params$converged))stop('CAUSE nuisance parameters did not converge')
  saveRDS(params,file.path(dest,'cause_params.rds'))
  fit <- cause::cause(X,params,variants=fit_variants,pval_thresh=cfg$pval_thresh,
                      qalpha=cfg$q_alpha,qbeta=cfg$q_beta,force=FALSE)
  saveRDS(fit,file.path(dest,'cause_fit.rds'))
  s <- summary(fit,ci_size=cfg$credible_mass)
  ix <- which(fit$causal$params=='gamma')
  if(length(ix)!=1)stop('Native gamma marginal is missing')
  post <- fit$causal$marge_post[[ix]]
  quants <- s$quants[[2]][,'gamma']
  list(gamma_quantiles=list(median=unname(quants[1]),lower=unname(quants[2]),upper=unname(quants[3])),
       gamma_marginal=list(begin=post$begin,end=post$end,post=post$post),
       causal_comparison=list(elpd=fit$elpd,p_value=unname(s$p),z=unname(s$z),
         meaning='Native CAUSE sharing-versus-causal predictive comparison; not posterior causal probability'),
       rho=params$rho,sigma_g=fit$sigma_g)
},warning=function(w){warnings <<- c(warnings,conditionMessage(w));invokeRestart('muffleWarning')})
result$warnings <- unique(warnings)
jsonlite::write_json(result,file.path(dest,'cause_native_result.json'),auto_unbox=TRUE,pretty=TRUE,digits=NA,null='null',na='null')
