# Fit a multi-signal Gaussian region using the statistics from prepare_region.py.
# Usage: Rscript regional_susie.R stats.json config.json output.json
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 3) stop("Expected statistics, model configuration, and a NEW output file")
if (file.exists(args[3])) stop("Output already exists")
stopifnot(requireNamespace("jsonlite", quietly = TRUE), requireNamespace("susieR", quietly = TRUE))
if (as.character(utils::packageVersion("susieR")) != "0.14.2") stop("Requires the validated susieR 0.14.2")
s <- jsonlite::read_json(args[1], simplifyVector = TRUE)
cfg <- jsonlite::read_json(args[2], simplifyVector = TRUE)
fields <- c("L", "scaled_prior_variance", "estimate_residual_variance", "mass", "purity", "max_iter", "tol")
if (!setequal(names(cfg), fields) || anyDuplicated(names(cfg))) stop("Invalid model configuration")
scalar <- function(x, lo, hi, integer = FALSE) {
  is.numeric(x) && length(x) == 1 && is.finite(x) && x >= lo && x <= hi && (!integer || x == floor(x))
}
ids <- s$markers
p <- length(ids)
G <- as.matrix(s$XtX)
g <- as.numeric(s$Xty)
n <- s$contrast_n
if (!identical(s$schema, "oryvia.regional_gaussian_ss.v1") || !is.character(ids) || p < 2 ||
    p > 512 || anyNA(ids) || any(!nzchar(ids)) || anyDuplicated(ids) || !identical(dim(G), c(p,p)) ||
    length(g) != p || !scalar(s$sample_n, 1, 2^53, TRUE) || !scalar(s$nuisance_rank, 1, 65, TRUE) ||
    !scalar(n, p+1, 2^53, TRUE) || n != s$sample_n - s$nuisance_rank ||
    !scalar(s$yty, .Machine$double.xmin, Inf) || any(!is.finite(c(G,g))) ||
    any(diag(G) <= 0) || length(s$dosage_sd) != p || any(!is.finite(s$dosage_sd) | s$dosage_sd <= 0))
  stop("Invalid sufficient statistics, labels, sample counts, or dosage scales")
if (!scalar(cfg$L, 1, p, TRUE) || !scalar(cfg$scaled_prior_variance, .Machine$double.eps, 1) ||
    !scalar(cfg$mass, .Machine$double.eps, 1-.Machine$double.eps) || !scalar(cfg$purity, 0, 1) ||
    !scalar(cfg$max_iter, 1, 10000, TRUE) || !scalar(cfg$tol, .Machine$double.eps, 1) ||
    !is.logical(cfg$estimate_residual_variance) || length(cfg$estimate_residual_variance) != 1 ||
    is.na(cfg$estimate_residual_variance)) stop("Invalid prior, interval, convergence or noise setting")
aug <- rbind(cbind(G, g), c(g, s$yty))
cf <- sqrt(diag(aug))
cc <- sweep(sweep(aug, 1, cf, "/"), 2, cf, "/")
if (max(abs(cc - t(cc))) > 1e-10 || min(eigen((cc+t(cc))/2, symmetric = TRUE, only.values=TRUE)$values) < -1e-9)
  stop("Incompatible within-cohort marker and outcome cross-products")
energy <- s$yty/n
# susie_suff_stat scales by yty/(n-1). The original ORYVIA prior is scaled by yty/n.
fit <- susieR::susie_suff_stat(XtX=G, Xty=g, yty=s$yty, n=n, L=cfg$L,
    standardize=FALSE, scaled_prior_variance=cfg$scaled_prior_variance*(n-1)/n,
    residual_variance=energy, estimate_residual_variance=cfg$estimate_residual_variance,
    estimate_prior_variance=FALSE, coverage=cfg$mass, min_abs_corr=0,
    max_iter=cfg$max_iter, tol=cfg$tol, refine=FALSE)
raw <- susieR::susie_get_cs(fit, coverage=cfg$mass)
groups <- list()
excluded <- list()
slot_names <- names(raw$cs)
if (length(raw$cs) && (length(slot_names)!=length(raw$cs) || anyDuplicated(slot_names) ||
    any(!grepl("^L[1-9][0-9]*$",slot_names)))) stop("Invalid native credible-set labels")
if (length(raw$cs)) for (i in seq_along(raw$cs)) {
  ix <- raw$cs[[i]]
  cs <- cc[ix, ix, drop=FALSE]
  purity <- if (length(ix)==1) 1 else min(abs(cs[lower.tri(cs)]))
  slot <- match(slot_names[i], paste0("L",seq_len(nrow(fit$alpha))))
  stopifnot(!is.na(slot))
  mass <- sum(fit$alpha[slot, ix])
  if (!is.finite(mass) || abs(mass-raw$coverage[i])>1e-10 || mass<cfg$mass-1e-10 || mass>1+1e-10)
    stop("The native component and credible-set posterior mass disagree")
  entry <- list(id=paste0("L",slot), markers=as.list(ids[ix]),
                posterior_mass=mass, min_abs_corr=purity)
  if (purity >= cfg$purity) groups[[length(groups)+1]] <- entry
  else excluded[[length(excluded)+1]] <- entry
}
slots <- lapply(seq_len(nrow(fit$alpha)), function(i) {
  z <- fit$lbf[i]
  list(id=paste0("L",i), log_bf=if(is.finite(z)) unname(z) else NULL,
       bf_status=if(is.finite(z)) "finite" else if(is.na(z)) "unavailable" else if(z>0) "positive_infinity" else "negative_infinity",
       prior_variance=unname(fit$V[i]))
})
res <- list(schema="oryvia.regional_gaussian_ss.result.v1", status=if (isTRUE(fit$converged)) "complete" else "partial",
    version=as.character(utils::packageVersion("susieR")), n=s$sample_n, residual_dimension=n,
    unit=s$unit, input_sha256=s$input_sha256, config=cfg, iterations=fit$niter, sigma2=fit$sigma2,
    rows=data.frame(marker=ids, pip=fit$pip, effect=colSums(fit$alpha*fit$mu)/s$dosage_sd,
                    sd=sqrt(pmax(0, colSums(fit$alpha*fit$mu2-(fit$alpha*fit$mu)^2)))/s$dosage_sd),
    credible_sets=groups, excluded_sets=excluded, slots=slots)
jsonlite::write_json(res, args[3], auto_unbox=TRUE, digits=NA, na="null", pretty=TRUE)
