#!/usr/bin/env Rscript
args <- commandArgs(trailingOnly=TRUE)
here <- normalizePath(args[1], winslash='/', mustWork=TRUE)
out <- normalizePath(args[2], winslash='/', mustWork=TRUE)
source(file.path(here,'r_runtime.R'));lib <- oryvia_r_paths(here)
oryvia_require('rMVP');oryvia_require('bigmemory');oryvia_require('jsonlite')
cfg <- jsonlite::read_json(file.path(out,'config.json'),simplifyVector=TRUE)
set.seed(cfg$seed)
read <- function(name) read.delim(file.path(out,name),header=TRUE,check.names=FALSE,stringsAsFactors=FALSE,quote='',comment.char='')
X <- as.matrix(read('genotype.tsv')); storage.mode(X) <- 'double'
phe <- read('phenotype.tsv'); map <- read('map.tsv'); original_ids <- map$marker_id
stopifnot(nrow(X)==nrow(phe),ncol(X)==nrow(map),!anyNA(X),!anyNA(phe))
geno <- bigmemory::as.big.matrix(X,type='double')
CV <- if(file.exists(file.path(out,'covariates.tsv'))) as.matrix(read('covariates.tsv')) else NULL
# rMVP 1.4.6 drops a single pseudo-QTN column to a vector in FarmCPU.BIN.
# Restore only its matrix shape before the unchanged Burger implementation.
# This compatibility adapter is local to this R process; installed files stay intact.
compatibility <- list(name='single_pseudo_qtn_matrix_shape',package_version=as.character(packageVersion('rMVP')),applied=FALSE,calls=0L)
if (as.character(packageVersion('rMVP')) == '1.4.6') {
    ns <- asNamespace('rMVP')
    native_burger <- get('FarmCPU.Burger', envir=ns)
    dimension_burger <- function(Y=NULL,CV=NULL,GK=NULL,ncpus=2,method='FaST-LMM') {
        if (!is.null(GK) && is.null(dim(GK))) {
            if (length(GK)!=nrow(Y)) stop('Single pseudo-QTN length does not match the phenotype cohort')
            GK <- matrix(GK,nrow=nrow(Y),ncol=1L)
            compatibility$calls <<- compatibility$calls+1L
        }
        native_burger(Y=Y,CV=CV,GK=GK,ncpus=ncpus,method=method)
    }
    unlockBinding('FarmCPU.Burger',ns)
    assign('FarmCPU.Burger',dimension_burger,envir=ns)
    lockBinding('FarmCPU.Burger',ns)
    compatibility$applied <- TRUE
}
call <- c(list(phe=phe,geno=geno,map=map,CV=CV,verbose=TRUE),cfg$args)
res <- do.call(rMVP::MVP.FarmCPU,call)
stopifnot(is.matrix(res),nrow(res)==length(original_ids),all(c('effect','se','p') %in% colnames(res)))
write.table(data.frame(marker_id=original_ids,res,check.names=FALSE),file.path(out,'farmcpu_results.tsv'),sep='\t',row.names=FALSE,quote=FALSE,na='NA')
defaults <- lapply(formals(rMVP::MVP.FarmCPU),function(x)paste(deparse(x),collapse=' '))
receipt <- list(schema='oryvia.farmcpu.v1',status='COMPLETE',engine='rMVP::MVP.FarmCPU',version=as.character(packageVersion('rMVP')),R=R.version.string,package_library=lib,arguments=cfg$args,seed=cfg$seed,documented_defaults=defaults,compatibility_adapter=compatibility,sample_n=nrow(X),marker_n=ncol(X),covariate_n=if(is.null(CV))0 else ncol(CV))
jsonlite::write_json(receipt,file.path(out,'farmcpu_receipt.json'),auto_unbox=TRUE,pretty=TRUE,digits=16)
