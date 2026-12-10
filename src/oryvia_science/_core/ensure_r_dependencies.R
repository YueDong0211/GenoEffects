#!/usr/bin/env Rscript
# Read-only capability check by default; installation requires --install.
a<-commandArgs(trailingOnly=TRUE)
here<-if(length(a))normalizePath(a[1],winslash='/',mustWork=TRUE) else getwd()
source(file.path(here,'r_runtime.R'))
if('--install' %in% a)stop('Use bash SETUP.sh --r for checksum-verified, version-locked private installation.')
lib<-oryvia_r_paths(here)
options(timeout=300,repos=c(CRAN='https://cloud.r-project.org'))
needed<-c('mashr','jsonlite','rMVP','bigmemory')
missing<-needed[!vapply(needed,requireNamespace,logical(1),quietly=TRUE)]
info<-oryvia_r_report(here)
info$status<-if(info$available)'READY' else 'PARTIAL'
info$sources<-if(file.exists(file.path(here,'runtime','RUNTIME_PROVENANCE.json'))) 'https://cran.r-project.org; see runtime/RUNTIME_PROVENANCE.json' else 'Native R installation and https://cran.r-project.org; package versions and library paths reported below'
# Base-R markers remain readable even when jsonlite is itself unavailable.
for(p in needed)cat('ORYVIA_R_PACKAGE',p,if(p %in% info$missing)'MISSING' else info$packages[[p]],sep='\t',fill=TRUE)
for(key in c('R','platform','architecture','library','R_home'))cat('ORYVIA_R_INFO',key,info[[key]],sep='\t',fill=TRUE)
if(length(info$errors))for(p in names(info$errors))message(p,': ',info$errors[[p]])
if(requireNamespace('jsonlite',quietly=TRUE)) {
  cat('ORYVIA_R_JSON=',jsonlite::toJSON(info,auto_unbox=TRUE,null='null',na='null'),sep='');cat('\n')
  if(dir.exists(lib))jsonlite::write_json(info,file.path(lib,'workstation_runtime.json'),auto_unbox=TRUE,pretty=TRUE,null='null',na='null')
}
if(!info$available && (.Platform$OS.type=='windows' || '--strict' %in% a || '--install' %in% a))stop(paste('R packages unavailable:',paste(info$missing,collapse=', ')))
