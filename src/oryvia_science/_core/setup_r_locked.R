# Invoked only after Python verifies every source archive against the SHA-256 lock.
a <- commandArgs(trailingOnly=TRUE)
if(!length(a) %in% c(2L,3L) || (length(a)==3L && a[3]!='--repair')) stop('Expected application folder, verified source manifest and optional --repair')
repair <- length(a)==3L
here <- normalizePath(a[1],winslash='/',mustWork=TRUE)
source(file.path(here,'r_runtime.R'))
lib <- oryvia_r_paths(here,create=TRUE)
sources <- read.delim(a[2],stringsAsFactors=FALSE,check.names=FALSE,quote='',comment.char='')
if(anyDuplicated(sources$package)) stop('Duplicate package in locked source manifest')
todo <- sources$package
ordered <- character()
while(length(todo)) {
  ready <- todo[vapply(todo,function(p) {
    deps <- strsplit(sources$depends[match(p,sources$package)],',',fixed=TRUE)[[1]]
    !any(deps %in% todo)
  },logical(1))]
  if(!length(ready)) stop('Cyclic dependency in locked source manifest')
  ordered <- c(ordered,ready); todo <- setdiff(todo,ready)
}
for(p in ordered) {
  row <- sources[match(p,sources$package),]
  present <- tryCatch(packageDescription(p,lib.loc=lib,fields='Version'),error=function(e)'')
  # A separate R process tests compiled libraries without retaining DLLs that
  # would prevent replacement on Windows. A matching version alone is not enough.
  probe <- tempfile(fileext='.R')
  writeLines(c('a<-commandArgs(TRUE)',
    'source(file.path(a[1],"r_runtime.R"))',
    'oryvia_r_paths(a[1])',
    'ok<-tryCatch({oryvia_require(a[2]);TRUE},error=function(e)FALSE)',
    'quit(status=if(ok) 0L else 1L)'),probe)
  usable <- if(identical(present,row$version) && !repair) {
    identical(system2(file.path(R.home('bin'),'Rscript'),
      c('--vanilla',shQuote(probe),shQuote(here),shQuote(p)),stdout=FALSE,stderr=FALSE),0L)
  } else FALSE
  unlink(probe)
  if(!usable) {
    cat('Install locked source:',p,row$version,'\n')
    install.packages(row$file,lib=lib,repos=NULL,type='source',dependencies=FALSE)
  }
  actual <- tryCatch(packageDescription(p,lib.loc=lib,fields='Version'),error=function(e)'')
  if(!identical(actual,row$version)) stop(paste('Installed version does not match lock:',p,row$version,actual))
}
info <- oryvia_r_report(here)
if(!isTRUE(info$available)) stop(paste('Required R modules cannot load:',paste(info$missing,collapse=', ')))
jsonlite::write_json(info,file.path(here,'logs','r_locked_setup_receipt.json'),auto_unbox=TRUE,pretty=TRUE,null='null',na='null')
cat('Locked R packages loaded from:',lib,'\n')
