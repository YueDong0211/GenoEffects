# Optional native profile. Python validates the lock, SHA-256 and DESCRIPTION
# before this installer receives local archive paths. Startup never calls it.
a <- commandArgs(trailingOnly=TRUE)
if(length(a)!=3L || !a[3] %in% c('--probe','--compiler-check','--install'))
  stop('Usage: setup_bayesian.R APP_ROOT VERIFIED_MANIFEST --probe|--compiler-check|--install')
here <- normalizePath(a[1],winslash='/',mustWork=TRUE)
source(file.path(here,'r_runtime.R'))
lib <- oryvia_r_paths(here,create=a[3]=='--install')
plan <- read.delim(a[2],stringsAsFactors=FALSE,check.names=FALSE,quote='',comment.char='',na.strings=NULL,colClasses='character')
needed <- c('package','version','accepted','file','type','depends','needs_compilation')
if(!all(needed %in% names(plan)) || !nrow(plan) || anyDuplicated(plan$package))
  stop('Invalid verified optional R manifest')
if(any(!grepl('^[A-Za-z][A-Za-z0-9.]*$',plan$package)) || any(!plan$type %in% c('source','win.binary')))
  stop('Invalid package/type in optional R manifest')
if(any(plan$type=='win.binary') && .Platform$OS.type!='windows')
  stop('Windows archives cannot be installed under another operating system')

# Dependencies outside an installation subset were probed separately.
done <- character()
for(i in seq_len(nrow(plan))) {
  deps <- strsplit(plan$depends[i],',',fixed=TRUE)[[1]]
  if(any(deps %in% setdiff(plan$package,done)))stop('Optional manifest is not in dependency order')
  done <- c(done,plan$package[i])
}
clean <- function(x)gsub('[\t\r\n]+',' ',x)
probe <- function(row) {
  version <- tryCatch(suppressWarnings(packageDescription(row$package,lib.loc=lib,fields='Version')),
                      error=function(e)NA_character_)
  if(length(version)!=1L || is.na(version))version <- ''
  error <- ''
  ok <- tryCatch({
    allowed <- strsplit(row$accepted,'|',fixed=TRUE)[[1]]
    if(!version %in% allowed)stop(paste('Version differs:',version,'expected',row$accepted))
    oryvia_require(row$package)
    if(as.character(getNamespaceVersion(row$package))!=version)
      stop('Loaded namespace version differs from the private installed package')
    TRUE
  },error=function(e){error <<- conditionMessage(e);FALSE})
  cat('ORYVIA_PACKAGE',row$package,version,if(ok)'TRUE'else'FALSE',clean(error),sep='\t')
  cat('\n')
  invisible(ok)
}
if(a[3]=='--probe') {
  for(i in seq_len(nrow(plan)))probe(plan[i,,drop=FALSE])
  quit(status=0L)
}

# Rtools discovery changes only this setup subprocess, never the global PATH.
if(.Platform$OS.type=='windows') {
  minor <- strsplit(R.version$minor,'.',fixed=TRUE)[[1]][1]
  tag <- paste0(R.version$major,minor)
  roots <- unique(c(Sys.getenv(paste0('RTOOLS',tag,'_HOME'),unset=''),paste0('C:/rtools',tag)))
  roots <- roots[nzchar(roots) & dir.exists(roots)]
  tools <- unlist(lapply(roots,function(root)c(file.path(root,'usr','bin'),file.path(root,'x86_64-w64-mingw32.static.posix','bin'))))
  tools <- tools[dir.exists(tools)]
  if(length(tools))Sys.setenv(PATH=paste(c(tools,Sys.getenv('PATH')),collapse=.Platform$path.sep))
}
if(a[3]=='--compiler-check') {
  # Exercise the selected interpreter's C++ build command, rather than merely
  # finding a compiler with an unknown R ABI on PATH.
  work <- tempfile('oryvia_native_compiler_')
  dir.create(work)
  old <- setwd(work)
  writeLines('extern "C" void oryvia_setup_compiler_probe(void) {}','probe.cpp')
  r <- file.path(R.home('bin'),if(.Platform$OS.type=='windows')'R.exe'else'R')
  output <- suppressWarnings(system2(r,c('CMD','SHLIB','probe.cpp'),stdout=TRUE,stderr=TRUE))
  status <- attr(output,'status')
  ok <- (is.null(status) || status==0L) && file.exists(paste0('probe',.Platform$dynlib.ext))
  setwd(old);unlink(work,recursive=TRUE)
  if(!ok)stop(paste('Native C++ toolchain check failed. Use matching Rtools on Windows or native development tools.\n',paste(output,collapse='\n')))
  cat('ORYVIA_COMPILER_READY\n')
  quit(status=0L)
}

# No repository queries or dependency resolution are permitted here.
options(repos=c(CRAN='@CRAN@'),timeout=600)
cache <- paste0(normalizePath(file.path(here,'runtime_sources'),winslash='/',mustWork=TRUE),'/')
for(i in seq_len(nrow(plan))) {
  row <- plan[i,,drop=FALSE]
  archive <- normalizePath(row$file,winslash='/',mustWork=TRUE)
  if(!startsWith(archive,cache))stop('Verified archive resolves outside the application cache')
  cat('Install verified archive:',row$package,row$version,row$type,'\n')
  install.packages(archive,lib=lib,repos=NULL,type=row$type,dependencies=FALSE)
  actual <- suppressWarnings(packageDescription(row$package,lib.loc=lib,fields='Version'))
  if(!identical(actual,row$version))stop(paste('Installed version differs:',row$package,actual,'expected',row$version))
}
cat('ORYVIA_INSTALL_COMPLETE\n')
