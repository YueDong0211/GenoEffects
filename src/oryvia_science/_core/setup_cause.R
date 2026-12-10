# Called by the central SETUP --cause route after Python verifies the source.
a <- commandArgs(trailingOnly=TRUE)
stopifnot(length(a)==3)
here <- normalizePath(a[1],winslash='/',mustWork=TRUE)
source(file.path(here,'r_runtime.R'))
lib <- oryvia_r_paths(here,create=TRUE)
cause_archive <- normalizePath(a[2],winslash='/',mustWork=TRUE)
loo_archive <- normalizePath(a[3],winslash='/',mustWork=TRUE)
options(timeout=600,repos=c(CRAN='https://cloud.r-project.org'))
required <- c('Rcpp','RcppParallel','mixsqp','numDeriv','ashr','dplyr','ggplot2',
              'scales','gridExtra','matrixStats','purrr','tidyr','intervals','readr','jsonlite')
before <- installed.packages(lib.loc=lib)
missing <- required[!vapply(required,requireNamespace,logical(1),quietly=TRUE)]
if(length(missing))install.packages(missing,lib=lib,dependencies=NA,
                                    type=if(.Platform$OS.type=='windows')'win.binary' else 'source')
unavailable <- required[!vapply(required,requireNamespace,logical(1),quietly=TRUE)]
if(length(unavailable))stop(paste('CAUSE dependencies cannot load:',paste(unavailable,collapse=', ')))

# CAUSE 1.2.0.0335 reads the original numeric-matrix loo_compare API. New loo
# versions return a model-name column, which breaks that unmodified upstream code.
has_version <- function(package,version) {
  tryCatch(isTRUE(packageVersion(package)==package_version(version)),error=function(e)FALSE)
}
if(!has_version('loo','2.4.1'))install.packages(loo_archive,lib=lib,repos=NULL,type='source')
if(!has_version('loo','2.4.1'))stop('The compatible loo 2.4.1 dependency is required')

windows_source_install <- function(archive,library) {
  # Upstream RcppParallel linker flags contain unquoted -L paths. Compile in
  # temporary ASCII paths, then install the built binary in the selected library.
  # Neither the upstream source nor the user's R configuration is modified.
  parents <- unique(c(Sys.getenv('TEMP'),Sys.getenv('TMP'),
                      file.path(Sys.getenv('PUBLIC'),'Documents')))
  parents <- parents[nzchar(parents) & !grepl('[^\x20-\x7e]',parents) &
                       !grepl('[[:space:]]',parents)]
  stage <- NULL
  for(parent in parents) {
    if(!dir.exists(parent) || file.access(parent,2)!=0)next
    candidate <- tempfile('oryvia_cause_',tmpdir=parent)
    if(dir.create(candidate,recursive=FALSE,showWarnings=FALSE)) {
      stage <- normalizePath(candidate,winslash='/',mustWork=TRUE)
      stage_parent <- normalizePath(parent,winslash='/',mustWork=TRUE)
      break
    }
  }
  if(is.null(stage))stop('Set TEMP to a writable space-free ASCII temporary path for the CAUSE source build')
  # Both paths are resolved and checked before recursive cleanup of our own stage.
  if(!startsWith(stage,paste0(stage_parent,'/')) ||
     !startsWith(basename(stage),'oryvia_cause_'))stop('Invalid CAUSE build directory')
  on.exit({
    if(exists('old_wd',inherits=FALSE))setwd(old_wd)
    if(exists('restore_env',inherits=FALSE))restore_env()
    if(dir.exists(stage)) {
      resolved <- normalizePath(stage,winslash='/',mustWork=TRUE)
      if(identical(resolved,stage) && startsWith(resolved,paste0(stage_parent,'/')))
        unlink(resolved,recursive=TRUE,force=TRUE)
    }
  },add=TRUE)
  copy_tree <- function(src,dst) {
    dir.create(dst,recursive=TRUE,showWarnings=FALSE)
    entries <- list.files(src,all.files=TRUE,full.names=TRUE,no..=TRUE)
    if(length(entries) && !all(file.copy(entries,dst,recursive=TRUE,copy.mode=TRUE,copy.date=TRUE)))
      stop('Cannot prepare the temporary CAUSE build environment')
  }
  stage_r <- file.path(stage,'R'); stage_lib <- file.path(stage,'library')
  copy_tree(R.home(),stage_r)
  dir.create(stage_lib,recursive=TRUE)
  for(package in c('Rcpp','RcppParallel'))
    copy_tree(find.package(package),file.path(stage_lib,package))
  rtools_suffix <- paste0(R.version$major,strsplit(R.version$minor,'\\.')[[1]][1])
  candidates <- unique(c(Sys.getenv(paste0('RTOOLS',rtools_suffix,'_HOME')),
                          paste0('C:/rtools',rtools_suffix)))
  candidates <- candidates[nzchar(candidates)]
  toolchain <- NULL
  for(candidate in candidates) {
    if(file.exists(file.path(candidate,'usr/bin/make.exe')) &&
       file.exists(file.path(candidate,'x86_64-w64-mingw32.static.posix/bin/g++.exe'))) {
      toolchain <- normalizePath(candidate,winslash='/',mustWork=TRUE)
      break
    }
  }
  if(is.null(toolchain))stop(paste0('Install Rtools',rtools_suffix,' or set RTOOLS',rtools_suffix,'_HOME'))
  changes <- list(R_HOME=stage_r,R_LIBS=paste(stage_lib,library,sep=.Platform$path.sep),
                  R_LIBS_USER=stage_lib,R_LIBS_SITE=paste(unique(c(library,.libPaths())),collapse=.Platform$path.sep),
                  BINPREF=paste0(toolchain,'/x86_64-w64-mingw32.static.posix/bin/'),
                  PATH=paste(file.path(toolchain,'usr/bin'),
                             file.path(toolchain,'x86_64-w64-mingw32.static.posix/bin'),
                             Sys.getenv('PATH'),sep=.Platform$path.sep))
  previous <- Sys.getenv(names(changes),unset=NA_character_)
  restore_env <- function() {
    for(key in names(previous)) {
      if(is.na(previous[[key]]))Sys.unsetenv(key)
      else do.call(Sys.setenv,setNames(list(previous[[key]]),key))
    }
  }
  do.call(Sys.setenv,changes)
  old_wd <- getwd()
  setwd(stage)
  status <- system2(file.path(stage_r,'bin/R.exe'),
                    c('CMD','INSTALL','--build','--no-multiarch',
                      shQuote(paste0('--library=',stage_lib)),shQuote(archive)),
                    stdout='',stderr='')
  setwd(old_wd);restore_env()
  if(!identical(as.integer(status),0L))stop('The CAUSE source build failed; see logs/cause_setup.log')
  binary <- file.path(stage,'cause_1.2.0.0335.zip')
  if(!file.exists(binary))stop('The CAUSE source build did not produce its binary package')
  install.packages(binary,lib=library,repos=NULL,type='win.binary')
  list(method='unmodified pinned source compiled in temporary ASCII paths, then binary installed',
       compiler=paste0(toolchain,'/x86_64-w64-mingw32.static.posix/bin/g++.exe'),
       temporary_staging='removed after installation')
}

build <- list(method='existing compatible installation')
if(!has_version('cause','1.2.0.0335')) {
  if(.Platform$OS.type=='windows')build <- windows_source_install(cause_archive,lib)
  else {
    install.packages(cause_archive,lib=lib,repos=NULL,type='source')
    build <- list(method='unmodified pinned source compiled with native toolchain')
  }
}
oryvia_require('cause')
if(!has_version('cause','1.2.0.0335'))stop('Pinned CAUSE version check failed')
all_packages <- c(required,'loo','cause')
packages <- as.list(setNames(vapply(all_packages,function(p)as.character(packageVersion(p)),character(1)),all_packages))
receipt <- list(status='PASS',R=R.version.string,platform=R.version$platform,
  private_library=lib,packages=packages,upstream_commit='6257e6c66e6c1518c8750d1e4d2b4d6e42644fa5',
  cause_description_version=packageDescription('cause')$Version,
  cause_normalized_version=as.character(packageVersion('cause')),
  loo_compatibility_version=as.character(packageVersion('loo')),build=build,
  sources=list(cause=list(file=cause_archive,sha256='3d368392de418bf2899e85db5955b35e7fd580bdabea93dbdd68e201feecef8b'),
               loo=list(file=loo_archive,sha256='bc21fb6b4a93a7e95ee1be57e4e787d731895fb8b4743c26b30b43adee475b50')),
  added_packages=setdiff(rownames(installed.packages(lib.loc=lib)),rownames(before)),
  dependency_policy='Existing working dependencies retained; CAUSE-compatible loo version pinned; new package versions recorded')
dir.create(file.path(here,'logs'),showWarnings=FALSE)
jsonlite::write_json(receipt,file.path(here,'logs','cause_setup_receipt.json'),auto_unbox=TRUE,pretty=TRUE)
