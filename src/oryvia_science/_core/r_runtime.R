# Native library selection shared by dependency checks and actual model calls.
oryvia_r_paths <- function(here, create=FALSE) {
  here <- normalizePath(here,winslash='/',mustWork=TRUE)
  kind <- if(.Platform$OS.type=='windows') 'r_library' else if(Sys.info()[['sysname']]=='Darwin') 'r_library_macos' else 'r_library_linux'
  lib <- file.path(here,kind)
  if(file.exists(file.path(here,'ORYVIA_SCIENCE_INSTALL.json'))) {
    prefix <- if (is.na(Sys.getenv('GENOEFFECTS_ROOT', NA_character_))) 'ORYVIA_SCIENCE_' else 'GENOEFFECTS_'
    selected_root <- Sys.getenv(paste0(prefix,'ROOT'),'')
    if(!nzchar(selected_root) || normalizePath(selected_root,winslash='/',mustWork=TRUE)!=here)
      stop('Use the installed genoeffects CLI to select its external R library.')
    lib <- Sys.getenv(paste0(prefix,'R_LIBRARY'),'')
    absolute <- startsWith(lib,'/') || (grepl('^[A-Za-z]:',lib) && substring(lib,3,3) %in% c('/','\\')) || startsWith(lib,'\\\\')
    if(!nzchar(lib) || !absolute) stop('Scientific R library must be an explicit absolute path.')
    lib <- normalizePath(lib,winslash='/',mustWork=FALSE)
    package <- normalizePath(dirname(here),winslash='/',mustWork=TRUE)
    if(lib==package || startsWith(lib,paste0(package,'/')))
      stop('Scientific R library must be outside the installed package.')
  }
  if(create) dir.create(lib,recursive=TRUE,showWarnings=FALSE)
  # All operating systems use a private application package library. R's own
  # base/recommended packages remain tied to the selected native R interpreter.
  .libPaths(c(lib,file.path(R.home(),'library')),include.site=FALSE)
  options(oryvia.private_library=lib)
  invisible(lib)
}

oryvia_require <- function(package) {
  lib <- getOption('oryvia.private_library')
  if(is.null(lib) || !dir.exists(file.path(lib,package)))
    stop(paste('Package missing from application-private R library:',package))
  loadNamespace(package,lib.loc=lib)
  # A third-party dependency placed in R's base installation must not become a
  # silent fallback. Genuine base/recommended R packages remain available.
  norm <- function(p) normalizePath(p,winslash='/',mustWork=TRUE)
  prefix <- paste0(norm(lib),'/')
  for(name in loadedNamespaces()) {
    if(name=='base') next
    path <- getNamespaceInfo(asNamespace(name),'path')
    if(is.null(path) || startsWith(paste0(norm(path),'/'),prefix)) next
    priority <- suppressWarnings(packageDescription(name,lib.loc=dirname(path),fields='Priority'))
    if(!is.character(priority) || !priority %in% c('base','recommended'))
      stop(paste('Third-party dependency resolved outside the application R library:',name,path))
  }
  TRUE
}

oryvia_r_report <- function(here) {
  lib <- oryvia_r_paths(here)
  needed <- c('mashr','jsonlite','rMVP','bigmemory')
  # Dynamic libraries are actually loaded by requireNamespace; mere installed
  # package names cannot certify OS/architecture compatibility.
  failures <- list()
  ok <- vapply(needed,function(p) {
    tryCatch({oryvia_require(p); TRUE}, error=function(e) {
      failures[[p]] <<- conditionMessage(e); FALSE
    })
  },logical(1))
  list(available=all(ok),R=R.version.string,platform=R.version$platform,
       architecture=R.version$arch,library=lib,library_paths=.libPaths(),R_home=R.home(),
       isolation='application_library_and_selected_R_base_only',
       package_paths=as.list(setNames(vapply(needed,function(p)if(ok[[p]])find.package(p)else NA_character_,character(1)),needed)),
       packages=as.list(setNames(vapply(needed,function(p)if(ok[[p]])as.character(packageVersion(p))else NA_character_,character(1)),needed)),
       missing=unname(needed[!ok]),errors=failures,
       modules=list(mashr=list(available=all(ok[c('mashr','jsonlite')])),
                    farmcpu=list(available=all(ok[c('rMVP','bigmemory','jsonlite')]))))
}
