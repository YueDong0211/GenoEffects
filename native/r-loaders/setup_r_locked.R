# GenoEffects native R entry point. Method packages are installed separately.
invisible((function(target) {
  force(target)
  command_file <- grep("^--file=", commandArgs(FALSE), value=TRUE)
  local_path <- if(length(command_file)) dirname(sub("^--file=", "", command_file[1L])) else getwd()
  roots <- c(Sys.getenv("GENOEFFECTS_ROOT", ""), Sys.getenv("ORYVIA_SCIENCE_ROOT", ""), local_path)
  paths <- file.path(roots[nzchar(roots)], "genoeffects_r_native.so")
  native <- paths[file.exists(paths)]
  if(!length(native)) stop("Install GenoEffects and run its CLI, or keep the native R library alongside this entry point.")
  if (!identical(unname(as.character(tools::sha256sum(native[1L]))), "280856fcfda43212c2d4a1965f4b72b2c5d564da1bf8349a9b1e68f387ccc8d3")) stop("Native R implementation checksum mismatch.")
  dll <- dyn.load(normalizePath(native[1L], mustWork=TRUE))
  .Call(getNativeSymbolInfo("genoeffects_r_run", PACKAGE=dll), 13L, target)
})(environment()))
