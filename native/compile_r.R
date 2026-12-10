a <- commandArgs(TRUE)
src <- a[1]; out <- a[2]
files <- sort(list.files(src, pattern="[.]R$", recursive=TRUE))
scripts <- character()
cstr <- function(s) {
  raw <- as.integer(charToRaw(enc2utf8(s)))
  paste0('"',paste(vapply(raw,function(i) {
    if(i>=32 && i<127 && !(i %in% c(34,92,63))) rawToChar(as.raw(i)) else sprintf("\\%03o",i)
  },character(1)),collapse=""),'"')
}
for(script in seq_along(files)) {
  exprs <- parse(file.path(src,files[script]),keep.source=FALSE,encoding="UTF-8")
  decl <- list()
  for(e in seq_along(exprs)) {
    n <- 0L; lines<-character()
    emit <- function(line) {lines<<-c(lines,line)}
    stash <- function(expr) {
      id <- n; n<<-n+1L
      emit(sprintf("SET_VECTOR_ELT(a,%d,%s);",id,expr))
      sprintf("VECTOR_ELT(a,%d)",id)
    }
    node <- function(x) {
      kind <- typeof(x)
      if(kind=="NULL") return("R_NilValue")
      if(kind=="symbol") return(stash(sprintf("Rf_install(%s)",cstr(as.character(x)))))
      if(kind %in% c("language","pairlist")) {
        tail<-"R_NilValue"
        nm<-names(x)
        for(i in rev(seq_along(x))) {
          head <- if(identical(x[[i]],quote(expr=))) "R_MissingArg" else node(x[[i]])
          cons<-if(i==1L && kind=="language") "Rf_lcons" else "Rf_cons"
          tail<-stash(sprintf("%s(%s,%s)",cons,head,tail))
          if(length(nm)>=i && !is.na(nm[i]) && nzchar(nm[i]))
            emit(sprintf("SET_TAG(%s,Rf_install(%s));",tail,cstr(nm[i])))
        }
        return(tail)
      }
      stopifnot(length(x)==1)
      if(kind=="logical") return(stash(sprintf("Rf_ScalarLogical(%s)",if(is.na(x)) "NA_LOGICAL" else if(x) "1" else "0")))
      if(kind=="integer") return(stash(sprintf("Rf_ScalarInteger(%s)",if(is.na(x)) "NA_INTEGER" else format(x))))
      if(kind=="double") return(stash(sprintf("Rf_ScalarReal(%s)",if(is.nan(x)) "R_NaN" else if(is.na(x)) "NA_REAL" else if(is.infinite(x)) if(x>0) "R_PosInf" else "R_NegInf" else sprintf("%.17g",x))))
      if(kind=="character") return(stash(sprintf("Rf_ScalarString(%s)",if(is.na(x)) "NA_STRING" else sprintf("Rf_mkCharCE(%s,CE_UTF8)",cstr(x)))))
      stop("Unsupported node type: ",kind," at ",files[script])
    }
    result<-node(exprs[[e]])
    fn<-sprintf("s%d_e%d",script,e)
    decl[[e]] <- c(sprintf("static SEXP %s(SEXP envir){SEXP a=PROTECT(Rf_allocVector(VECSXP,%d));",fn,n),lines,sprintf("SEXP result=Rf_eval(%s,envir);UNPROTECT(1);return result;}",result))
  }
  writeLines(c("#define R_NO_REMAP","#include <R.h>","#include <Rinternals.h>",unlist(decl),
              sprintf("SEXP ge_s%d(SEXP envir){",script),
              sprintf("%ss%d_e%d(envir);",ifelse(seq_along(decl)==length(decl),"return ",""),script,seq_along(decl)),"}"),file.path(out,sprintf("r%d.c",script)),useBytes=TRUE)
  scripts<-c(scripts,sprintf("case %d: return ge_s%d(envir);",script,script))
}
writeLines(c("#define R_NO_REMAP","#include <R.h>","#include <Rinternals.h>",sprintf("SEXP ge_s%d(SEXP);",seq_along(files)),
  '__attribute__((visibility("default"))) SEXP genoeffects_r_run(SEXP script, SEXP envir){',
  "if(TYPEOF(envir)!=ENVSXP)Rf_error(\"GenoEffects requires an R environment.\");",
  "switch(Rf_asInteger(script)){",scripts,"}Rf_error(\"Unknown GenoEffects R routine.\");return R_NilValue;}"),file.path(out,"dispatcher.c"))
writeLines(files,file.path(out,"r_manifest.txt"))

