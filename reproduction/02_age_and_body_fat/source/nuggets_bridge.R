args <- commandArgs(trailingOnly = TRUE)
for (lib in args[-(1:3)]) {
  if (!dir.exists(lib)) stop("R library directory does not exist: ", lib)
}
.libPaths(c(args[-(1:3)], .libPaths()))

if (args[1] == "data") {
  data("BF", package = "bbreg")
  stopifnot(nrow(BF) == 252L)
  write.csv(BF[c("age", "bodyfat")], args[3], row.names = FALSE)
} else {
  fuzzy <- read.csv(args[2], check.names = FALSE)
  rules <- nuggets::dig_associations(
    fuzzy, antecedent = tidyselect::ends_with(".age"),
    consequent = tidyselect::ends_with(".bodyfat"),
    min_length = 1L, max_length = 1L, t_norm = "goguen", threads = 1L
  )
  write.csv(rules[c("antecedent", "consequent", "pp", "pn", "np", "nn")],
            args[3], row.names = FALSE)
  message("nuggets ", packageVersion("nuggets"))
}
