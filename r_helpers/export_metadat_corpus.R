# Certified helper: deterministic CRAN::metadat dataset materializer (QMARS V12 M0).
# Exports a registered `metadat::<object_name>` dataset to a local CSV + JSON summary
# with exact package version provenance.

args <- commandArgs(trailingOnly = TRUE)
input <- jsonlite::fromJSON(args[[1]])
out_path <- args[[2]]

res <- tryCatch({
  suppressPackageStartupMessages(library(metadat))
  obj_name <- as.character(input$metadat_object)
  csv_out <- as.character(input$csv_out)
  df <- getExportedValue("metadat", obj_name)
  if (!is.data.frame(df)) {
    stop(paste("metadat object is not a data.frame:", obj_name))
  }
  dir.create(dirname(csv_out), recursive = TRUE, showWarnings = FALSE)
  write.csv(df, file = csv_out, row.names = FALSE)
  list(
    ok = TRUE,
    metadat_object = obj_name,
    metadat_version = as.character(packageVersion("metadat")),
    n_rows = nrow(df),
    columns = colnames(df),
    csv_out = csv_out
  )
}, error = function(e) {
  list(ok = FALSE, error = conditionMessage(e))
})

writeLines(jsonlite::toJSON(res, auto_unbox = TRUE, digits = 10, na = "null"), out_path)
