#!/usr/bin/env Rscript

# Official Lechner–Okasa Ordered Forest bridge used by thesis_pipeline.py.
# Python supplies frozen fold/train/test membership; every learned transformation
# is fitted using the fitting partition only.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 3L) stop("Usage: ordered_forest.R MODE INPUT_DIR OUTPUT_DIR")

# Resolve the Python-provided cache paths without changing their contents.
mode <- args[[1]]
input_dir <- normalizePath(args[[2]], mustWork = TRUE)
output_dir <- normalizePath(args[[3]], mustWork = FALSE)
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

suppressPackageStartupMessages(library(orf))

# Fix both the R seed and ranger thread count used by every official ORF fit.
Sys.setenv(R_RANGER_NUM_THREADS = "8")
set.seed(42)

ordinal <- c("_AGEG5YR", "EDUCA", "INCOME3", "_BMI5CAT")
nominal <- c("_IMPRACE", "MARITAL", "EMPLOY1", "PERSDOC3", "DIABETE4", "CHECKUP1")
binary <- c("SEXVAR", "_RFSMOK3", "_RFDRHV9", "EXERANY2", "CVDINFR4",
            "CVDSTRK3", "CHCOCNC1", "ADDEPEV3", "_HLTHPL2")
count_like <- c("MENTHLTH")
predictors <- c("_AGEG5YR", "SEXVAR", "_IMPRACE", "MARITAL", "EDUCA", "INCOME3",
                "EMPLOY1", "_RFSMOK3", "_RFDRHV9", "EXERANY2", "_BMI5CAT",
                "DIABETE4", "CVDINFR4", "CVDSTRK3", "CHCOCNC1", "MENTHLTH",
                "ADDEPEV3", "_HLTHPL2", "PERSDOC3", "CHECKUP1")

transform_primary <- function(fit, valid) {
  # Match the authoritative sklearn tree representation without leakage.
  fit_blocks <- list()
  valid_blocks <- list()
  names_out <- character()

  # Ordinal/count predictors: training-median fill plus missingness indicators.
  for (v in c(ordinal, count_like)) {
    med <- median(fit[[v]], na.rm = TRUE)
    fm <- is.na(fit[[v]])
    vm <- is.na(valid[[v]])
    fv <- fit[[v]]
    vv <- valid[[v]]
    fv[fm] <- med
    vv[vm] <- med
    fit_blocks[[length(fit_blocks) + 1L]] <- matrix(fv, ncol = 1)
    valid_blocks[[length(valid_blocks) + 1L]] <- matrix(vv, ncol = 1)
    names_out <- c(names_out, v)
    if (any(fm)) {
      fit_blocks[[length(fit_blocks) + 1L]] <- matrix(as.numeric(fm), ncol = 1)
      valid_blocks[[length(valid_blocks) + 1L]] <- matrix(as.numeric(vm), ncol = 1)
      names_out <- c(names_out, paste0(v, "__missing"))
    }
  }

  # Nominal predictors: fold-learned one-hot levels with explicit missing category.
  for (v in nominal) {
    ft <- ifelse(
      is.na(fit[[v]]), "Missing/Unknown", as.character(as.integer(fit[[v]]))
    )
    vt <- ifelse(
      is.na(valid[[v]]), "Missing/Unknown", as.character(as.integer(valid[[v]]))
    )
    levels_fit <- sort(unique(ft))
    if (any(!vt %in% levels_fit)) stop(paste("Unseen evaluation category", v))
    for (level in levels_fit) {
      fit_blocks[[length(fit_blocks) + 1L]] <- matrix(as.numeric(ft == level), ncol = 1)
      valid_blocks[[length(valid_blocks) + 1L]] <- matrix(as.numeric(vt == level), ncol = 1)
      names_out <- c(names_out, paste0(v, "__", make.names(level)))
    }
  }

  # Binary predictors: missing set to zero plus a fitted missingness indicator.
  for (v in binary) {
    fm <- is.na(fit[[v]])
    vm <- is.na(valid[[v]])
    fv <- fit[[v]]
    vv <- valid[[v]]
    fv[fm] <- 0
    vv[vm] <- 0
    fit_blocks[[length(fit_blocks) + 1L]] <- matrix(fv, ncol = 1)
    valid_blocks[[length(valid_blocks) + 1L]] <- matrix(vv, ncol = 1)
    names_out <- c(names_out, v)
    if (any(fm)) {
      fit_blocks[[length(fit_blocks) + 1L]] <- matrix(as.numeric(fm), ncol = 1)
      valid_blocks[[length(valid_blocks) + 1L]] <- matrix(as.numeric(vm), ncol = 1)
      names_out <- c(names_out, paste0(v, "__missing"))
    }
  }

  # Assemble the numeric matrices expected by orf, preserving identical columns.
  x_fit <- do.call(cbind, fit_blocks)
  x_valid <- do.call(cbind, valid_blocks)
  colnames(x_fit) <- make.unique(names_out)
  colnames(x_valid) <- make.unique(names_out)
  storage.mode(x_fit) <- "double"
  storage.mode(x_valid) <- "double"
  list(x_fit = x_fit, x_valid = x_valid)
}

transform_complete <- function(fit, valid) {
  # Complete-case sensitivity deliberately has no imputation or indicators.
  fit_blocks <- list()
  valid_blocks <- list()
  names_out <- character()

  # Pass complete numeric predictors through unchanged.
  for (v in c(ordinal, count_like)) {
    fit_blocks[[length(fit_blocks) + 1L]] <- matrix(fit[[v]], ncol = 1)
    valid_blocks[[length(valid_blocks) + 1L]] <- matrix(valid[[v]], ncol = 1)
    names_out <- c(names_out, v)
  }

  # Learn nominal one-hot levels from the complete-case training partition only.
  for (v in nominal) {
    ft <- as.character(as.integer(fit[[v]]))
    vt <- as.character(as.integer(valid[[v]]))
    for (level in sort(unique(ft))) {
      fit_blocks[[length(fit_blocks) + 1L]] <- matrix(as.numeric(ft == level), ncol = 1)
      valid_blocks[[length(valid_blocks) + 1L]] <- matrix(as.numeric(vt == level), ncol = 1)
      names_out <- c(names_out, paste0(v, "__", level))
    }
  }

  # Binary complete-case predictors require no fill value or indicator.
  for (v in binary) {
    fit_blocks[[length(fit_blocks) + 1L]] <- matrix(fit[[v]], ncol = 1)
    valid_blocks[[length(valid_blocks) + 1L]] <- matrix(valid[[v]], ncol = 1)
    names_out <- c(names_out, v)
  }
  x_fit <- do.call(cbind, fit_blocks)
  x_valid <- do.call(cbind, valid_blocks)
  colnames(x_fit) <- make.unique(names_out)
  colnames(x_valid) <- make.unique(names_out)
  storage.mode(x_fit) <- "double"
  storage.mode(x_valid) <- "double"
  list(x_fit = x_fit, x_valid = x_valid)
}

fit_predict <- function(fit, valid, seed, complete_case = FALSE, mtry_value = 8) {
  # Fit every transformation on the supplied training partition only.
  transformed <- if (complete_case) {
    transform_complete(fit, valid)
  } else {
    transform_primary(fit, valid)
  }
  set.seed(seed)

  # [ADDED LATER] Official Lechner–Okasa ORF specification selected in training CV.
  model <- orf(
    X = transformed$x_fit, Y = fit$GENHLTH,
    num.trees = 1000, mtry = mtry_value, min.node.size = 5,
    replace = TRUE, sample.fraction = 1,
    honesty = FALSE, honesty.fraction = 0,
    inference = FALSE, importance = FALSE
  )

  # Request native five-class probabilities from the fitted official estimator.
  probabilities <- predict(
    model, newdata = transformed$x_valid,
    type = "probs", inference = FALSE
  )$predictions

  # Fail before writing if dimensions, finiteness, or probability sums are invalid.
  if (!identical(dim(probabilities), c(nrow(valid), 5L)) ||
      any(!is.finite(probabilities)) || any(probabilities < 0) ||
      max(abs(rowSums(probabilities) - 1)) > 1e-8) stop("Invalid ORF probabilities")
  data.frame(
    analysis_row_id = valid$analysis_row_id,
    true_genhlth = valid$GENHLTH,
    predicted_genhlth = max.col(probabilities, ties.method = "first"),
    prob_genhlth_1_excellent = probabilities[, 1],
    prob_genhlth_2_very_good = probabilities[, 2],
    prob_genhlth_3_good = probabilities[, 3],
    prob_genhlth_4_fair = probabilities[, 4],
    prob_genhlth_5_poor = probabilities[, 5]
  )
}

if (mode == "cv") {
  # [ADDED LATER] Reuse the five frozen training folds for official ORF CV.
  dat <- read.csv(file.path(input_dir, "ordered_forest_cv_input.csv"), check.names = FALSE)
  if (nrow(dat) != 365088L || !identical(sort(unique(dat$fold)), 1:5)) stop("CV input mismatch")
  rows <- list()
  for (fold in 1:5) {
    # Historical CV used mtry=NULL; with the 64-feature representation orf resolves it to 8.
    prediction <- fit_predict(
      dat[dat$fold != fold, ], dat[dat$fold == fold, ],
      seed = 42 + fold, mtry_value = NULL
    )
    prediction$fold <- fold
    rows[[fold]] <- prediction
  }
  write.csv(
    do.call(rbind, rows),
    file.path(output_dir, "ordered_forest_oof_predictions.csv"),
    row.names = FALSE
  )
} else if (mode %in% c("final", "complete_case")) {
  # [ADDED LATER] Fit the fixed ORF once for final or complete-case evaluation.
  train <- read.csv(file.path(input_dir, paste0(mode, "_train.csv")), check.names = FALSE)
  test <- read.csv(file.path(input_dir, paste0(mode, "_test.csv")), check.names = FALSE)
  if (mode == "complete_case" && (anyNA(train[, predictors]) || anyNA(test[, predictors]))) {
    stop("Complete-case input contains missing predictors")
  }
  prediction <- fit_predict(
    train, test, seed = 42,
    complete_case = mode == "complete_case", mtry_value = 8
  )
  write.csv(
    prediction,
    file.path(output_dir, paste0(mode, "_ordered_forest_predictions.csv")),
    row.names = FALSE
  )
} else {
  stop("MODE must be cv, final, or complete_case")
}

# Record the exact R/package environment beside each prediction artifact.
writeLines(
  capture.output(sessionInfo()),
  file.path(output_dir, paste0(mode, "_r_session_info.txt"))
)
