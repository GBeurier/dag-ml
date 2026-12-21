\name{dagml_plan_folds}
\alias{dagml_plan_folds}
\title{Plan cross-validation folds with the native DAG-ML CLI}
\usage{
dagml_plan_folds(request, cli = "dag-ml-cli")
}
\arguments{
\item{request}{A named list with \code{kind}, \code{id}, and \code{n_splits}.
For \code{"interleaved"}, supply \code{sample_ids} in input row order.
For \code{"grouped"}, supply a named \code{sample_groups} list and
\code{group_order} for ties between groups of equal size. Supply the ID arrays
as unnamed lists of strings.}
\item{cli}{Path to \code{dag-ml-cli} or a command on \code{PATH}.}
}
\description{Send a fold-planning request to the native DAG-ML CLI.}
\value{Native FoldSet decoded as an R list.}
