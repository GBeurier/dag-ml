\name{dagml_expand_template}
\alias{dagml_expand_template}
\title{Expand an ordered DAG-ML template}
\usage{
dagml_expand_template(request, start = 0L, stop = NULL, cli = "dag-ml-cli")
}
\arguments{
\item{request}{One UTF-8 JSON string. Include \code{profile} equal to
\code{"ordered-python-v1"}, the ordered \code{template}, a non-negative
integer or null \code{seed}, and a non-negative integer \code{entropy}.
Write integer literals directly in the JSON when R cannot represent them
exactly. R lists and vectors of JSON lines are refused.}
\item{start}{Zero-based inclusive start ordinal.}
\item{stop}{Exclusive stop ordinal, or \code{NULL} for the end of the expansion.}
\item{cli}{Path to DAG-ML 0.13's \code{dag-ml-cli} with
\code{expand-template} support, or a command available on \code{PATH}.}
}
\description{Expand a page of a template through the DAG-ML CLI.}
\details{The binding passes the JSON without parsing it in R, preserving
object member order and the distinction between integer and floating-point
literals. For \code{start} and \code{stop} use non-negative whole numbers up
to \eqn{2^{53}-1}, or unsigned decimal strings without leading zeros. The
CLI validates ordinal limits, page bounds and the template profile.}
\value{One UTF-8 JSON string with the profile, effective seed and entropy,
fingerprint, total count, and ordered variants with absolute indices, values
and choice traces. The JSON is returned as emitted by the CLI.}
