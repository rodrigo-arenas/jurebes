"""Genetic-algorithm search backend — sklearn-genetic-opt, optional extra."""

from __future__ import annotations

from typing import Any


def run(*, factory, param_space, X, y, backend, scoring, cv, n_iter, seed, n_jobs, verbose) -> dict[str, Any]:
    try:
        from sklearn_genetic import GASearchCV, callbacks
    except ImportError as e:
        raise ImportError(
            "install jurebes[search-genetic] to use the genetic backend"
        ) from e

    # Version 0.17 added a hard budget for fresh CV calls and a matching counter.
    budget = getattr(callbacks, "CVBudgetStopping", None)
    population = max(4, n_iter // 5)
    searcher = GASearchCV(
        estimator=factory(),
        param_grid=param_space,
        scoring=scoring,
        cv=cv,
        population_size=population,
        generations=max(2, n_iter // population),
        n_jobs=n_jobs,
        verbose=bool(verbose),
    )
    if budget is not None:
        searcher.set_params(random_state=seed)
        searcher.fit(X, y, callbacks=[budget(n_iter)])
        evaluations = searcher.fit_counts_["search_cv_calls"]
    else:
        searcher.fit(X, y)
        evaluations = len(searcher.cv_results_["params"])
    return {
        "best_params": dict(searcher.best_params_),
        "best_score": searcher.best_score_,
        "best_estimator": searcher.best_estimator_,
        "cv_results": dict(searcher.cv_results_),
        "n_evaluations": evaluations,
    }
