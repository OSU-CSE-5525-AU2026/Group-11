"""Interfaces for selecting the input modality for a question."""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Literal, cast, get_args

Route = Literal["TEXT", "AUDIO", "BOTH"]


class Router(ABC):
    """Choose a modality for a single QA example."""

    @abstractmethod
    def route(self, example_id: str, question: str) -> Route:
        """Return the modality to use for the question."""


class OracleRouter(Router):
    """Choose the annotated modality for each example ID."""

    def __init__(self, routes_by_id: Mapping[str, str]) -> None:
        self._routes_by_id = dict(routes_by_id)

    def route(self, example_id: str, question: str) -> Route:
        route = self._routes_by_id[example_id].strip().upper()
        if route not in get_args(Route):
            raise ValueError(f"{example_id}: invalid annotated route {route!r}")
        return cast(Route, route)


def route_with_fallback(
    router: Router, oracle: OracleRouter, example_id: str, question: str
) -> tuple[Route, bool]:
    """Return the selected modality and whether the oracle was used as fallback."""
    try:
        return router.route(example_id, question), False
    except NotImplementedError:
        return oracle.route(example_id, question), True


class MLPRouter(Router):
    def route(self, example_id: str, question: str) -> Route:
        raise NotImplementedError("The MLP router has not been implemented.")


class LogisticRegressionRouter(Router):
    def route(self, example_id: str, question: str) -> Route:
        raise NotImplementedError("The logistic regression router has not been implemented.")


class AttentionRouter(Router):
    def route(self, example_id: str, question: str) -> Route:
        raise NotImplementedError("The attention router has not been implemented.")
