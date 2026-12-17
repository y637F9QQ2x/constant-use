"""The exception hierarchy of the core."""

from __future__ import annotations

import pytest

from constant_use.core.errors import AnalysisCancelled, ConstantUseError, LimitError, ParseError


@pytest.mark.parametrize("error", [ParseError, LimitError, AnalysisCancelled])
def test_every_core_error_is_a_constant_use_error(error):
    assert issubclass(error, ConstantUseError) and issubclass(ConstantUseError, Exception)
    with pytest.raises(ConstantUseError, match="why"):
        raise error("why")


def test_the_errors_are_distinct():
    assert len({ParseError, LimitError, AnalysisCancelled}) == 3
    assert not issubclass(ParseError, LimitError) and not issubclass(AnalysisCancelled, ParseError)
