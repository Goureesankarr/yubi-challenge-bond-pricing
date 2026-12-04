"""Typed exceptions. Every failure the engine can raise is one of these, so callers
(CLI, batch jobs, an API layer) can map them to precise error codes."""


class BondEngineError(Exception):
    """Base class for all engine errors."""


class TermSheetError(BondEngineError):
    """A term sheet is internally inconsistent (e.g. maturity before issue)."""


class ConventionError(BondEngineError):
    """Unknown or unsupported market convention (day count, calendar, ...)."""


class PricingError(BondEngineError):
    """A price/yield could not be computed (e.g. settlement after maturity)."""


class ConvergenceError(PricingError):
    """A numerical solver failed to converge within its guarantees."""


class MarketDataError(BondEngineError):
    """A market-data record failed validation."""
