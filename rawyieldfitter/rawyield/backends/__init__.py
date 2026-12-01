"""Fitting backends. Imported lazily so that only the requested one needs its dependencies."""


def make_backend(minimizer: str, settings, model):
    """'flarefly' selects the flarefly/zfit backend, anything else the RooFit one."""
    if minimizer == "flarefly":
        from .flarefly_backend import FlareFlyBackend
        return FlareFlyBackend(settings, model)
    from .roofit_backend import RooFitBackend
    return RooFitBackend(settings, model)
