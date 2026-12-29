"""Priors are drawn (and set) in Inits, priors & constraints only with a loss that includes them (not MLE)."""

from types import SimpleNamespace

from gpplus_gui import hyper
from gpplus_gui.spec import OBJECTIVES, ModelSpec


def _spec(objective: str) -> ModelSpec:
    spec = ModelSpec()
    spec.train.objective = objective
    hyper.set_prior(spec.hyper, "raw_lengthscale", hyper.prior_with_kind("raw_lengthscale", "normal"))
    return spec


def test_uses_priors_follows_the_loss():
    expected = {"mle": False, "map": True, "loo": True, "kflow": True, "kflow_mle": True}
    assert {k: _spec(k).uses_priors for k in OBJECTIVES} == {k: v for k, v in expected.items() if k in OBJECTIVES}
    assert _spec("mle").active_priors == {} and "raw_lengthscale" in _spec("map").active_priors
    assert "raw_lengthscale" in _spec("mle").hyper.priors  # MLE keeps the priors, it only leaves them out


def test_prior_curve_only_with_priors_in_the_loss():
    from gpplus_gui.app import MainPage

    def names(objective):
        page = SimpleNamespace(s=SimpleNamespace(spec=_spec(objective)))
        return [s["name"] for s in MainPage._hyper_chart(page, "raw_lengthscale", [])["series"]]

    assert "prior" in names("map")
    assert "prior" not in names("mle") and names("mle")  # the initializer is still drawn
