"""Present and replay a native integral over projective directions."""
from .angular_zetas import AngularIntegral

ENGINE = "projective-pencil"
METHOD = "Integration over a projective pencil with isolated angular critical points"

_integral = AngularIntegral("zeta_pencil", "pencil_certificate", ENGINE, METHOD,
                            "projective pencil", "projective directions")
pencil_record = _integral.record
replay_pencil = _integral.replay
twisted_terms = _integral.twisted_terms
