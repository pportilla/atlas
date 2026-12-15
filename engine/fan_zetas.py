"""Present and replay an integral on a common Newton fan."""
from .angular_zetas import AngularIntegral

ENGINE = "newton-factors"
METHOD = "Integration on a common Newton fan with transverse face equations"

_integral = AngularIntegral("zeta_fan", "fan_certificate", ENGINE, METHOD,
                            "Newton fan", "a common Newton fan")
fan_record = _integral.record
replay_fan = _integral.replay
twisted_terms = _integral.twisted_terms
