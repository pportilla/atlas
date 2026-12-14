"""Certify owned affine charts, including implicit equations and number fields."""


def native_general_outputs(record, serialized_charts, *, complex=True, intrinsic=False, integrals=True,
                           factor_fibre=False, canonical_cover=False, canonical_steps=(), live_charts=None):
    """Use charts already in memory when available, otherwise decode the saved cover.

    An intrinsic model can be smooth before the total transform crosses
    normally. In that case certify the intrinsic result alone and leave
    the requested integrals to a separate embedded model.
    """
    from .atlas import from_json, outputs
    from .local_blowups import GiveUp
    charts = live_charts if live_charts is not None else from_json(serialized_charts, native=True)
    def check(with_integrals):
        return outputs(charts, len(record["variables"]), complex, intrinsic=intrinsic, integrals=with_integrals,
                       factor_fibre=factor_fibre, canonical_cover=canonical_cover, canonical_steps=canonical_steps)

    try:
        return check(integrals)
    except GiveUp:
        if not (intrinsic and integrals):
            raise
        return check(False)
