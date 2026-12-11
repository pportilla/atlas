"""Parameter and return descriptions for the callable Atlas session interface.

Defaults and argument order come from the live signature. Keep accepted values,
ownership requirements and return fields here alongside the runnable help cards.
"""
from typing import NamedTuple

from engine.session_function_help import session_signature


class FunctionReference(NamedTuple):
    returns: str
    inputs: dict[str, str]


def entry(returns, **inputs):
    return FunctionReference(returns, inputs)


COMPUTE = ('Device policy. Use `"auto"` to let Atlas choose, `"cpu"` for the CPU, '
           'or `"gpu"` to request acceleration on eligible stages.')
ORDER = ('Monomial order, either `"lex"` (lexicographic) or `"grevlex"` (graded reverse '
         'lexicographic). Omission inherits an order carried by the input or uses `"grevlex"`.')
VARIABLES = ('All generators of one ring in declaration order, such as `R.coordinates`. '
             'Supply them when the other arguments are numbers and you want the result in this ring.')
POINT_COORDINATES = ('List or tuple with one rational entry per coordinate in declaration order. '
                     'Both `(1/2, 0)` and `("1/2", 0)` specify the same point.')
POINT = POINT_COORDINATES + ' The default is the origin.'
GLOBAL_IDEAL = 'Ideal in a polynomial ring over `QQ`, or its saved Gröbner basis.'
QUOTIENT_IDEAL = 'Ideal in a polynomial or quotient ring over `QQ`, or its saved Gröbner basis.'
LOCAL_IDEAL = GLOBAL_IDEAL + ' A saved local standard basis also supplies the point.'
CONE_IDEAL = LOCAL_IDEAL + ' A saved tangent cone selects its vertex.'
LOCAL_POINT = POINT_COORDINATES + ' Defaults to the origin for an ideal and to the recorded point for a saved basis.'
CONE_POINT = LOCAL_POINT + ' For a saved tangent cone, use the origin of its displacement coordinates.'
POLYNOMIAL = 'Polynomial over `QQ` or an exact rational scalar.'
IN_IDEAL_RING = 'Polynomial in the ideal’s ring or an exact rational scalar.'
QUOTIENT_OPERAND = IN_IDEAL_RING + ' For a quotient ideal, an ambient polynomial is projected into the quotient.'
EXPONENT = 'Nonnegative integer, also accepted as an unsigned decimal string. Zero gives the unit ideal.'
SERIES = ('A graded series with signed `.numerator` terms (degree and coefficient), '
          'denominator `(1-t)^denominator_power`, Krull `.dimension` and `.multiplicity`.')
BASIS = ('A quotient-basis result. When `.finite` is true, `.basis` lists polynomial representatives '
         'of a vector-space basis over `QQ` and `.dimension` is its length. Both are `None` for infinite dimension.')

DECLARATION = dict(
    order=ORDER, grading="One integer weight per variable. Defaults to zero weights.",
    names='One or more distinct coordinate names, passed as individual strings in generator order. '
          'Use letters, digits and underscores, beginning with a letter, up to 24 characters.',
    coeffs='The rational field `QQ`, a finite field `GF(q)`, or the live marked field of an algebraic factor or chart.',
    fresh='With `False`, repeated ordinary declarations in the same session reuse the parent. '
          'With `True`, create an independent ring and allow its coordinates to rebind saved names.',
)
POLYNOMIAL_OPTIONS = dict(order=ORDER, variables=VARIABLES, compute=COMPUTE)
TARGET_RING = ('Polynomial ring over `QQ` with one coordinate for each component, used when the map is given '
               'by components. Omit it with a ring map. The default is a new ring `QQ[T1, ..., Tp]`.')
MAP_COMPONENTS = ('A ring map `hom(R, S, images=...)` between polynomial rings over `QQ`, whose images are the '
                  'components in the coordinates of `S`. Alternatively, one or more map components in target '
                  'order, passed separately or as one list or tuple; they stand for the map from '
                  '`QQ[y1, ..., ym]` to their parent ring. Use one source ring over `QQ` with at least one '
                  'coordinate. All components must vanish at the origin.')
IDEAL_INPUT = dict(ideal=GLOBAL_IDEAL, compute=COMPUTE)
IDEAL_PAIR = dict(left=QUOTIENT_IDEAL, right='Ideal with the same parent ring as `left`.', compute=COMPUTE)
ORDERED_IDEALS = dict(ideal=GLOBAL_IDEAL, other_ideal='Ideal with the same parent ring and monomial order.',
                      compute=COMPUTE)
LOCAL_INPUT = dict(ideal=LOCAL_IDEAL, point=LOCAL_POINT, compute=COMPUTE)
CONE_INPUT = dict(ideal=CONE_IDEAL, point=CONE_POINT, compute=COMPUTE)
SCHEME_POINT_INPUT = dict(CONE_INPUT, point=CONE_POINT + ' All ideal generators must vanish at the point.')
HYPERSURFACE = dict(polynomial='Polynomial over `QQ` defining the hypersurface germ.',
                    point=POINT + ' The polynomial must vanish there.', **POLYNOMIAL_OPTIONS)
RESOLUTION_INPUT = dict(
    variables='For a formula string, the coordinate names or the generators of a ring, in order, such as '
              '`["x", "y"]`. Give either `variables` or `ring`, not both.',
    ring='For a formula string, the polynomial ring in which to read it. Without `variables` or `ring`, '
         'a string is read in the ring selected with `use_ring`. A polynomial already knows its ring.',
    search='`"exhaustive"` (default) continues until the result is certified or you interrupt it. '
           '`"quick"` gives the same search a time budget of 20 seconds. When the budget ends the result is '
           'inconclusive and says so; no error is raised.',
    seconds='The time budget of a quick search in seconds, a positive number such as `5` or `0.5`. Giving it '
            'makes the search a quick one. With `None` (default) a quick search has 20 seconds and an exhaustive '
            'search has no budget.',
    compute=COMPUTE + ' With `None`, resolution uses the configured backend, normally the CPU.',
)

FUNCTIONS = {
    'GF': entry('The finite coefficient field of the given order, with its degree, characteristic and ordered coordinates. '
                'An extension field also exposes its generator and monic modulus.',
                p='The order of the field, a prime power.',
                name='Name of the extension generator in polynomial expressions. Defaults to a.',
                modulus='Optional coefficients of a monic irreducible polynomial, constant first.'),
    'coordinates': entry('One polynomial generator for a single name, or an ordered tuple of generators '
                         'for multiple names. Each generator has the declared ring as its `.parent`.',
                         **DECLARATION),
    'at_primes': entry('A localization rule for the complement of the union of the primes.',
                       primes='One or more prime ideals with the same parent, or a list of them.'),
    'invert': entry('A localization rule for powers of one element.', element='The element to make invertible.'),
    'total_fractions': entry('A localization rule for all nonzerodivisors.'),
    'standardize': entry('A cached standard basis in the same live ring.', ideal='An ideal of the ring.', compute=COMPUTE),
    'ring': entry('The polynomial ring over the chosen coefficient field. A direct assignment such as `R = ring("x", "y")` also '
                  'binds its generators to `x` and `y`. Read them in order from `R.variables`.', localization='Apply this rule to a supplied base ring.', **DECLARATION),
    'use_ring': entry('The selected ring, or `None` after clearing the selection.',
                     ring='Polynomial, chart or quotient ring to select, or `None` to clear it. '
                           'The ground field `QQ` has no coordinates to select.'),
    'active_ring': entry('The selected ring, or `None` when the session has no active ring.'),
    'ring_name': entry('A saved name as a string, including an automatic name such as `"R1"`. '
                       'Returns `"QQ"` for the ground field and `None` for an unnamed ring.',
                       ring='Ring to look up, such as `f.parent`. A ring with several names gives one alias.'),
    'delete_ring': entry('A report with the removed bindings in `.names` and the Boolean `.was_active` '
                         'indicating whether the active selection was removed.',
                         ring='Ring to delete. Its dependent names are removed as well. The ground field `QQ` is permanent.'),
    'polynomial': entry('A polynomial in the selected ring, or a reduced residue class if that ring is a quotient.',
                        source='Nonempty expression string in the ring’s names, such as `"x^2 + y/2"`.',
                        ring='Ring in which to read the formula. If both `ring` and `variables` are omitted, '
                             'the active ring supplies the coordinates.',
                        variables='All generators of the parent in order. Use this in place of `ring`.'),
    'ideal': entry('An ideal with its parent, generators, inherited order, and lazy Boolean properties `.is_standard` and `.is_homogeneous`.',
                   generators='Polynomials, exact rational scalars, residue classes or local fractions, passed separately or '
                              'as one list or tuple. No generators gives the zero ideal.',
                   order='Defaults to the parent ring’s order. An explicit order must match the parent.',
                   variables='Ordered generators of the target ring. Use this in place of `ring`.',
                   ring='Ring in which to form the ideal. Polynomials and residue classes supply their own parent. '
                        'For zero generators or for numbers alone, pass the ring or select it with `use_ring`. '
                        'With `ring=K`, ambient polynomials are projected into the quotient `K`.'),
    'quotient_ring': entry('The ring of residue classes. Its `.coordinates` belong to the quotient, '
                           '`.ambient` gives the polynomial ring, and `.map` maps the '
                           'defining ideal’s parent to the quotient.',
                           ideal=QUOTIENT_IDEAL, compute=COMPUTE,
                           fresh='Set to `True` for an independent quotient. By default the same '
                                 'ideal object gives the same parent, including across compute policies.'),
    'hom': entry('A callable ring homomorphism with `.domain`, `.codomain` and ordered `.images`. '
                 'Apply it to an element of the domain to substitute all generator images simultaneously.',
                 domain='Source ring over `QQ` or a polynomial ring over `GF(q)`. Its defining relations '
                        'must vanish on the supplied images.',
                 codomain='Ring in which to evaluate the images. A chart over an algebraic coefficient field '
                          'can also serve as the target. A finite-field map fixes the common coefficient field.',
                 images='List or tuple of one target element per source generator, in declaration order. '
                        'For a quotient target, use its residue classes or rational scalars.'),
    'gcd': entry('The monic greatest common divisor as a polynomial in the common parent, or zero '
                 'when both inputs vanish.', left=POLYNOMIAL, right='Second polynomial in the same ring or a scalar.',
                 **POLYNOMIAL_OPTIONS),
    'modular_arithmetic': entry('Exact residues or bounded rational reconstructions with their modulus.',
                                action='reduce, add, subtract, multiply, divide, inverse, reconstruct, hensel or crt.',
                                values='Ordered array of integers or exact decimal integer strings.',
                                modulus='Integer modulus of at least two.', compute=COMPUTE,
                                other='Second operand array, or the polynomial coefficients for a Hensel lift, constant first.',
                                other_modulus='Second coprime modulus for CRT.',
                                field_polynomial='Monic irreducible relation for a finite extension, constant coefficient first.'),
    'matrix_analysis': entry('An exact rational matrix result with rank, determinant, pivot columns, RREF, image, '
                             'kernel, and an optional affine solution.',
                             rows='Ordered rectangular rows over QQ; rational strings are accepted.',
                             rhs='Optional right-hand side with one rational value per row.',
                             columns='Optional column count, including a matrix with no rows.',
                             compute=COMPUTE),
    'polynomial_arithmetic': entry('An exact polynomial in the common parent with an execution record.',
                                  operation='One of add, subtract, multiply, divide, power, differentiate or substitute.',
                                  polynomial='A polynomial over QQ or a marked number field, or a rational scalar.',
                                  other='Second operand for binary operations. Division requires a nonzero element of the coefficient field.',
                                  exponent='Nonnegative integer exponent for power.',
                                  variable='Declared coordinate for differentiation.',
                                  images='One simultaneous substitution image per coordinate, in declaration order.',
                                  **POLYNOMIAL_OPTIONS),
    'hensel_factors': entry('Two monic factors lifted to the squared prime modulus, preserving order and parent.',
                            polynomial='Integer polynomial monic modulo the squared prime.',
                            left='First monic factor modulo the prime.', right='Second monic factor, coprime to the first.',
                            prime='Positive prime integer.', **POLYNOMIAL_OPTIONS),
    'cancel_fraction': entry('The coprime numerator and monic denominator in the original polynomial ring.',
                             numerator=POLYNOMIAL, denominator='Nonzero polynomial in the same ring.',
                             **POLYNOMIAL_OPTIONS),
    'polynomial_division': entry('The quotient and reduced remainder as polynomials in the original ring.',
                                 dividend=POLYNOMIAL, divisor='Nonzero divisor in the same ring.',
                                 **POLYNOMIAL_OPTIONS),
    'extended_gcd': entry('The monic GCD and its two Bézout coefficients in the input ring.',
                          left=POLYNOMIAL, right='Second polynomial in the same variable over QQ.', **POLYNOMIAL_OPTIONS),
    'squarefree_factor': entry('The rational unit and one monic square-free factor per multiplicity.',
                              polynomial=POLYNOMIAL, **POLYNOMIAL_OPTIONS),
    'factor': entry('A factorization with rational `.unit` and ordered `.factors`. Each factor has a monic '
                    '`.polynomial` and positive integer `.multiplicity`.',
                    polynomial='Nonzero polynomial over `QQ` or nonzero rational scalar.', **POLYNOMIAL_OPTIONS),
    'absolute_factor': entry('An absolute factorization with rational `.unit`, ordered `.factors` and an '
                             '`.inclusion` from the input ring into the factors’ common `.ambient` ring. '
                             'Read `.ring["field"]` for the exact coefficient field.',
                             polynomial='Nonzero polynomial over `QQ` or nonzero rational scalar.', **POLYNOMIAL_OPTIONS),
    'resultant': entry('The signed resultant as a polynomial in the surviving coordinates. Its `.inclusion` '
                       'maps the result back to the original ring.', left=POLYNOMIAL,
                       right='Second polynomial in the same ring or a scalar.',
                       variable='One generator of the common ring, or its name as a string, to eliminate.',
                       **POLYNOMIAL_OPTIONS),
    'groebner': entry('A basis in the input ring. Read its `.generators`, or pass the saved basis directly '
                      'to `normal_form` and `membership`.', ideal=QUOTIENT_IDEAL, compute=COMPUTE),
    'normal_form': entry('The reduced remainder in the ideal’s parent ring, a residue class for a quotient ideal.',
                         polynomial=QUOTIENT_OPERAND, ideal=QUOTIENT_IDEAL, compute=COMPUTE),
    'membership': entry('A result with Boolean `.value`. It is true exactly when the remainder is zero.',
                        polynomial=QUOTIENT_OPERAND, ideal=QUOTIENT_IDEAL, compute=COMPUTE),
    'eliminate': entry('An ideal in the polynomial ring on the surviving coordinates. Its `.inclusion` '
                       'maps those coordinates back to the source.',
                       variables='One or more distinct generators to eliminate, or their names. '
                                 'Pass them separately or as one list or tuple.',
                       **IDEAL_INPUT),
    'intersection': entry('The ideal of polynomials belonging to both input ideals, in their common parent.',
                          **ORDERED_IDEALS),
    'quotient': entry('The colon ideal of polynomials whose product with every generator of `other_ideal` '
                      'belongs to `ideal`.', **ORDERED_IDEALS),
    'saturation': entry('The ideal of elements carried into the input ideal by multiplication by some '
                        'nonnegative power of the supplied polynomial.', polynomial=IN_IDEAL_RING, **IDEAL_INPUT),
    'ideal_sum': entry('An ideal generated by the combined generators in their common ring, with the left '
                       'ideal’s order. Also available as `I + J`.', **IDEAL_PAIR),
    'ideal_product': entry('An ideal generated by all products of a left generator and a right generator, '
                           'with the left ideal’s order. Also available as `I * J`.', **IDEAL_PAIR),
    'ideal_power': entry('The ordinary power in the input ring, also available as `I^n`.',
                         ideal=QUOTIENT_IDEAL, n=EXPONENT, compute=COMPUTE),
    'symbolic_power': entry('The intersection of the contractions of the ordinary power localized at '
                            'the minimal primes, as an ideal in the original ring.',
                            ideal='A radical ideal (including a prime ideal) in a polynomial ring over `QQ`.',
                            n=EXPONENT, compute=COMPUTE),
    'radical': entry('The ideal of all polynomials having a positive power in the input ideal, over `QQ`.',
                     **IDEAL_INPUT),
    'primary_decomposition': entry('A decomposition with one entry in `.components` for each primary '
                                   'component. Each entry pairs the ideal `.primary` with its associated `.prime`.',
                                   **IDEAL_INPUT),
    'localize': entry('A localization with its verified `.prime`, contracted ideal `.contraction`, '
                      'and optional fraction `.element`. For that fraction, read `.member` and `.unit`.',
                      ideal='Ideal to extend to the local ring. In the one-argument form, this is '
                            'the prime at which to localize and the extended ideal is zero.',
                      prime='Proper prime ideal in the same polynomial ring and order as the ideal to extend.',
                      numerator='Polynomial or scalar numerator of the fraction to test. Defaults to one '
                                'when only a denominator is supplied.',
                      denominator='Polynomial or scalar denominator outside the prime. Defaults to one '
                                  'when only a numerator is supplied.', compute=COMPUTE),
    'normalization': entry('The normalization of the reduced quotient. Each entry of `.components` '
                           'includes its prime, target relations, coordinate images, fractions and map. '
                           '`.input_reduced` records whether the original quotient was reduced.', **IDEAL_INPUT),
    'dimension': entry('A result whose integer `.value` is the dimension of the quotient (−1 for the zero ring).',
                       **IDEAL_INPUT),
    'quotient_basis': entry(BASIS, **IDEAL_INPUT),
    'multiplicity': entry('A global length with `.finite` and `.value`. The value is the vector-space '
                          'dimension over `QQ` when finite, and `None` for infinite colength.', **IDEAL_INPUT),
    'hilbert_series': entry(SERIES, ideal='An ideal homogeneous in the standard grading of a '
                            'polynomial ring over `QQ`.', compute=COMPUTE),
    'local_standard_basis': entry('A local basis with polynomial `.generators` and the selected `.point`. '
                                  'Pass the result to `local_normal_form` to reuse it.',
                                  ideal=GLOBAL_IDEAL, point=POINT, compute=COMPUTE),
    'local_normal_form': entry('A local reduction with `.remainder` and `.unit`. The unit evaluates to '
                               'one at the point, and multiplying the input by the unit gives the remainder '
                               'modulo the localized ideal. A zero remainder certifies local membership.',
                               polynomial=IN_IDEAL_RING, **LOCAL_INPUT),
    'local_quotient_basis': entry(BASIS, **LOCAL_INPUT),
    'hilbert_samuel_function': entry('A result whose `.values` are the lengths modulo the requested powers '
                                     'of the maximal ideal, with degree n corresponding to power n+1. '
                                     '`.graded_values` gives the dimensions of the graded pieces in the same order.',
                                     degrees='List or tuple of nonnegative integer degrees in the desired output order. '
                                             'Unsigned decimal strings, repeated entries and an empty list are allowed. '
                                             'Omission selects 0 through 5.',
                                     **LOCAL_INPUT),
    'hilbert_samuel_multiplicity': entry('The local Hilbert–Samuel multiplicity in `.value`, with the local '
                                         'Krull dimension in `.dimension`.', **LOCAL_INPUT),
    'tangent_cone': entry('A cone with homogeneous `.generators` in fresh displacement `.coordinates`, '
                          'together with its `.dimension` and `.multiplicity`.', **LOCAL_INPUT),
    'tangent_cone_hilbert_series': entry(SERIES, **CONE_INPUT),
    'zariski_tangent_space': entry('A tangent space with independent linear `.equations` in displacement '
                                   'coordinates, rational direction vectors in `.basis` and their `.dimension`.',
                                   **SCHEME_POINT_INPUT),
    'embedding_dimension': entry('The tangent-space dimension in `.value`, with `.ambient_dimension` '
                                 'and `.jacobian_rank`.', **SCHEME_POINT_INPUT),
    'local_dimension': entry('The local Krull dimension at a point of the scheme in `.value`.', **SCHEME_POINT_INPUT),
    'local_smoothness': entry('A smoothness result. Its Boolean `.value` compares `.local_dimension` '
                              'and `.embedding_dimension` at the point of the scheme.', **SCHEME_POINT_INPUT),
    'local_jacobian_algebra': entry('The local algebra modulo the partial derivatives. Read the derivatives '
                                    'in `.generators` and check `.finite` before using `.basis` or `.dimension`.',
                                    **HYPERSURFACE),
    'milnor_number': entry('A local length with `.finite` and `.value`, computed modulo the partial '
                           'derivatives. An infinite length has value `None`.', **HYPERSURFACE),
    'tjurina_number': entry('A local length with `.finite` and `.value`, computed modulo the equation '
                            'and its partial derivatives. An infinite length has value `None`.', **HYPERSURFACE),
    'ae_codimension': entry('When `.finite` is true, `.value` is the extended left-right codimension. False certifies '
                            'infinity. When it is `None`, inspect `.lower_bound` and `.reason`.',
                            components=MAP_COMPONENTS,
                            **POLYNOMIAL_OPTIONS),
    'ae_codimension_tm_filt': entry('When `.finite` is true, `.value` is the extended left-right codimension, '
                                    'certified at level `.jet_degree`. False certifies infinity. `.status` is '
                                    '`"finite"`, `"infinite"` or `"no_answer"`, and `.passes` lists every level tried.',
                                    components=MAP_COMPONENTS, **POLYNOMIAL_OPTIONS),
    'ae_normal_tm_filt': entry('The record of `ae_codimension_tm_filt` for the same germ. `.basis` is a tuple of '
                               'vectors with one monomial in one component, whose classes are a basis of the '
                               'normal space, so `len(r.basis)` equals `.value`. It is `None` without a finite answer.',
                               components=MAP_COMPONENTS, **POLYNOMIAL_OPTIONS),
    'pushforward_presentation': entry('A presentation with `.finite`, `.generators` in the source ring, `.matrix` '
                                      '(rows of entries in the target ring), `.relations` (its columns), '
                                      '`.fitting_ideals` and `.target`. When `.finite` is false, `.reason` says why '
                                      'and the other fields are `None`.',
                                      components=MAP_COMPONENTS, target=TARGET_RING, **POLYNOMIAL_OPTIONS),
    'fitting_ideal': entry('The Fitting ideal of that index as an ideal of the target ring. It raises an error when '
                           'the source ring is not a finitely generated module over the target ring.',
                           components=MAP_COMPONENTS,
                           index='Nonnegative integer `j` selecting `F_j`. The default is `0`.',
                           target=TARGET_RING, **POLYNOMIAL_OPTIONS),
    'ae_codimension_tm_alg': entry('When `.finite` is true, `.value` is the extended left-right codimension, '
                                   'certified at data degree `.data_degree`. `.status` is `"finite"` or '
                                   '`"no_answer"`; this method never proves infinity. Inspect `.reason`, '
                                   '`.steps` and `.phases_ms`.',
                                   components=MAP_COMPONENTS, **POLYNOMIAL_OPTIONS),
    'ae_codimension_tm_global': entry('When `.finite` and `.exact` are true, `.value` is the extended left-right '
                                      'codimension. When `.exact` is false, a finite `.value` is only an upper '
                                      'bound. `.status` is `"finite"`, `"infinite"` or `"no_answer"`, and '
                                      '`.hypotheses` records the exactness test.',
                                      components=MAP_COMPONENTS, **POLYNOMIAL_OPTIONS),
    'ae_codimension_tm_init': entry('When `.status` is `"exact"`, `.value` is the extended left-right codimension. '
                                    'For `"upper_bound"`, `.value` is `None` and `.upper_bound` bounds it. '
                                    '`"quasi_homogeneous"` carries the answer of `ae_codimension`, and '
                                    '`"not_applicable"` gives no answer. `.weights`, `.initial_codimension`, '
                                    '`.last_weight` and `.columns` describe the calculation.',
                                    components=MAP_COMPONENTS, **POLYNOMIAL_OPTIONS),
    'zoo_search': entry('A dictionary whose `ids` field lists the IDs of the matching Resolution Zoo records '
                        'in catalogue order. A blank query returns every ID.',
                        query='The monomials to look for, as text such as `"x^2, -y^2*z"` or `"x*y^2 - y^3"`, '
                              'as a rational polynomial, or as a list or tuple of either kind. Each monomial must occur '
                              'with exactly this coefficient, up to one renaming of the variables and one overall sign. '
                              'Polynomial inputs must belong to one ring.'),
    'jung_resolution': entry('A resolution `J` of the surface by Jung\'s method: the curves of its minimal good '
                             'resolution with their genera and self-intersections in `J.dual_complex.vertices`, and '
                             '`J.invariants` with the canonical cycle, $K^2$, the Euler characteristic of the '
                             'exceptional set and the geometric genus `J.geometric_genus`. The method checks its '
                             'hypotheses first and names the one that fails. '
                             '[Jung\'s method](../thematic/jung-method.md#fields-of-a-jung-resolution)',
                             polynomial='The equation $f(x,y,z)$ of a surface with an isolated singular point at the '
                                        'origin: a polynomial over `QQ` in three variables, or a formula string '
                                        'together with `variables` or `ring`.',
                             variables=RESOLUTION_INPUT['variables'], ring=RESOLUTION_INPUT['ring']),
    'localized_ring': entry('A local ring L with canonical map L.map, prime L.prime and fractions L.fraction(f,s).',
                            prime='A prime ideal in a polynomial ring over QQ or a finite field.',
                            modulo='An optional defining ideal contained in the prime, in the same ambient ring.'),
    'verify_resolution': entry('A verification report with status, chart count, mode, base field and incidence status.',
                               resolution='A global affine ideal or finite-field hypersurface resolution, or its saved record.'),
    'resolve': entry('A resolution `Z`. For an ideal, inspect `Z.ideal`, `Z.scope` and `Z.charts`. For a polynomial over `QQ`, read the zeta functions as `Z.topological_zeta.expression` and '
                     '`Z.monodromy_zeta.expression`, the poles as `Z.topological_zeta.poles` and the pole check as '
                     '`Z.monodromy_check`. The geometry is in `Z.charts`, `Z.divisors`, `Z.branches` and '
                     '`Z.dual_complex`, and the input in `Z.polynomial` and `Z.coordinates`. `Z.status` is '
                     '`"resolved"` once the resolution is certified and `"inconclusive"` when the time budget of a '
                     'quick search ended first; `Z.budget` then gives the seconds used and the last stage of '
                     'the search. `Z.record` is the complete record. '
                     '[Every field of a resolution](resolution-values.md#the-resolution)',
                     scope='The geometric domain, `at_prime`, `global_affine`, or `germ_at_origin`.',
                     prime='A prime ideal containing the source ideal in the same live ring, or its localization. A local ideal supplies its own prime.',
                     polynomial='An affine ideal, an ideal in a local ring, or a hypersurface equation vanishing at the origin. An ideal must define a reduced, equidimensional scheme on its specified domain. For a formula string, supply its ring or coordinates, '
                                'or use the active ring. Move another rational point to the origin with a ring map first.',
                     mode='`"embedded"` (default) makes the total transform a divisor with simple normal crossings and '
                          'records the multiplicity of every component. `"intrinsic"` resolves the reduced hypersurface '
                          'itself.',
                     method='`"auto"` (default) chooses the construction. `"weighted"` uses embedded weighted blowups '
                            'in 1–16 variables. If the weighted engine declines, an exhaustive search continues with '
                            'ordinary embedded resolution and records the reason in `Z.record["weighted_attempt"]`. '
                            '`"jung"` resolves a surface in three variables by Jung\'s method after checking that it '
                            'applies; its mode defaults to `"intrinsic"`.',
                     monodromy='Over `QQ`, `True` computes the topological and monodromy zeta functions during the call. With '
                               '`False` (default) they are computed the first time you read `Z.topological_zeta`, '
                               '`Z.monodromy_zeta` or `Z.monodromy_check`.',
                     **RESOLUTION_INPUT),
    'recompute_dual_complex': entry('A dual complex rebuilt from the charts alone. Its `.vertices` are the '
                                    'divisors of the supplied resolution, `.cells` lists the components of their '
                                    'intersections and `.status` is `"complete"` when every incidence is certified. '
                                    '[Dual complex](resolution-values.md#dual-complex)',
                                    resolution='A resolution returned by `resolve`. Its charts supply the incidences.'),
    'dual_complex': entry('The same complex as `recompute_dual_complex`, as a plain dictionary with `vertices`, '
                          '`cells` and `status`. Use `recompute_dual_complex` for vertices linked to the divisors.',
                          resolution='A resolution returned by `resolve`.'),
    'monodromy_check': entry('A pole check `P`. `P.status` is `"verified"` when every pole of the topological '
                             'zeta function has a monodromy eigenvalue witness at or near the origin, `"refuted"` '
                             'when an exhaustive check finds a pole whose eigenvalue is absent, and `"unresolved"` or '
                             '`"inconclusive"` when a quick check stops early. `P.poles` gives each pole with its '
                             '`eigenvalue_order` and `witness`. `P.topological_zeta`, `P.monodromy_zeta` and '
                             '`P.resolution` hold the zeta functions and the resolution used. '
                             '[Every field of a pole check](resolution-values.md#pole-check)',
                             polynomial='The equation of a hypersurface germ at the origin, as a polynomial over '
                                        '`QQ` or a formula string, or a resolution returned by `resolve`.',
                             check_isolation='`True` also computes the local Milnor number when a quick check is '
                                             'unresolved or an exhaustive check is refuted, and reports it in '
                                             '`P.milnor_number`.',
                             **RESOLUTION_INPUT),
    'jacobian_ring': entry('A Jacobian ring `J` owned by the parent of the polynomial. `J.smooth` and `J.smoothness` give '
                           'the decision and its evidence, `J.hodge_pieces` the primitive Hodge numbers, `J.piece(k)` a '
                           'graded piece, `J.element(P)` the class of a polynomial and `J.polarization` the class '
                           '$\\theta^{n/2}$. [Fields](cohomology.md#prepare-a-jacobian-ring)',
                           polynomial='A nonzero homogeneous polynomial over `QQ` of degree at least two in a polynomial '
                                      'ring with at least two coordinates.',
                           seconds='Optional positive time budget for the native preparation, in seconds.',
                           compute=COMPUTE),
    'multiplication_map': entry('A multiplication map `M` with `.shape`, `.source_degree`, `.target_degree`, the '
                                '`.multiplier_degree`, the certified `.rank` and `.nullity`, the `.kernel` as classes '
                                'of the source degree, the rational `.matrix` and the `.rank_certificate`. '
                                '`M.record` lists the evidence computed so far.',
                                ring='A Jacobian ring returned by `jacobian_ring`.',
                                multiplier='A homogeneous polynomial in the ring of the hypersurface, a rational scalar, '
                                           'or a class of the same Jacobian ring, which keeps its degree when it is '
                                           'zero. An untyped zero has degree 0.',
                                source_degree='The integer degree of the source piece.'),
    'complete_intersection_cycle': entry('An algebraic class `Z` with the cycle `.degree`, the coefficient `.ambient` of '
                                         '$\\theta^{n/2}$, the raw `.determinant`, the normalized `.primitive` class, '
                                         'the `.hypotheses` with their evidence and the `.convention`. Classes of one '
                                         'Jacobian ring can be added, subtracted and multiplied by rationals.',
                                         ring='A Jacobian ring of a smooth hypersurface of even dimension 2p.',
                                         equations='The p+1 homogeneous equations f_i of positive degree, as polynomials '
                                                   'of the ring of the hypersurface.',
                                         cofactors='The p+1 cofactors g_i, each zero or homogeneous of degree d - deg f_i, '
                                                   'with F = f_1 g_1 + ... + f_{p+1} g_{p+1}.'),
    'intersection_number': entry('An intersection number `N` with the rational `.value`, the `.socle_coefficient` c, '
                                 'the `.evidence` and, on request, the `.certificate`.',
                                 left='A class of a Jacobian ring: a complete intersection cycle, `J.polarization` or a '
                                      'rational combination of them.',
                                 right='A class of the same Jacobian ring.',
                                 certificate='With `True`, also compute cofactors that prove the quotient identity.'),
    'class_relations': entry('Relations `R` with the span dimension `.rank`, the rational `.relations`, the '
                             '`.kernel_certificate` and, on request, the `.relation_certificates`.',
                             classes='A nonempty list of classes of one Jacobian ring.',
                             certificate='With `True`, also compute cofactors for each relation.'),
    'verify_certificate': entry('A check with `.valid` (the certificate is well formed and its identity holds), the '
                                'certificate `.kind`, the `.reason` when it fails, the `.status` (`invalid`, '
                                '`conditional`, `established` or `premise_failed`), `.established`, the `.scope` of '
                                'the claim and the `.hypotheses`, each premise with the subject it concerns and its status.',
                                certificate='A certificate record such as `N.certificate`, `M.rank_certificate` or '
                                            '`R.kernel_certificate`, or its JSON text.',
                                geometric='With `True`, also recheck natively the smoothness of the hypersurface and, '
                                          'for each cycle, the complete intersection and reducedness premises.',
                                seconds='Optional positive time budget for the native check, in seconds. When it '
                                        'expires the call fails with a resource limit and gives no verdict.'),
    'print': entry('Writes text and returns `None`.',
                   args='Zero or more values in display order.', sep='Text placed between values.',
                   end='Text written after the final value, normally a newline.',
                   file='Use `None` for the session’s standard output.',
                   flush='Set to `True` to flush the output stream immediately.'),
    'len': entry('An integer count.', obj='A sequence, mapping or other value with a length, '
                 'such as `I.generators`. Pass it positionally.'),
    'print_json': entry('Writes one JSON object followed by a newline and returns `None`.',
                        fields='Keyword arguments giving field names and serializable values, '
                               'such as `print_json(length=2)`. Exact rationals export as strings.'),
    'algebra_request': entry('The structured value for the requested operation, reconstructed in a fresh '
                             'coordinate space for this request.', source='JSON string specifying an algebra '
                             'operation, its ordered ring and its operands.'),
}


def reference_for(name, function):
    """Require descriptions for exactly the arguments the session accepts, in signature order."""
    data = FUNCTIONS[name]
    parameters = session_signature(function).parameters
    if difference := parameters.keys() ^ data.inputs.keys():
        raise ValueError(f"Update the descriptions of {name} parameters: {sorted(difference)}")
    return [(key, data.inputs[key]) for key in parameters], data.returns
