# How Atlas resolves a hypersurface germ

This chapter explains what happens inside `resolve`: how Atlas chooses a
modification, how it builds and checks the charts, and what a saved record
certifies. You do not need it to compute a resolution or its zeta functions.
For that, start with [Resolution, zeta functions and monodromy](../reference/resolution.md).
Read on when you want to know why a resolution has the form it has, why a quick
search ended inconclusive, or exactly what a record proves.

An embedded resolution gives a map under which the hypersurface and the
exceptional divisors have normal crossings over the origin. There are often
several ways to obtain such a map. For example, the plane cusp takes three
ordinary point blowups, while a hypersurface with a suitable Newton polyhedron
can be resolved directly from a fan. After choosing a modification, Atlas
checks the equations on its charts. [Work through the cusp](../tutorial/resolving-a-cusp.md)

```mermaid
flowchart TD
    F["Hypersurface germ at the origin"] --> M["Choose a modification"]
    M --> C["Construct charts and pull back the equation"]
    C --> V["Check smoothness and crossings over the origin"]
    V -->|more blowups needed| M
    V -->|certified| D["Identify exceptional components and their intersections"]
    D -->|zetas requested| Z["Compute divisor orders and Euler characteristics on the origin fibre"]
    Z -->|missing evidence| M
    Z -->|certified| R["Evaluate the requested zeta formulas"]
```

This chapter describes `method="auto"`, the default at the prompt, in scripts,
on the command line and over HTTP. Its `charts` field describes the maps, and
its `atlas` field describes the regions used to check them and count
intersections. For a resolution by weighted blowups on quotient charts, use
`method="weighted"`. That method has its own certificate and output fields.
[Resolution records](resolution-records.md) · [Weighted resolution](weighted-resolution.md)

With `method="jung"` (`--method jung`), Atlas skips this choice for a
surface in three variables. It checks the request (intrinsic mode, no zeta
functions) and then runs Jung's method, which verifies its own hypotheses on
the surface before it uses them. [Jung's method](jung-method.md#resolve-with-method-jung) · [Dispatcher](../../engine/resolve.py) · [Jung resolver](../../native/jung.cpp)

## How Atlas chooses a modification

The input consists of a nonzero rational polynomial vanishing at the origin,
the ordered coordinates, and a choice of embedded or intrinsic resolution.
A particular family often admits a short construction. If its hypotheses
fail, the search moves on to a more general method. Any candidate must still
supply the charts and satisfy the checks for the requested mode.

The two schedules share the same geometric checks. A [quick search](#quick-search)
has a time budget of 20 seconds unless you name another. An
[exhaustive search](#exhaustive-search) can run several methods concurrently
and retry undecided candidates with more time. A bounded
attempt that Atlas makes inside another computation can still end early. Its
diagnostic names a singular tangent direction that made the ordinary blowup
test decline, the outcome of the Newton and successive blowup searches, the
reason the smooth-centre rules gave, and how many candidate certificates the
general search rejected or left undecided.

### Structured inputs

| Geometry of the input | Construction |
| --- | --- |
| Smooth germ, or an embedded divisor already having simple normal crossings | The identity suffices. Atlas recognizes coordinate powers times a unit, and its bounded factorization test recognizes smooth rational branches with independent differentials. For eligible equations in two active coordinates it also verifies two transverse conjugate branches over a quadratic field, including cylinders in up to eight ambient coordinates. [Conjugate plane branches](../../engine/plane_identity.py) |
| Singular plane curve | Blow up points and follow the branches through the new charts until the requested crossings hold. [Plane blowups](../../native/plane.cpp) |
| A-series surface singularity | Try the chain of surface charts before the ordinary-point test. [Surface chains](../../native/chain.cpp) |
| Smooth projectivized tangent cone | Try the ordinary blowup of the origin. [Ordinary points](../../native/ordinary.cpp) |
| Several factors with smooth transverse projective tangent hypersurfaces | Check the incident gradients at every projective direction. One point blowup resolves the embedded divisor and preserves the weights of its factors. [Projective tangent certificate](../../native/resolution-algorithms.md#transverse-projective-tangent-hypersurfaces) |
| Diagonal surface or binomial | Try a fan adapted to the diagonal surface, or coordinate blowups for the binomial. [Diagonal surface fans](../../native/toricfan.cpp) · [Binomial charts](../../native/binomial_fan.cpp) |
| Central arrangement of four to twelve distinct rational planes spanning three coordinates | Blow up the origin. Its exceptional plane carries the projective line arrangement. Embedded mode accepts repeated planes and sums their weights along each centre. Blow up the strict intersection lines whose directions have at least three distinct incident planes. Intrinsic mode also separates each pair meeting at an ordinary double direction. [Arrangement charts and incidence](../../native/plane_arrangement.cpp) |
| Central arrangement of up to twelve distinct rational hyperplanes whose normals span four to eight coordinates | Blow up the origin and the strict transforms of the flats of a building set in order of increasing dimension. Embedded mode uses the irreducible flats and retains the original weights. Intrinsic mode requires reduced input and uses every flat of rank at least two so that the hyperplanes become disjoint smooth sheets. Each chart has coordinates adapted to a nested set of these flats. The dual complex is the nested set complex, and the Euler characteristics of the strata come from Möbius functions of the intersection lattice. In embedded mode Atlas keeps the regular Newton fan when it needs no more charts. Larger models decline. [Wonderful model charts](../../native/hyperplane_arrangement.cpp) · [Method](../../native/resolution-algorithms.md#central-hyperplane-arrangements) |

A surface can have a diagonal Newton face in nonlinear coordinates. For
`(x+y*z)^2+y^5+z^5`, the solver completes the square and uses the fan of
`X^2+y^5+z^5`. Each displayed chart composes its fan projection with
`x=X-y*z`. The certificate stores the coordinate and its polynomial offset
in `coordinate_translation`. Replay derives the offset again from the input
equation and verifies the projections. A nonlinear offset can include linear
terms, provided it vanishes at the origin. The translation has Jacobian
determinant one, so it preserves the origin fibre and volume orders.
Both surfaces and threefolds can use a nondiagonal
regular fan after this substitution, as for `(x-y*z)^2+y^2*(y^3+z^5)`
and `(x-y*z-t^2)^2+y^3+z^4+t^7`.
On a cyclic surface cover, a square-free decomposition of the ramification
polynomial can also expose a repeated graph `y=h(z)` through the origin.
A bounded substitution straightens this graph before fan verification. Atlas
checks the adapted fan and its intrinsic sections, then composes its chart
maps with the translation to the original coordinates. For an embedded
divisor with repeated factors, Atlas derives the translation from its reduced
support and computes the original factors' orders on those charts. A translated fan's
rays and exponents refer to its adapted coordinates. Its certificate lists
the exceptional boundary images in the input coordinates under
`boundary_image_ideals` and their adapted coordinate ideals under
`adapted_boundary_image_coordinate_ideals`. In older translated archives
`boundary_image_coordinate_ideals` gives the adapted ideals.
[Quadratic candidates](../../native/resolution_candidate.cpp)

A singular direction of the tangent cone rules out the ordinary-point criterion.
For example, $xyz(x+y+z)$ has a singular tangent direction $[1:0:0]$.
One blowup gives an embedded resolution. The four projective lines have
only transverse double intersections, and the exceptional plane supplies the
third transverse component there. [Four-line resolution](https://github.com/pportilla/resolution-zoo/blob/main/records/cone-four-lines.json)

For $xyz(x+y)$, three planes meet along the $z$-axis. After blowing up the
origin, the solver blows up the strict transform of that axis. The three
planes then meet its exceptional divisor at distinct directions.
[Four planes with a triple line](https://github.com/pportilla/resolution-zoo/blob/main/records/cone-d4-quartic.json)

In four or more coordinates the same idea uses the wonderful model of De
Concini and Procesi. For an intrinsic resolution of $xyzt(x+y)$, Atlas blows
up the origin, the five lines where three or four of the hyperplanes meet,
and then the eight planes where two or three meet. The strict transforms of
the five hyperplanes become disjoint, and 69 charts with adapted coordinates
cover the fibre over the origin. In embedded mode the irreducible flats
suffice: the origin and the plane $x=y=0$. There the regular Newton fan needs
only two charts, so Atlas keeps it.

Before committing to point blowups, Atlas classifies the defects on all
orbits of the candidate fan. A curve of defects rules out isolated point
repairs on that fan. The Newton method then declines, or continues with
blowups over the whole atlas when the search asks for them
([When the Newton method does not apply](#when-the-newton-method-does-not-apply)).
For intrinsic resolution, if isolated repairs remain,
the solver first tests whether a regular monomial modification already has
a smooth strict transform with a certified exceptional complex. Repaired
affine charts over rational points retain their certified maps to the parent
Newton charts. These maps let the verifier check the parent and child
projections separately when gluing their exceptional components.

An isolated defect can also lie on a curve of singular points of the strict
transform that crosses the fibre there. The blowups over that point alone
need not end, while the curve is a smooth centre for the whole atlas. Atlas
therefore asks whether such a curve passes through the points, with a tenth
of the time of the repairs and 2 seconds at most. A question that takes
longer leaves the point blowups all of their time. If a curve does pass,
the point blowups keep half of the time and 10 seconds at most, and when
they give up the blowups start again over the whole atlas. The image of
$(s,t)\mapsto(s^2,t^3,(s+t)^5)$ is a surface of degree 15 with eleven
conjugate curves of singular points across the fibre of its Newton
modification. One blowup of their union completes its resolution.
[Repairs](../../engine/newton_repair.py) · [Curve through a point](../../native/resolution-algorithms.md#the-locus-of-maximal-order-near-the-fibre) · [Tests](../../tests/test_curve_repairs.py)

A repair centre can contain several geometric points conjugate over the
rationals. Atlas follows each point through the repair charts and uses those
labels on intersections of exceptional divisors. For the Hesse triangle
with a quartic perturbation this gives one arm of the embedded tree for each
of the three nodes. For the cone over two tangent conics it gives one set
of exceptional divisors over each of their two points of tangency.
When several components have no independent root name, their numbering
uses the verified chart maps, divisor ideals and parent charts. Permuting
the saved affine charts preserves those labels.
[Hesse triangle](https://github.com/pportilla/resolution-zoo/blob/main/records/hesse-triangle-quartic.json) · [Two tangent conics](https://github.com/pportilla/resolution-zoo/blob/main/records/quartic-face-plus.json)

The fast ordinary-point engine accepts two to eight variables, at most 4,096
expanded terms and total degree at most 128. Outside that range a nonzero
linear part can still certify a smooth germ, and the general ideal search
accepts arbitrary finite ambient dimension. After reaching a plane worker limit in
exhaustive search the solver skips the binomial shortcut. For a repeated
input factor, embedded mode can resolve the reduced support and recover the
original multiplicities from its transforms. Intrinsic mode requires a
reduced germ. Atlas checks whether the quotient by the squarefree part is
a unit at the origin, so repeated factors away from the germ are allowed.
The stopping test depends on the mode. For the cusp cylinder
$y^2-x^3=0$ in three-space, one ordinary blowup along the singular line
makes the strict transform smooth. Embedded resolution takes three ordinary
blowups to give the total divisor simple normal crossings.
[Dispatch and size checks](../../engine/resolve.py) · [Binomial charts](../../native/binomial_fan.cpp) · [Recovering multiplicities](../../engine/weighted_record.py)

### Coordinates adapted to the singular locus

A Newton fan is certified only if every exceptional ray maps into the
singular locus and every face on a stratum over the origin is nondegenerate.
Both conditions depend on the coordinates. Take $x^2y+z^2+t^3+u^4$, which
is singular along the $y$-axis. Its Newton polyhedron has the facet normal
$(0,12,6,4,3)$, and a fan with this ray modifies the $x$-axis. The $x$-axis
lies on the hypersurface because no monomial is a power of $x$, but its
points away from the origin are smooth. The substitution $y=Y+x$ gives
$x^3+x^2Y+z^2+t^3+u^4$. The only boundary ray left is $(6,0,6,4,3)$, over
the singular $y$-axis, and every face is nondegenerate.

In general, let $L$ be a coordinate subspace with free coordinates $x_I$
that lies on the hypersurface and outside its singular locus. The equation
then has terms $x_j\,n(x_I)$ with $j\notin I$, and Atlas substitutes
$x_j=X_j+\bigl(\prod_{i\in I}x_i\bigr)^k$. This fixes every coordinate
subspace that does not contain $L$, in particular those of the singular
locus, and the new terms $n(x_I)\prod x_i^k$ take $L$ off the hypersurface.
The exponent $k$ is the least one for which the new terms have larger value
than the old ones on every normal of the polyhedron that does not vanish on
$x_I$, so that the polyhedron changes only towards $L$. A smaller $k$ with
equality on some normal is also proposed. The image
of a boundary ray can contain smaller coordinate subspaces that also leave
the singular locus. Atlas takes the least ones, in order of dimension, since
a subspace that contains a treated one has left the hypersurface with it.
For $xyz+t^2+u^3$, singular along three axes, three steps adapt $z$, $y$
and $x$ in turn, starting with $z=Z+xy$.

The second step concerns a degenerate face whose polynomial has a factor
$c\,x_j+m$, where $m$ does not involve $x_j$. A repeated factor makes the
face singular along its zeros, and two factors make it singular where both
vanish. The substitution $x_j=X_j-m/c$ makes the factor a coordinate, whose
zeros lie outside the torus. For $t^4+u^4+y^3+z^3+x^2+2xy+y^2$ the face
$(x+y)^2$ gives $x=X-y$ and the Brieskorn–Pham germ $X^2+y^3+z^3+t^4+u^4$.

A substitution of the first kind can bring a singular point of a face into
its torus: in $x(x+y-z^2)$ the step $x=X+y$ gives $(X+y)(X+2y-z^2)$, whose
factors meet. The search therefore goes depth first. From each frame it
tries first the step that leaves the fewest degenerate faces, and it returns
to the other steps at a dead end. It stops at the first frame whose fan has
neither obstruction, after at most twelve steps on a path, 64 frames and
eight seconds.

Each step is a triangular automorphism of affine space that fixes the origin
and has Jacobian determinant one, so the composite preserves the origin
fibre and the orders of the volume form. From four variables on the search
is part of the Newton method and runs after its linear frames and their
point repairs have declined, so that a germ they resolve keeps that
resolution. In three variables the blowups from the origin come first, and a quick
search asks for adapted coordinates after them: on these germs the blowups
take under a second and give the smaller model, as the single blowup of the
sheared cusp cylinder [below](#where-the-resolution-decisions-run). The fan
and its charts are then verified in the adapted
coordinates, and every chart map is composed with the steps. The certificate
lists them in order under `coordinate_translation.steps`, with the adapted
equation in `adapted_polynomial`: the first step is substituted into the
input equation first. Replay checks that each offset avoids its own
coordinate and vanishes at the origin, computes the adapted equation again,
undoes the steps on every chart map and verifies the fan.
[Frame search](../../engine/newton_frames.py) · [Substitutions](../../native/resolution_candidate.cpp) · [Tests](../../tests/test_newton_frames.py)

A frame of this kind does not exist for every germ. A face can be degenerate
along a subvariety of its torus that no substitution straightens, as for
$(x^3-y^4)^2+z^2+t^3+u^3$, and the singular locus can have more components
through the origin than there are coordinate subspaces to hold them.

### When the Newton method does not apply

The Newton method tries its constructions one after another: a fan of
hyperplanes, the fan of the input with its boundary rays, monomial ideals,
linear frames with point repairs, and from four variables on adapted
coordinates. A construction that
declines, reaches a budget or has its charts rejected leaves its reason in
`diagnostic.newton_declines` and the next one runs. Nothing it built is kept.
When none applies the germ goes to the smooth-centre rules, the safe method
of a [quick search](#quick-search), and a proposal that the verifier rejects
is replaced by theirs in the same way. The reasons appear in a result only
when a bounded attempt ends without an atlas. The point repairs have the
20% share of the quick budget, four seconds by default. A fan is bounded by the
memory that its charts need. [Constructions](../../engine/newton_backend.py) · [Dispatch](../../engine/resolve.py)

One construction continues where the point repairs decline. When a
degenerate orbit of a fan carries a curve of singular points of the strict
transform, the smooth-centre rules can run over all the charts of the fan
at once. The modification has already separated branches of the singular
locus, and a curve that crosses several charts is one centre for all of
them. The maximal order rule goes first and the complete rule follows. A
chart of the fan stays for its points off the centres, which are removed
from it, and the charts of the blowups own the points over them. The record
is one of the Newton method. Its steps list each centre removed from a
chart of the fan with `points` equal to 0, and the first of them lists the
blowups. The rules started at the origin remain the first choice. A
[quick search](#quick-search) tries the blowups over the atlas for a
surface after the first turns of those rules, and in an
[exhaustive search](#exhaustive-search) their record waits for the other
workers. A surface of degree 18 with two curves of singular points through
the origin occupies the rules started at the origin for minutes. Over the
23 charts of its Newton modification the same rules end after 58 blowups,
and the dual complex has 71 vertices, 176 edges and 106 triangles.
[Blowups over an atlas](../../engine/newton_repair.py) · [Tests](../../tests/test_newton_atlas_lane.py) · [Timings](../developer/perf-log-resolve.md#surfaces-with-curves-of-singular-points)

### Bounded centre proofs

A natural centre to try is the reduced singular locus. Consider
$f=A^2-TB^2$, where $A=x+y+z$, $B=x-y$ and $T=z$. In these linear
coordinates the Jacobian ideal is $(A,TB,B^2)$, whose radical $(A,B)$ defines
a line. Blowing up this line gives two charts.

| Chart | Pullback of $f$ | Strict transform |
| --- | --- | --- |
| $A=Bu$ | $B^2(u^2-T)$ | $u^2=T$ |
| $B=Av$ | $A^2(1-Tv^2)$ | $Tv^2=1$ |

The equations agree on the overlap $uv=1$. In the first chart $B$ is a
coordinate independent of $u,T$, so the smooth strict transform crosses the
exceptional divisor $B=0$ transversely. In the second, $A$ plays the same
role. Compare $(y-x^2)^2-z^5$. Its reduced singular locus is also smooth,
but on the blowup chart $y-x^2=zu$ the strict equation is still the cusp
$u^2=z^3$. Here a further modification is needed. [Centre and chart calculations](../../native/ideal.cpp)

Both search policies can try this construction for inputs in three to eight
variables with four to 128 terms. The reduced Jacobian locus must be a smooth
complete intersection through the origin, of positive dimension and
codimension at least two. Atlas saturates each chart by its pivot before
checking the transforms. An embedded polynomial-graph centre can directly
certify a single exceptional divisor. Other presentations and intrinsic
requests require component analysis. This trial has a 100 ms budget.
[Candidate limits](../../engine/reduced_centre.py) · [Component analysis](../../engine/general_resolution.py)

Exhaustive search also tries two cheaper embedded proofs first. A small fan
may certify the first monomial ideal candidate. For a pencil $H(x,y)+zK(x,y)$
of binary homogeneous forms of equal degree 2–15, the second shortcut applies
when $H$ is a multiple of a power of a noncoordinate rational linear form
and $K$ is nonzero at its projective root. After ruling out the preceding
Newton candidates, the verifier tests the identity, origin and coordinate-line
centres in order. The shortcut succeeds when only the third centre works.
[Bounded trials](../../engine/newton_trials.py) · [Pencil test](../../native/resolution_candidate.cpp)

### Quick search

`--quick` gives the search a time budget. Atlas tries the fast methods
first. If they decline, the smooth-centre rules take turns. If all those
rules decline, the search continues with projective ideal blowups.
The default budget is 20 seconds. `--seconds N` names another and implies
`--quick`. The session functions take `seconds=N` and an HTTP request takes
`"seconds": N`.

When the budget ends, the process of the search is stopped and the answer is
a normal record. It says how long the search ran and what it was doing:

```json
{
  "status": "inconclusive",
  "can_search": true,
  "summary": "Not resolved within 20 seconds.",
  "budget": {
    "seconds": 20,
    "elapsed_seconds": 20,
    "expired": true,
    "stage": "Blowing up centre B7 (order method)",
    "blowups": 6
  },
  "diagnostic": {
    "code": "budget_expired",
    "description": "Not resolved within 20 seconds. Stopped while blowing up centre B7 (order method), after 6 blowups."
  }
}
```

`status` and `can_search` are those of every answer without a certified
resolution. `budget.stage` is the stage that the search reported last, and
`budget.blowups` the number of blowups it had made when the stage counts
them. The record has no charts and no reason of a method. On the command
line the answer is one line and the exit code is 3, which means not
finished:

```text
Not resolved within 20 seconds. Stopped while blowing up centre B7 (order method), after 6 blowups. Run without --quick to continue the search.
```

A quick search also reads an input of bounded size. An input beyond those
limits gets the same kind of record before any search, with
`diagnostic.code` equal to `"input_limit"`.
[Budget and record](../../engine/quick_budget.py) · [Command line](../reference/command-line.md#resolve-a-germ)

Several fast methods use a share of the budget to leave time for fallback
methods and verification. A short budget can expire during any stage.

| Limit | Share of the budget | With 20 seconds |
| --- | --- | --- |
| Point repairs of the Newton method, over all its coordinate choices | 20% | 4 s |
| The five centres of the repeated-tangent rule (four to eight variables) | 25% | 5 s |
| First turn of each smooth-centre rule; the turns double | 25% | 5 s |
| For a surface, opening round before the blowups over the Newton atlas | 25% shared across the rules, at most 5 seconds per rule | 5 s in total |
| Blowups over the Newton atlas of a surface, once, after those turns | as long as the second round of the rules, cut by the budget | what is left |
| Kept for the smooth-centre rules when the verification of an unverified first proposal has not finished | 45% | from 11 s on |
| Optional search for nearby strata, after the zeta functions | 15% | 3 s |
| Weighted construction, and again its certificate (`--method weighted`) | 25% | 5 s |
| Kept at the end for writing the answer | 1.5 s | 1.5 s |

The shares come from measurements. In a screen of 2,000 fourfolds and
fivefolds with 50 seconds for each germ, 57% of the embedded steps that
finished took at most 1 second, 79% at most 5, 86% at most 10 and 94% at
most 20. Nine certified records in ten came from the Newton method, with
medians of 0.6 and 1.3 seconds for its two kinds of record, and 34 of the 36
records of the smooth-centre rules needed at most 5 blowups. A sample of 114
germs of that screen, whose steps had taken 2 to 50 seconds or had not
finished, was then run with a budget of 20 seconds under six settings of
the shares: 20% to 60% for the point repairs, 15% to 30% for the first
turn, 25% to 50% kept for the smooth-centre rules. Between 84 and 86 of the
114 finished under each of the three settings that ran the whole sample, and
two runs with the same shares differ by as much: the time of one germ
varies by a second in the median.
No germ needed more than 4 seconds of point repairs, while a germ that a
later construction or the smooth-centre rules resolve waits for that limit.
One germ took 4.9, 7.8 and 13.0 seconds with 20%, 35% and 60%. Hence the
small share of the point repairs. None of the 24 germs that the screen had
not finished in 50 seconds finished in 20.

When the fast methods do not apply or decline, the smooth-centre rules
described below are the safe method, in three to eight variables. They
have no deadline of their own and no budget of charts, and the complete rule
has no limit of stages. The rules take turns, and each continues from the
blowup it had reached, so no rule loses its work to another. A turn can run
over: the check of crossings at the start of a stage and parts of the
invariant do not read the deadline yet. A rule leaves only when it stops for
a reason of its own: the maximal order rule and the short rule are not
guaranteed to end and have guards, and a reason of the complete rule is a
defect of its implementation. The last rule left runs without turns. Each
reason is shown in the progress of the request, and a bounded attempt
returns it in `diagnostic.canonical_reason`. When every rule has left, the
search continues with projective ideal blowups, which return only with a
certificate.

For a surface the rules pause once between their turns. When each rule has
had a turn and none has answered, the same rules run over the atlas of a
regular Newton modification of the germ
([When the Newton method does not apply](#when-the-newton-method-does-not-apply)).
The rules share one opening turn equally, with a cap of 5 seconds per rule.
In a 20-second search the three rules each get about 1.67 seconds before
the pause. Each gets a full turn of 25% of the budget after it. The blowups over
the atlas may take as long as the second round of the rules would, which
for three rules is more than the budget, so the budget of the request is
what bounds them. Their record is a proposal of the Newton method. The search
verifies it by replaying the blowups from the saved atlas, and if the
verifier rejects it, the rules started at the origin run again without the
pause. For timings and the checks on curves meeting the exceptional fibre,
see the [resolution performance log](../developer/perf-log-resolve.md#singular-curves-at-a-double-point).
[Atlas step](../../engine/origin_backend.py) · [Turns](../../engine/local_blowups.py)

The same holds for the outputs. A resolved record whose dual complex is
partial, or which lacks a requested zeta function, is not the answer of a
quick search: the search continues as above. In intrinsic mode the
smooth-centre rules first go on to total normal crossings, which gives the
exceptional complex on the smooth strict transform.

A fast method can also stop on an internal error. A quick search continues
with the safe method, and an exhaustive solve can go straight to projective
certification. The replacement answer records the defect in `defects` with
the method and message. A bounded attempt still propagates an internal
error outside the Newton method.

When the verifier rejects the charts that a faster method proposed, the
smooth-centre rules make their own proposal, whose charts are verified in
the same way. Verifying a proposal replays its blowups, which can take
longer than constructing them, so the first verification must finish while
45% of the budget remains, and then the smooth-centre rules
take over. Once no such time is left, a verification runs to its end.
[Newton modifications](../../engine/newton_backend.py) · [Origin blowups](../../engine/origin_backend.py) · [Quick fallback](../../engine/resolve.py) · [Ideal search](../../engine/general_resolution.py)

Atlas also solves smaller problems inside a computation, such as the zeta
function of a transverse germ for a nearby stratum. These are bounded
attempts (`bounded` in the request). They have fixed limits in place of a
budget: 20 seconds for the Newton point repairs, 30 for the repeated-tangent
rule, the rest of 55 seconds less 7 for the smooth-centre rules, and they
may return inconclusive with the reasons of the methods.

### Exhaustive search

The CLI and session default to exhaustive search. Atlas increases the time
available to an undecided candidate and retries it. On eligible singular
inputs in three to eight variables it can search for a Newton modification,
point blowups and an ideal blowup concurrently. In the usual schedule Newton
has a two-second head start. Its verified chart data can be reused directly.
At an isolated singular point the point blowups start with the complete rule,
and a separate worker runs the maximal order rule alone. The complete rule
keeps its answer when it arrives in time. A record from the order worker
waits until the complete rule's worker has run three times as long as the
order worker took, and at least five seconds. Answers from the other
methods are taken as before. [Smooth-centre rules](#where-the-resolution-decisions-run)
In this race the Newton worker does not decline a fan with a curve of
singular points on a degenerate orbit. It continues with blowups over the
whole atlas ([When the Newton method does not apply](#when-the-newton-method-does-not-apply)).
A record with such blowups waits for the other workers: it is taken once
they have run 10 seconds without a record, or have all answered. A record
of the order worker that is waiting for the complete rule is not passed
over. A record of the Newton worker that still has to be verified is
replayed before it is taken, which takes about as long as building it. The
worker tells the coordinator when the replay starts, and the other workers
stop until it answers, so that the replay has the processors. For a record
that waits for them, they stop only from the moment it could be taken. They
continue after three times as long as the worker took to build the record,
and at least five seconds. The time that a worker was stopped does not count
against it. The surface of degree 18 above resolves by the default search
in about 24 seconds. [Race](../../engine/exhaustive_resolution.py)
Outside the parallel case, eligible inputs try Newton before general ideal
enumeration. HTTP requests that omit a policy first try quick search and may
return a background exhaustive job. [Search schedule](../../engine/resolution_search.py) · [HTTP policy](../../engine/app.py)

For an unattended ordinary resolution, run for example
`./atlas resolve 'x^2+y^2+z^3+t^2*z^2' --vars x,y,z,t --mode intrinsic --exhaustive --json`.
The whole search has no wall-clock deadline. It continues until it certifies
the requested outputs, you interrupt it with Ctrl-C, or an unrecoverable
execution error stops the search.
A smooth strict transform can still have a partially determined exceptional
dual complex. An ordinary exhaustive geometry request continues searching
in that case. A zetas-only request can finish once it has the requested
zeta data. Replaying a saved dual complex checks the particular modification
in that record. [Termination conditions](#what-the-exhaustive-search-can-certify)

One tangent-cone test changes this order. Suppose an embedded ternary input
has a higher-order term and initial form $cL^d$, with $d\ge2$ and all three
coefficients of $L$ nonzero. Its axial intercepts all have degree $d$. In
the linear coordinate choices of the Newton search the modification is
the ordinary origin blowup. The exceptional plane meets the strict transform
along a repeated line whose intersection with the dense torus is a curve.
Newton's finite-point repair cannot resolve that curve. For degree at most
16, at most 128 terms and 64-bit rational numerators and denominators, Atlas
can detect this case and start origin blowups immediately. Ideal certification
joins on failure or after 250 ms. [Adapted coordinates](#coordinates-adapted-to-the-singular-locus)
can make $L$ a coordinate. In three variables a quick search tries them
after the origin blowups. [Tangent test](../../native/resolution_candidate.cpp) · [Newton repair](../../engine/newton_repair.py)

### Workers and deadlines

Each solve runs in its own process so that a deadline or interruption can
stop it. On Linux, interactive and HTTP sessions can fork workers from a
preloaded engine. A one-shot CLI solve starts an interpreter. If no fork
server is available, a single-threaded CPU solver can fork its own search
workers. Each starts with fresh verification state. Changed engine sources,
changes to startup-only settings, or multithreading can require a fresh
interpreter. Helper programs for plane curves, fans and graph charts use the
same deadlines in forked mode. A process that has native threads, such as
the team of an earlier parallel computation, starts these programs instead:
a fork copies only the calling thread, and the fan program would wait for a
team that is not there. [Fork server](../../engine/fork_server.py) · [Native helper processes](../../engine/native_process.py)

A rule's deadline also reaches the exact computations inside a native centre
choice. A Gröbner basis, its modular lifting and its verification stop within
milliseconds of the deadline, and the rule gives up so that the next rule can
start. Before, one such computation could overrun a 7-second share by
14 seconds. The radical and the prime components of a locus of maximal order
stop in the same way: for the twenty planes where three of
$xyztu(x+y+z+t+u)=0$ meet, that decomposition alone ran for two minutes.
[Kernel deadlines](../../native/KERNEL.md#deadlines)

When enough processors are available the other workers may start alongside
Newton, holding their answers until its head start ends. Otherwise a forked
worker receives its candidate when its turn begins. A parallel certificate
search preloads one verifier and starts a spare if a proof is undecided or
times out. [Exhaustive worker coordination](../../engine/exhaustive_resolution.py)

## Constructing and verifying charts

For a **Newton modification**, each maximal cone of a regular fan gives an
affine chart. The rays specify a monomial substitution. Removing the
exceptional monomial from the pullback gives the strict-transform equation.
[Newton chart construction](../../engine/newton_backend.py)

The regular fan refines the normal fan of the Newton polyhedron by star
subdivisions. Each one adds a lattice point of the fundamental parallelepiped
of a singular cone, and that choice decides how many charts the atlas has.
Atlas takes the point with the smallest total index of the new cones among
all the points of the parallelepiped. It enumerates them for a cone of index
at most 4,096 and searches the Hilbert basis of a larger cone. For
`x^3+y^5+z^8+t^9+u^9+x*y*z*t*u` the fan has 24,295 cones. Points sampled from
multiples of the coordinate residues gave 339,349. A fan with at least 4,096
cones is also built with a second rule, which weighs that total by the number
of new cones, and the smaller fan is kept. A Hilbert basis can be very large.
One that takes more than two seconds of processor time is dropped, and its
cone is subdivided at a sampled point instead.
[Fan subdivision](../../native/newton_fan.cpp) · [Fan timings](../../benchmarks/resolution-timings.md#regular-newton-fans-in-five-and-six-variables)

The fan of the germ has no limit on its cones, rays or construction time.
Its size is bounded by memory. Every cone becomes a chart that is assembled,
verified and saved, so the fan program stops once it has more cones than
charts fit in half the memory the system reports as available. The fan of a
monomial modification proposed for a germ without all its axial terms
follows the same bound. One with more than 32,768 cones waits until the
other candidates of the Newton method have declined, so that it does not
hold up a cheaper one. Past the memory bound the Newton method stops and the
search continues with the
[smooth-centre rules](#where-the-resolution-decisions-run). No fixed count
of cones, rays or strata stops the Newton method.
[Memory bound](../../engine/newton_fan.py) · [Deferred fans](../../engine/newton_trials.py)

An embedded divisor with several rational factors through the origin can
have normal crossings although the union of their strict transforms is
singular. Take `y*(x^2+x*z+y^3)`. The plane $y=0$ meets the $A_2$ surface
in two lines. On a chart whose cone contains the axis ray $e_y$, the factor
$y$ becomes the toric boundary coordinate of that ray. When the verifier
finds crossings failing for the strict transform as a single component, it
checks each rational factor as a separate branch S1, S2, … with its own
multiplicity. The saved-record verifier accepts the same branches.
[Branch verification](../../engine/monomial_atlas.py)

For a **smooth blowup**, each chart uses one generator of the centre as a
pivot. The new coordinates include the ratios of the remaining generators
to this one, as in the line example above. For a general **ideal blowup**,
the verifier saturates these graph equations by the pivot to recover the
closure of the graph away from the exceptional divisor. Adding the pulled-back
hypersurface equation and saturating again gives the strict transform.
Comparing the boundary components on overlaps determines which local pieces
glue. [Smooth centres](../../engine/local_blowups.py) · [Graph charts](../../engine/graph_record.py) · [Boundary gluing](../../engine/general_resolution.py)

### Following one smooth-centre resolution

Take the cusp cylinder `(x+y+z)^2-(x-y)^3`. Write $A=x+y+z$ and $B=x-y$.
The following steps describe the loop in [`_run`](../../engine/local_blowups.py)
when the smooth-centre rules start at the origin.

1. **Find the points that need work.** On each chart Atlas checks the
   Jacobian on the part of the origin fibre assigned to that chart.
   The derivatives of $A^2-B^3$ vanish precisely on the line $A=B=0$.
   The fibre initially consists of the origin, but the line extends beyond it.
2. **Choose and check the centre.** The maximal order here is two.
   The rule selects the whole smooth line. A finite centre can discard
   points away from the fibre. Cutting this line down to its point over
   zero would change the blowup. Atlas checks smoothness and a common
   dimension on the charts before committing the stage.
3. **Build every pivot chart.** Substitution of $A=Bv$ gives
   $B^2(v^2-B)$. Substitution of $B=Au$ gives $A^2(1-Au^3)$.
   The exceptional divisor has multiplicity two. The strict equations
   are the factors left after removing the exceptional powers. Where
   $uv=1$, the charts describe the same points. For counting, one chart
   owns each such point.
4. **Apply the requested stopping test.** Both strict equations define
   smooth hypersurfaces. The intrinsic resolution can stop. On the first
   chart $B=v^2$ is tangent to $B=0$. After blowing up their intersection,
   three boundary branches still meet in a transverse plane section.
   One more blowup separates them. The embedded resolution takes three
   blowups in total.
5. **Verify and count.** The charts must cover the fibre. Properness
   then carries the smoothness or crossing check to a neighbourhood of
   the origin. Atlas identifies exceptional components on overlaps and
   computes each requested stratum on disjoint owned pieces.

Multiplying the input by $(1+x)^2$ gives the same germ on the open set
$1+x\ne 0$. The canonical solver records the removed unit and this open
set. Multiplying by $A^2-B^3$ instead doubles a component through the
origin. An embedded record must retain that multiplicity, which affects
the divisor orders used for zeta functions.
[Replay tests](../../tests/test_canonical_replay.py) · [Chart conventions](resolution-records.md#chart-and-complex-conventions)

### Where the resolution decisions run

For canonical point and curve blowups, Atlas uses the invariant of Bierstone
and Milman to choose a smooth centre while the strict transform is singular.
On eligible affine hypersurface charts it computes the invariant and centre
by successive restriction to hypersurfaces of maximal contact. In embedded mode, when a surface
in a threefold has become smooth, the curves cut out on it by the exceptional
divisors determine the remaining blowups. [Bierstone and Milman, *Desingularization algorithms I. Role of exceptional divisors*, Theorem 1.14 (2003)](https://arxiv.org/abs/math/0207098) · [Centre calculation](../../native/centre_affine_maximum.cpp) · [Surface step](../../native/surface_centre_choice.cpp)

The complete rule compares points lexicographically. First compare the
order of the strict transform. A point has order at least $m$ when the
equation and all derivatives of order below $m$ vanish in smooth local
coordinates. Among points tied at the largest order, compare the number
of exceptional divisors through the point that predate this order.
The history of each blowup supplies that information.

To refine a tie, Atlas works on a smooth hypersurface of maximal contact.
In suitable coordinates a derivative of order $m-1$ with nonzero
differential can define it. The restrictions of the lower derivatives,
with their required orders, encode where the maximum persists in one
fewer dimension. After accounting for the powers contributed by new
exceptional divisors, the remaining order supplies the next numerical
entry. The rule continues in lower dimensions, keeping track of which
divisors it has already counted. In the monomial case the exponents and
the order in which the divisors appeared select a centre.
[Invariant and weights](../../engine/centres.py) · [General charts](../../native/centre_maximum.cpp)

For `x^5+(y^2-z^3)^2`, two boundary curves of multiplicity two cross on
the smooth strict surface. Blowing up their intersection point creates a
new curve of multiplicity three and can repeat the tie. Here a second
exceptional divisor distinguishes one branch. The solver verifies that the
intersection of the two exceptional divisors lies on the strict surface,
then blows up that smooth curve. The resulting record identifies this step
as a `shared boundary curve`. [Centre verification](../../native/surface_centre_choice.cpp)

The boundary of a smooth intrinsic model can still be expensive to
separate into geometric components. During a fresh canonical solve, if a
field construction proposes adjoining more than four roots at once, Atlas
can try continuing to total normal crossings. This attempt gets at most
two seconds and at most half the remaining search time. Atlas takes the
new model only with a verified complete complex. If the attempt times out,
fails or gives partial incidence, exact gluing on the original smooth model
resumes with field construction enabled. Replay keeps the recorded model.
[Model verification](../../engine/origin_backend.py) · [Refinement worker](../../engine/exhaustive_resolution.py) · [Field construction](../../engine/atlas_finite.py)

Some germs have a curve or surface of singular points through the origin,
and on these the invariant can be slow or find no hypersurface of maximal
contact. A **maximal order rule** therefore works beside the complete rule,
from the original germ. In a quick search the two take turns, as described
under [Quick search](#quick-search). In a bounded attempt the complete rule
keeps 60% of the remaining time and the maximal order rule follows. A rule
stopped at its share keeps its charts. When the rules after it give up
before the deadline, it continues from the stage it had reached, and the
rule that completed a blowup most recently goes first.
An exhaustive search has no deadline to share, so there the
maximal order rule races in a worker of its own. It can also be the faster
rule at an isolated point: for
`x^9+x^4*y*z+1/8*x^3*y^3-3/2*x^3*z^2-1/32*x*y^4+1/2*x*y*z^2+y^2*z^2-z^3`
the complete rule stalls in its first centre choice, while the maximal order
rule resolves the germ with 13 blowups. [Order worker](#exhaustive-search) While
the strict transform is singular at a point where crossings fail, it blows
up the reduced locus where the order of the strict transform is largest.
The rule needs the components of this locus through the points over the
fibre where the strict transform is singular, each of them whole, so a
singular curve that leaves the fibre is blown up whole. The kernel first
looks for a certificate that confines those components: a generator that is
a monomial times a unit at those points, an initial form of the equation,
or the smooth curve germ through a rational point. It then computes only
that part of the locus. A locus made of curve germs comes with its prime
components, and the rule takes them as they are. Otherwise it computes the
radical of the locus and its prime components, and without a certificate
it does so for the basis of the locus in the whole chart. It keeps the
components that meet a point owned by the chart. Only the components of the largest dimension across the
charts are kept. [Locus near the fibre](../../native/resolution-algorithms.md#the-locus-of-maximal-order-near-the-fibre)
If the locus is singular, a previous exceptional divisor can distinguish
a smooth union of its components across all charts. Otherwise the rule
descends to the singular locus. A centre has to be smooth only at the
points that play a part. Where its closure is singular off the fibre, or
inside a centre already removed from the chart, the chart gives those
points up, as it gives up a removed centre, and the centre is blown up on
the rest. On a smooth proposed centre, the rule
restricts each exceptional divisor to the components of the centre it does
not contain and tests those traces for normal crossings. A tangency or an
intersection of excessive dimension gives a smaller locus to treat first.
A smooth centre inside the locus of maximal order
does not raise the order. Once the strict transform is smooth at those
points, the invariant continues, with the existing divisors treated as
given ones. For `x*y^4+z^2+t^2` the rule blows up the singular $x$-axis
twice. The first entry of the invariant comes from the same native
calculation. [Order locus](../../native/centre_maximum.cpp) · [Maximal order rule](../../engine/local_blowups.py)

An embedded resolution asks for normal crossings of the total transform,
and smooth branches that cross normally already have them. In embedded mode
the blowups therefore carry each factor of the equation over $\mathbb Q$ as
a component S1, S2, … of its own, and stop when these and the exceptional
divisors cross normally. For the six hyperplanes $xyztu(x+y+z+t+u)=0$ the
blowup of the origin is enough: on its exceptional $\mathbb P^4$ the
hyperplanes are in general position. A factor that splits over
$\overline{\mathbb Q}$ stays one component, which must become smooth, so its
conjugate branches still come apart. Intrinsic mode asks for a smooth strict
transform and keeps the whole hypersurface as one component: there every
pair of branches has to be separated. A record made with separate components
says so in `certificate.strict_components`, and its replay derives the same
factors from the equation. [Components](../../engine/origin_backend.py)

The components of a smooth centre can lie on different earlier divisors, so
that the new exceptional divisor gets different data $(N,\nu)$ on them. A
curve centre is first divided by the divisor that contains part of it. The
side that meets a point owned by some chart is blown up first: blowing up a
side that meets no owned point changes nothing, and the same centre would
return. When no divisor separates the parts, each prime component over
$\mathbb Q$ gives its new divisor one value of $(N,\nu)$. Conjugate points
and the generic point of a curve have the same orders. The components with
the largest value are blown up first. Disjoint centres blown up at
successive stages give the same space. [Split rules](../../native/centre_weights.cpp)

A chart that has been blown up stays for its points off the centre. Later
the prime components of a smooth centre can meet in such a chart, inside a
centre already removed from it. For $xyztu(x+y)$ the planes where three
hyperplanes meet do so in the first chart of the origin blowup, along the
lines blown up before. Their union is singular there, and its blowup in
that chart has no uniform orders. The components are then blown up one by
one: near the points of one component that the chart owns, this is the
blowup of the whole centre. The other components join the centres removed
from the new charts. Components that meet outside the removed centres are
refused. The components of a centre that do not meet at all are offered to
the kernel as well. A centre with $g$ equations has $g$ charts, each with
$g-1$ relations before any is solved. The kernel blows the components up
one by one when each has fewer equations than the centre and the centre
has at least two more equations than its codimension, which gives charts
with smaller relations. With one equation more, the charts keep one
relation at most and the centre is blown up whole.
[Blowup stage](../../native/canonical_blowup.cpp) · [Charts of a centre with several equations](../../native/resolution-algorithms.md#charts-of-a-centre-with-several-equations)

When a finite centre must be split, the exceptional divisors through a
point can identify its class across charts. If several points have the
same divisor labels, the routine can select a single local factor only
when one chart contains all the candidates. An ordering of slopes on one
chart need not agree with the ordering on an overlapping chart, where the
coordinate may be the reciprocal slope. An ambiguous selection returns
control to the other resolution rules. [Finite centre selection](../../native/centre_weights.cpp)

| Charts | What the native verifier checks |
| --- | --- |
| Canonical blowups | Each stage computes strict transforms, exceptional orders and charts. It checks which new charts meet the fibre and where crossings still fail. For intersections it uses the exceptional ideals, equations of the fibre, and exclusions on each chart. [Blowup stage](../../native/canonical_blowup.cpp) · [Chart incidence](../../native/owned_chart_incidence.cpp) |
| Ideal blowups | The graph equations give the strict transform, projection and exceptional orders. Decomposition over the rationals or a marked number field, followed by comparison on overlaps, identifies the geometric components. [Graph verification](../../native/graph_replay.cpp) · [Wide inputs](../../native/graph_wide.cpp) · [Component projections](../../native/component_projection.cpp) |
| Newton charts | The fan verifier checks exceptional ray images against the singular locus of the reduced source, then verifies substitutions, pullbacks, face domains and crossings. Torus sections give incidence and the faces of each cell. On a degenerate stratum the saturated Jacobian and a finite-locus test guide the repair. Blowups over the whole atlas are replayed from the saved charts of the fan with nothing removed: the replay must remove the same centres from each chart and give the saved charts over it. [Ray images](../../engine/fan_centres.py) · [Fan verification](../../native/fan_verification.cpp) · [Torus sections](../../native/torus_sections.cpp) · [Newton repair](../../native/newton_repair.cpp) |
| Saved charts | The verifier recovers the projection, chart domains and exceptional ideals from the saved equations, then glues components and computes the requested invariants. [Projection coefficients](../../native/projection_coefficients.hpp) · [Gluing](../../native/chart_gluing.cpp) |

For chain and loop singularities, a regular monomial modification can have a
whole torus orbit in the smooth strict transform. Atlas checks the chart
equations and embedded crossings before using this case for intrinsic
incidence. On each exceptional intersection it identifies both the closures
of the torus factors and the coordinate divisors contained in the strict
transform. Their chart ideals and common faces determine the intrinsic dual
complex. [Toric sections](../../native/torus_sections.cpp) · [Surface gluing](../../native/fan_surface.cpp)

For $x^2y+y^3z+z^2t+t^3$, an adapted Newton chart requires further
blowups and expensive component factorization. The intrinsic search
compares it with a regular monomial fan before gluing the repaired
charts. In this example the monomial fan certifies 41 exceptional
components directly. [Candidate selection](../../engine/newton_backend.py) · [Threefold regression](../../tests/test_newton_singular_centres.py)

## What the record certifies

Two affine charts of one blowup overlap. For instance, the two charts of a
plane point blowup both contain all nonzero finite slopes of its exceptional
line. To count that line once, one chart can take all finite slopes and the
other the single missing point. The `atlas` field makes such assignments
precise. Each piece specifies its projection, ambient equations, components,
origin fibre and the region and exclusions it owns.

For a projective ideal blowup, the generators and their full set of standard
opens determine a proper map. Atlas tests that the centre lies in the
singular locus of the reduced support. The map is an isomorphism away from
the centre, hence birational on each component of the reduced hypersurface.
Saturating the pullback on each open recovers its strict transform. Once the
required smoothness or crossing checks hold over the whole origin fibre,
properness gives a neighbourhood of the origin on which they still hold.
Indeed, the image of the closed locus where a check fails is closed and
misses the origin. [Graph verification](../../native/graph_replay.cpp) · [Graph opens](../../engine/graph_record.py)

An identity, plane, ideal-blowup, point or fan chart can have a dedicated
verifier. A monomial construction can also supply its verified atlas directly.
When these routes decline, Atlas reconstructs the charts and performs the
general checks. [Monomial constructions](../../native/monomial_resolution.cpp) · [Verifier selection](../../engine/strata.py) · [General chart checks](../../engine/atlas.py)

To compare divisor pieces on affine charts, Atlas equates their original coordinates and saturates away from the exceptional divisors to obtain the closure of the overlap. From this graph it can recover the rational coordinate changes in both directions. An ordinary chart, with a polynomial map of affine space and no ambient equations, instead has its map inverted once. Substituting the chart map into its inverse must give the identity, which makes the map birational, and the Jacobian shows that it is an open immersion away from the exceptional divisors. Composing one chart map with the inverse of the other then gives the coordinate changes directly as reduced fractions. Two pieces glue when these changes are regular at their generic points, carry each generic point to the other, and respect the loci removed from both charts. A meeting confined to a smaller closed subset therefore leaves the components distinct. [Overlap construction](../../engine/atlas_gluing.py) · [Explicit transitions](../../native/chart_transition.cpp) · [Native coordinate comparisons](../../native/primary_decomposition.cpp)

A chart with ambient equations has no inverse of this kind, but its map to the input coordinates can still be birational. Elimination then gives each of its coordinates as a fraction in the input coordinates, and composing these fractions with the map of an ordinary chart gives the coordinates of the chart with equations as reduced fractions on the ordinary chart. In the other direction the fractions live on the chart with equations, which need not be factorial. A coordinate whose denominator vanishes at the generic point in question is decided there by cancelling common coordinate factors, by a pole, or by the closed graph of that one coordinate over the chart, which has one variable more than the chart. The closed overlap of the two charts, in the variables of both, is the last resort. A chart over $\mathbb Q(\theta)$ counts as ordinary when $\theta$ enters only through its minimal polynomial. [Charts with equations](../../native/resolution-algorithms.md#transitions-of-charts-with-ambient-equations)

When the singular locus of the germ has positive dimension, an intersection $E_J$ of exceptional divisors can leave the fibre over the origin, and the complex describes it in the germ along the fibre. The crossing check makes $E_J$ smooth near the fibre, so its components there are disjoint, and they are the connected components of its trace on the fibre. A further divisor $E_k$ cuts the trace in the components of $E_J\cap E_k$. When such cuts cover the trace, the components of $E_J$ are the classes of these pieces under the relation of meeting. The kernel counts them in this way when the counts of the smaller intersections determine the classes, for the canonical blowups and for every atlas whose repairs were verified. Otherwise the gluing above decides. [Trace on the fibre](../../native/resolution-algorithms.md#components-of-an-intersection-that-leaves-the-fibre) · [Convention](resolution-records.md#chart-and-complex-conventions) · [Tests](../../tests/test_fibre_components.py)

Embedded mode verifies normal crossings of the total transform on the owned fibre and computes incidence for ambient exceptional divisors. Intrinsic mode verifies the smooth strict transform and computes incidence on that transform. If an intrinsic atlas cannot supply embedded strata for the requested zetas, Atlas resolves the same polynomial in embedded mode and can store the verified `embedded_companion.atlas`. [Mode and companion handling](../../engine/resolve.py) · [Chart conventions](resolution-records.md#chart-and-complex-conventions)

Both zetas use the same compactly supported Euler characteristics of disjoint strata. A’Campo’s formula uses the open strata on individual components and their multiplicities. The topological zeta function uses all strata, their multiplicities and the orders of the pulled-back volume form. [Native monodromy](../../native/monodromy.cpp) · [Native topological zeta](../../native/zeta.cpp) · [Formulas and cusp values](zeta-functions.md#the-monodromy-zeta-function)

### What the exhaustive search can certify

The ordinary problem takes a nonzero polynomial over $\mathbb Q$ vanishing at
the coordinate origin. Embedded resolution retains the multiplicities of the
original divisor. A sequence of smooth blowups resolving its reduced support
exists in characteristic zero. Over affine space a finite composition of
blowups is itself the blowup of one finitely generated ideal. These facts
explain why Atlas searches projective ideal blowups when a plane, Newton or
canonical proposal is insufficient. [Bierstone and Milman](https://arxiv.org/abs/alg-geom/9508005) · [Stacks Project, Lemma 080B](https://stacks.math.columbia.edu/tag/080B)

To see why finite descriptions suffice, choose such a resolution over
$\mathbb Q$. Write generators of its blowup ideal as $g_0,\ldots,g_r$.
Their graph embeds the blowup in $\mathbb A^n\times\mathbb P^r$, with one
standard affine chart for each projective coordinate. The closures of its
exceptional components have finitely generated ideals homogeneous in those
coordinates. There are finitely many geometric components of their
intersections. All coefficients needed to describe them over
$\overline{\mathbb Q}$ lie in one finite number field. The search format admits
rational centre generators, a minimal polynomial for a primitive field
element, and homogeneous boundary generators over that field.
[Certificate encoding](../../engine/resolution_search.py) · [Chart predicates](../../native/resolution-algorithms.md#charts-of-a-blowup-and-the-verification-of-a-centre)

The search interleaves new finite ideal and boundary descriptions with
revisits to earlier descriptions. It tries deeper algebraic tests and also
repeats each fixed effort with increasing wall time. Coupling both limits
would allow the test to grow more expensive on every retry before reaching
the certificate. A timeout leaves a candidate eligible for another attempt.
In both modes the general search checks the requested geometry and incidence
inside the timed attempt before accepting an ideal. When an
embedded solve requests zetas, the general verifier also checks the chart
ownership, divisor orders, and strata over the original fibre. It also tests
$Z_{\mathrm{top},0}(0)=1$ before accepting the integral data. A quick search
stops at its requested budget. An exhaustive solve continues looking for
the missing evidence. [Candidate schedule](../../engine/resolution_search.py) · [Acceptance checks](../../engine/general_resolution.py)

For example, for $f=x_1\cdots x_9$ the identity resolves a simple
normal-crossings divisor. Only the ninefold intersection meets the origin
fibre, contributing $Z_{\mathrm{top},0}(s)=(s+1)^{-9}$. All the individual
open strata miss that fibre, so the alternating monodromy zeta is $1$.
The eigenvalue required by the pole at $-1$ occurs on $H^0$ of the Milnor
fibre. Atlas also records it on each nearby smooth component.

Some sparse inputs have exponents larger than a machine word. If the fast
rational factorizer declines, the native kernel can certify a factor using
Eisenstein's criterion or enumerate primitive integer divisors within a
finite Kronecker coefficient bound and check exact division. For a gcd the
intersection of the two principal ideals gives their least common multiple
and hence their gcd. These fallbacks let an exact calculation continue even
when a packed representation cannot hold an exponent. [Rational factor search](../../native/rational_factor_fallback.cpp) · [GCD kernel](../../native/polynomial_gcd.cpp)

Given the certified strata, their Euler characteristics are computable by
projection one coordinate at a time. On each constructible piece of the
base, polynomial gcd calculations give the number of distinct roots in a
finite fibre or identify an affine-line fibre. Additivity then reduces the
calculation to fewer coordinates. The points lying on exactly a set $J$ of
components are counted from closed strata. By additivity their Euler
characteristic is the alternating sum, over the sets $K\supseteq J$ with a
common point, of that of the common points of the components of $K$. A
closed stratum is counted with no component left out, which matters when
several components are not coordinates of the chart: on the origin blowup of
seven hyperplanes in general position in $\mathbb C^5$ each chart has two
such planes, and the sum takes a twentieth of a second. A’Campo's product
and the Denef–Loeser sum are exact finite arithmetic once these counts are
known. [Euler kernel](../../native/euler.cpp) · [Strata](../../native/ideal.cpp) · [Denef and Loeser](https://webusers.imj-prg.fr/~francois.loeser/jams92.pdf)

**The exhaustive projective algorithm terminates** for these hypersurface
germs in every finite dimension, with reduced input required for intrinsic
resolution. The [termination proof](../../native/resolution-termination.md)
shows why the verifier can recognize at least one finite presentation.
A finite field extension defines all geometric components. A separating
linear projection in the schedule recovers them by elimination and
saturation. On a smooth intersection, distinct components are disjoint,
and two nonempty chart opens of the same component always overlap.
This makes the gluing and face tests complete. At some fixed finite effort
all these checks succeed, and that effort gets arbitrarily long retries.

The theorem uses exact arithmetic, space for every finite intermediate
object and fair worker execution. It gives no practical time or memory
bound. A stalled operating system, a persistent worker failure or exhaustion
of physical memory can still prevent a run from finishing.

In Atlas's sign convention, the cyclotomic exponent for a reduced pole
denominator $q$ at a point $a$ of the original divisor is given by

$$
C_q(a)=-\sum_{q\mid N_i}\chi_c(E_i^\circ\cap\pi^{-1}(a)).
$$

A nonzero value on a stratum whose closure contains the origin witnesses
the required eigenvalue nearby. A zero at the origin leaves open the
possibility of cancellation there or a witness on another stratum. Atlas
checks the origin and selected nearby strata for geometric witnesses. In
quick mode, both zetas can have status `computed` while the conjecture
check has status `unresolved`. In exhaustive mode each outstanding pole
passes to the local Bernstein–Sato root test. Given the certified poles,
this finite algebraic test decides the weak local monodromy conjecture
for the input germ, including eigenvalues on strata omitted by the geometric
search. The resolution termination proof above concerns the earlier
step of obtaining those poles.
[Local eigenvalue decision](../../native/resolution-algorithms.md#deciding-nearby-monodromy-eigenvalues-for-a-pole) ·
[Nearby witnesses](zeta-functions.md#monodromy-near-the-origin) · [Denef, Lemma 4.6](https://www.numdam.org/item/CM_1993__89_2_207_0.pdf#page=9)

## Replaying a saved resolution

Zeta replay verifies the saved geometric evidence against the defining
equation, including the ordinary embedded companion when present. If an
older record lacks reconstructible ownership, Atlas computes the selected
zetas again from the equation. A recorded contradiction is a certificate
error. The `recompute-dual-complex` command recomputes incidence in the
saved mode. For canonical records it replays the centres and chart family.
When the solver removed a unit or separated rational branches, replay
factors the source again. It checks the unit and base open where present,
and checks the original multiplicities before accepting the charts.
[Canonical replay](../../engine/canonical_replay.py)
For a repaired Newton record it checks the parent substitutions and strict
equations against the input and verifies that the replacement opens cover the
failed region. Blowups over the whole atlas are replayed from the saved
charts of the fan, and the replay must remove the same centres from each
chart and give the saved charts over it. Charts written as the replay
writes them are paired without a computation, and a reduced basis is taken
only for the charts left on either side. An older atlas whose map or cover cannot be reconstructed
can yield partial incidence. [Replay a saved cusp](resolution-records.md#save-and-replay-the-cusp) · [Incidence replay](../../engine/resolution_complex.py) · [Zeta replay](../../engine/resolution_zetas.py)
