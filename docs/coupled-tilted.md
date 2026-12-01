# Two exact coupled tilted Bell games

Use these fixtures to check whether an implementation resolves a small Bell
advantage at a fixed problem size. Both have four questions and two outcomes per party,
nine positive-probability question pairs, and the same witness dimensions.
The quantum advantages differ by a factor of about 101.4. All scores below
are **normalized acceptance probabilities**, not raw Bell values.

| Rational slope | Exact local value | Attained finite quantum score | Exact nonsignalling value | Attained advantage over local |
|---|---:|---:|---:|---:|
| 98/99 | 24599/29598 | 24601/29598 | 24797/29598 | 1/14799 |
| 999/1000 | 5001995/6003994 | 5001999/6003994 | 5005995/6003994 | 2/3001997 |

## Replay without solving an LP or SDP

From a checkout with the normal package dependencies installed, give the exporter
a **new** output directory. It writes the verifier, raw evidence, and two strict
gap definitions for each case. The verifier and claim CLI use the existing
schemas and default budgets; a saved receipt is not an input proof.
These standalone bundles are not run directories for
[`weighted-chsh search`](weighted-chsh.md#searching-across-archived-grids).

```sh
python scripts/coupled_tilted_fixtures.py output/coupled-tilted
for c in output/coupled-tilted/98-99 output/coupled-tilted/999-1000; do
    python -m nonlocalgames claim "$c/game.json" "$c/gap.json" "$c/evidence.json"
    python -m nonlocalgames claim "$c/game.json" "$c/microgap.json" "$c/evidence.json"
done
```

Both positive-gap claims return `proved`. For a strict gap greater than
1/1,000,000 the first returns `proved` and the second `unknown`, not
`disproved`. The second realization beats local by about 0.000000666, but
the repository's only admitted quantum **upper** bound here is the looser
nonsignalling bound. An absolute tolerance of 0.000001 would hide that
realization's entire advantage. No default tolerance is changed.

For direct use, import `coupled_tilted_game`, `coupled_tilted_strategy`, or
`coupled_tilted_evidence` from `nonlocalgames.certificates.coupled_tilted`.
They take an exact slope (e.g. `"999/1000"`), restricted to the two rows above.
The last function returns `(game, artifacts)` for `verify_evidence_bundle` or
`assess_gap`; the quantum proof is a finite tensor-product lower certificate.

## From signed correlations to a promised game

The raw expression is [Wang, *The cost of direction in quantum Bell certification*,
Eq. 2 (v3)](https://arxiv.org/html/2609.10162v3), with bridge coefficient
`g = (2−α)/2`. It sums

* `α A₀ + A₀(B₀+B₁) + A₁(B₀−B₁)`,
* `α B₂ + A₂(B₂+B₃) + A₃(B₂−B₃)`, and
* `g A₀B₂`.

The rational chord `q=4+t(α−2)` through `q²=8+2α²` gives
`α=2−8(1−t)/(2−t²)`. The bridge and both tilt marginals are scored on
question (0,2), drawn with probability `4α/W`, where `W=16+4α`.
Equal positive signs win, equal negative signs lose, and unlike signs earn
`(α−g)/(2α)`. Each of the eight CHSH edges has prior `2/W` and rewards its
signed parity. Output 0 denotes +1. For a nonsignalling strategy with raw
score G, the compiled game therefore scores `(G+8+2α−g)/W`.

## What gets checked

* **Local.** The ordinary enumeration checker rechecks the claimed optimum and
  a deterministic maximizing response. The tests separately evaluate the raw
  expression on all 256 deterministic assignments.
* **Quantum.** Each party holds a main and an auxiliary qubit. Write `c=q/4`;
  choose a traceless rational Pauli combination S with `S²=(1−c²)I`. The
  auxiliary density `σ=(I⊗I+S⊗S/(1−c²))/4` correlates the two signs of S.
  In the main |00⟩, |11⟩ sector use diagonal blocks `(1±2α/q)σ/2` and
  off-diagonal block `(S⊗I)σ/(2c)`. The local observables use S instead
  of an irrational coefficient of X or Y; Bob's last observable is −Y.
  Checking the resulting rational state and all POVMs needs joint dimension 16,
  realified PSD size 32, and no rules beyond the ordinary exact witness checker.
  The tests compare all 64 Born cells (including all 28 cells of prior zero)
  with an independent correlator formula.
* **Nonsignalling.** The primal has uniform marginals, perfect signed parity
  on both CHSH blocks, and equal signs on the bridge. Unused rows stay uniform.
  The dual uses a signed path from A₀ to −A₀ in the first block and one from
  B₂ to −B₂ in the second. Each adjacent pair of signs u,v has nonnegative
  slack `1−uv−α(u−v)/2`; the differences telescope by nonsignalling. With
  bridge slack `g(1−ab)` this bounds the raw score by `8+g`. The code
  expresses these multipliers in the existing LP row order; the checker
  verifies all primal equalities, dual inequalities, and matching objectives
  exactly. No floating-point solve or rational reconstruction is involved.

Wang's separate analytic identity gives the raw quantum upper bound `2q+g`,
so the paper and the attained score agree. That identity is **not** a checked
quantum upper certificate in these artifacts. This benchmark does not construct
or solve a conditioned hierarchy, establish a required local dimension, or test
hardware performance.
