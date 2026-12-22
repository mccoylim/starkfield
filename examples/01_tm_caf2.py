"""Tm2+ in CaF2: what do two level splittings say about a cubic crystal field?

Paper: Z. J. Kiss, Phys. Rev. 127, 718 (1962), 10.1103/PhysRev.127.718. Three lines of Tm2+ (4f13)
in CaF2, described by two numbers lambda and mu (B40 = -77 lambda, B60 = +514.8 mu), with 2F7/2
and 2F5/2 treated separately, i.e. without J mixing.

We (1) print the levels of the published parameters, (2) refit that two-parameter model and prove
that it has one solution, (3) fit the same lines in the full 4f13 basis (J mixing, zeta free) and
prove that one too, and (4) compare where the two models put the level that was never observed.

"Certified" below means: the best fit of this model, these data and this level assignment inside
the stated box of parameters. It does not mean that the model is physically right.

    python examples/01_tm_caf2.py [--plot levels.png]
"""
import argparse
import json
from pathlib import Path

from starkfield import Hamiltonian, Ion, LevelFit
from starkfield.fit.certify import LevelProblem, certify
from starkfield.fit.general import fit, joint

DATA = Path(__file__).parent / "literature" / "tm_caf2_kiss1962.json"
BOX = (-4000.0, 4000.0)
# Kiss's E5/2, E1/2 and G are E5/2u, E1/2u and F3/2u here (u: odd parity of f^13)
GROUND, FOURFOLD, UNSEEN = "E5/2u", "F3/2u", "E1/2u"


def level(scheme, irrep):
    """Energy above the ground level of the first level with this irrep."""
    return float(scheme.energies[scheme.irreps.index(irrep)] - scheme.energies[0])


def pair(splitting):
    """Ground level and fourfold level, as LevelFit takes them."""
    return [{"energy": 0, "irrep": GROUND}, {"energy": splitting, "irrep": FOURFOLD}]


def main(plot=None):
    data = json.loads(DATA.read_text(encoding="utf-8"))
    lines = data["transition_lines"]
    splits = {"2F7/2": lines["E5/2(2F5/2) - E5/2(2F7/2)"] - lines["E5/2(2F5/2) - G(2F7/2)"],
              "2F5/2": lines["G(2F5/2) - E5/2(2F7/2)"] - lines["E5/2(2F5/2) - E5/2(2F7/2)"]}
    published = data["parameters"]["values"]
    multiplets = {m: Hamiltonian(Ion("Tm2+", basis="multiplet", multiplet=m), "Oh")
                  for m in splits}

    # 1. the published parameters in the 2F7/2 multiplet
    scheme = multiplets["2F7/2"].solve(data["parameters"]["starkfield"])
    print("Published parameters, 2F7/2:", ", ".join(
        f"{e - scheme.energies[0]:.1f} {name}" for e, name in zip(scheme.energies, scheme.irreps)))

    # 2. Kiss's model: one (B40, B60) for both multiplets, fitted to the two splittings
    parts = {m: LevelFit(h.ion, {m: pair(splits[m])}, "Oh", free=["B40", "B60"])
             for m, h in multiplets.items()}
    two = fit(joint(**parts), ["B40", "B60"], start={"B40": -1000.0, "B60": 100.0},
              method="multistart", bounds={"B40": BOX, "B60": BOX})
    lam, mu = two.values["B40"] / -77, two.values["B60"] / 514.8
    problems = []
    for m, h in multiplets.items():
        blocks = h.blocks(["B40", "B60"])
        irreps = [b.irrep for b in blocks]
        problems.append(LevelProblem(
            [(b.constant, b.derivatives, b.degeneracy, b.repeat) for b in blocks],
            [0.0, splits[m]], positions=[0, 0],
            irreps=[irreps.index(GROUND), irreps.index(FOURFOLD)], offset="free"))
    proof = certify(problems, box=BOX, names=["B40", "B60"], near=0.0)
    print("\nKiss's model:", proof.summary())

    # 3. full 4f13 basis: J mixing, zeta free. F2 only shifts all levels of f^13; it is here because
    #    LevelFit wants a free-ion value in `fixed` and no Tm2+ set exists.
    lines3 = {"2F7/2": pair(splits["2F7/2"]),
              "2F5/2": [{"energy": lines["E5/2(2F5/2) - E5/2(2F7/2)"], "irrep": GROUND},
                        {"energy": lines["G(2F5/2) - E5/2(2F7/2)"], "irrep": FOURFOLD}]}
    full = LevelFit("Tm2+", lines3, "Oh", free=["zeta", "B40", "B60"],
                    bounds={"zeta": (2000, 3000)}, fixed={"F2": 1.0})
    three = full.certify(full.fit(), near=0.0)
    print("\nWith J mixing:", three.certificate.summary())

    # without the irreps (which Kiss took from the selection rules) the same numbers are ambiguous
    bare = {m: [v["energy"] for v in levels] for m, levels in lines3.items()}
    loose = LevelFit("Tm2+", bare, "Oh", free=["zeta", "B40", "B60"],
                     bounds={"zeta": (2000, 3000)}, fixed={"F2": 1.0}).fit()
    exact = sum(m.chi2 < 1e-6 for m in loose.minima)

    unseen2 = level(multiplets["2F7/2"].solve(two.values), UNSEEN)
    unseen3 = level(three.scheme(), UNSEEN)
    informative = sum(map(len, lines3.values())) - 1     # the level at zero has no residual
    out = {
        "informative": informative, "dof": informative - len(three.values),
        "lambda": lam, "mu": mu, **three.values, "unseen_two": unseen2, "unseen_full": unseen3,
        "certified_two": proof.finished and proof.gap < 1e-6 and len(proof.regions) == 1,
        "certified_full": (three.certificate.finished and three.certificate.gap < 1e-6
                           and len(three.certificate.regions) == 1),
        "exact_fits_without_irreps": int(exact)}
    print(f"""
                              published      ours
lambda (cm^-1)                {published['lambda']:9.2f} {lam:9.2f}
mu (cm^-1)                    {published['mu']:9.2f} {mu:9.2f}
E1/2, no J mixing (cm^-1)     {32 * published['lambda'] - 48 * published['mu']:9.1f} {unseen2:9.1f}
E1/2, with J mixing (cm^-1)           - {unseen3:9.1f}
The fourfold level is at {splits['2F7/2']:.1f} cm^-1: the two models put E1/2 on opposite sides.
Both reproduce the three lines exactly, so the data cannot choose between them.
Full model: {informative} informative levels, {out['dof']} degrees of freedom.
Without irreps: {out['exact_fits_without_irreps']} different exact fits of the full model.""")
    if plot:
        import matplotlib.pyplot as plt
        from starkfield.plot import plot_levels
        figure, ax = plt.subplots()
        seen = {"2F7/2": [0, splits["2F7/2"]]}
        plot_levels(three.scheme(), observed=seen, multiplets=["2F7/2"], ax=ax)
        figure.savefig(plot, dpi=150)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plot", metavar="FILE")
    main(parser.parse_args().plot)
