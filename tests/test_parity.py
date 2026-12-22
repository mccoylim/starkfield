"""docs/parity.md: every function and test it names exists. Features that no other test covers are
checked here."""
import ast
import importlib
import re
from pathlib import Path

import numpy as np
import pytest

from starkfield import Hamiltonian, Ion
from starkfield.constants import MU_B
from starkfield.environment import Environment, reference_shape
from starkfield.field import convert
from starkfield.fit.general import fit
from starkfield.ligand_field import COULOMB, point_charge_field
from starkfield.magnetism import zeeman_levels
from starkfield.phonon import VibronicModel
from starkfield.radial import radial_integrals

# Where the statements of docs/parity.md about the other programs were read (file and line).
#
# PyCrystalField, commit de5abbfbb70e53c60dd758c4ee1a3246663c8460. PCF.py is
# src/PyCrystalField/PyCrystalField.py, pcf_lib is src/pcf_lib. Version: README.md and PCF.py 32.
# qlanth, commit 14563fd6c91b164dab47a5b3ff6f3686ea33a44b. Version: PacletInfo.wl 7.
#
#   pcf_lib/form_factors.py: LandeGFactor 54, RE_FormFactor 69
#   Kernel/qlanth.m: AngularMomentumMatrices 538, LandeFactor 581, ReducedUk 591, SixJay 627,
#       ThreeJay 642, ReducedV1k 654, FtoE 803, EtoF 817, Electrostatic 829, BasisLSJMJ 903,
#       BasisLSJ 926, CFPExpander 999, SpinOrbit 1219, ThreeBodyTables 1371, SpinSpin 1829,
#       SOOandECSO 1875, MagneticInteractions 1921, ChenDeltas 1925, CrystalField 2084,
#       CrystalFieldForm 2253, CasimirG2 2302, CasimirSO7 2328,  Zeeman terms 2668-2673,
#       ElectrostaticConfigInteraction 2337, JJBlockMatrix 2365, EffectiveHamiltonian 2495,
#       IncludeZeeman 2502, FreeHam 2877, LevelSolver 3019, MagDipLineStrength 3250,
#       MagDipoleRates 3294, GroundMagDipoleOscillatorStrength 3339, UkOperator 3364,
#       EffectiveElectricDipole 3429, ElectricDipLineStrength 3497, AllowedNKSLTerms 3584,
#       Seniority 3743, FindNKLSTerm 3746, LoadLaF3Parameters 3807, HoleElectronConjugation 3829,
#       IonSolver 3852, ShiftedLevels 3914, JuddOfeltUkSquared 3929,
#       LevelElecDipoleOscillatorStrength 3987, PrettySaundersSLJ 4319, ParseStates 4366,
#       ParseStatesByProbabilitySum 4453, EnergyLevelDiagram 4711, LabeledGrid 4822,
#       HamiltonianMatrixPlot 4867, LoadCarnall 4980, CFP 5154
#   PCF.py: exportCif 187, Ligands.PointChargeModel 191, PointChargeModel 191, FitCharges 285,
#       CFLevels 331, CFLevels.Bdict 345, CFLevels.Hamiltonian 361, CFLevels.newCoeff 369,
#       CFLevels.diagonalize 374, transitionIntensity 430, neutronSpectrum 442,
#       neutronSpectrum_customLineshape 485, normalizedNeutronSpectrum 519, neutronSpectrum2D 581,
#       printEigenvectors 642, printLaTexEigenvectors 658, gsExpectation 688,
#       CFLevels.magnetization 702, CFLevels.susceptibility 765, susceptibilityPert 818,
#       gtensor 856, gtensorzeeman 912, CFLevels.fitdata 959, fitdata_GlobalOpt 983,
#       rescaleCEF 1071, TMPointChargeModel 1285, UnknownTMPointChargeModel 1367, LS_CFLevels 1493,
#       LS_CFLevels.susceptibilityDeriv 1871, WybourneToStevens 2194, StevensToWybourne 2206,
#       checkTMexist 2221, importCIF 2234, partition_func 2345, Cp_from_CEF 2350
#   pcf_lib/Operators.py: Ket.R 28, Operator 93, LSOperator 221
#   pcf_lib/StevensOperators.py: StevensOp 5, LS_StevensOp 105
#   pcf_lib/PointChargeConstants.py: RadialIntegral 142, RadialIntegral_TM 157, LStheta 232,
#       theta 255
#   qalculations.m: FlowMatching 363, GreedyMatching 423, FromNonOrthogonalToMostlyOrthogonal 2486
#   pcf_lib/cif_import.py: CifFile 8, CifFile.StructureFactor 228, CifFile.MultipleScattering 271
#   pcf_lib/cifsymmetryimport.py: FindPointGroupSymOps 23
#   pcf_lib/MomentOfIntertia.py: ContinuousShapeMeasure 39, findZaxis 107
#   pcf_lib/LatticeClass.py: lattice 3
#   pcf_lib/plotLigands.py: plotPCF 5
#   Kernel/fittings.m: caseConstraints 36, paramsChengLiYF4 543, ProgressNotebook 673,
#       energyAndLabelCostFunTemplate 794, Constrainer 843 (no call in Kernel or the scripts),
#       ClassicalFit 909 and 1053 (constraints), its FindMinimum 1445 (no bounds),
#       AddConstantShift 992, MostlyOrthogonalFit 1584, its FindMinimum 2269 (no bounds),
#       FreeIonSolver 2430, its lower limits 2500-2508
#   qalculations.m: SimulatedAnnealingSolver 2615-2881 (stored solution from a fixed path, cost
#       function for Er 2646 and Nd 2661, NMinimize under TimeConstrained 2775)
#   Kernel/misc.m: RoundValueWithUncertainty 149, ExportToH5 220, HelperNotebook 238,
#       ToPythonSymPyExpression 267, ToPythonSparseFunction 281, HamTeX 332,
#       EllipsoidBoundingBox 390
#   pcf_lib/PCF_misc_functions.py: backgroundfunction 7, importfile 33, importGridfile 40,
#       printLaTexCEFparams 59
#   qplotter.m: AutoGraphicsGrid 13, WaveToRGB 114, SpectrumPlot 207
#   pcf_lib/PhononCEFlib.py: CEF_Phon_obj 62, normalizedCEFNeutronSpectrum 82,
#       PhononNeutronSpectrum 108, CEF_Phon_obj.fitdata 133, DFT_phonon_CEF 192
#   pcf_lib/CreateFitFunction.py: makeFitFunction 7
#   No bounds: CFLevels.fitdata and fitdata_GlobalOpt call scipy without them (PCF.py 959-1010)
#
# "Where results can differ":
#   eigenvectors.real in CFLevels: PCF.py 438, 447, 451, 492, 496, 524, 528, 555, 559; the 2D
#       methods 581-597 call these spectra.
#   LS_CFLevels: complex vectors, 12 states, PCF.py 1623-1626 and 1672-1675.
#   exp(+Q^2 u^2/3): PCF.py 585, 594, 1656.
#   phonon space of two states: pcf_lib/PhononCEFlib.py 22-26; real part of Jy: 38.
#   "Orthogonal" not implemented: Kernel/qlanth.m 2517, 2721; documented at 2685.
# Errors of parameters in qlanth: Kernel/fittings.m 1528-1546, 2352-2356.
#
# YouZhiSan, commit 583c4f2227a91d148a2275d11e50776546189ec6 (AGPL-3.0; read, not copied).
#   YZS_fit.py: energies from the first observed level 423-441, BOUNDS 111 and 496-507, tied cubic
#       parameters 520-541, one worker per core 544-556, final Powell step 565-577
#   YZS_lib.py: built-in second table of factors 143, level count 221, sum of squares 1091-1139,
#       worker 1144 (MCTIME bounds its random loop 1176 only; basin hopping 1222 and annealing 1239
#       follow), plot 1261
#   docs/YouZhiSan_guide.tex: MCTIME 389, input file 364-399; the appendix "Theory" says that each
#       multiplet has its own field
#   The literature data are the 14 folders of test/ named after publications.

ROOT = Path(__file__).resolve().parents[1]


def rows():
    """The feature rows of the table: name -> the five other cells."""
    out = {}
    for line in (ROOT / "docs" / "parity.md").read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.strip("|").split(" | ")]
        if line.startswith("| ") and len(cells) == 6 and cells[0] != "Feature":
            assert cells[0] not in out, cells[0]
            out[cells[0]] = cells[1:]
    return out


ROWS = rows()


def resolve(name):
    """The object behind a dotted name inside the package."""
    parts = name.split(".")
    for n in range(len(parts), 0, -1):
        module = "starkfield." + ".".join(parts[:n])
        try:
            found = importlib.import_module(module)
        except ModuleNotFoundError as err:
            if err.name is None or not module.startswith(err.name):
                raise
            continue
        for part in parts[n:]:
            fields = getattr(found, "__dataclass_fields__", {})
            found = fields[part] if part in fields else getattr(found, part)
        return found
    raise ModuleNotFoundError(name)


@pytest.mark.parametrize("feature", ROWS)
def test_functions_and_tests_of_the_table_exist(feature):
    *_, function, test = ROWS[feature]
    names = re.findall(r"`([a-z_]+(?:\.\w+)+)`", function)
    for name in names:
        resolve(name)
    files = {"Measured levels from the literature": "literature/*.json",
             "Worked examples": "*.py"}.get(feature)            # files, not a function
    if files:
        assert len(list((ROOT / "examples").glob(files))) == int(function.split()[0])
    if function.startswith("no"):
        assert test == "-" and len(function) > 20, "a missing feature needs a reason"
        return
    tests = re.findall(r"`(test_\w+\.py)::(test_\w+)`", test)
    assert (names or files) and tests
    for file, name in tests:
        tree = ast.parse((ROOT / "tests" / file).read_text(encoding="utf-8"))
        assert name in {f.name for f in tree.body if isinstance(f, ast.FunctionDef)}, (file, name)


def test_table_is_read_and_wrong_names_are_noticed():
    assert len(ROWS) > 80
    text = (ROOT / "docs" / "parity.md").read_text(encoding="utf-8")
    assert len(ROWS) == sum(line.count(" | ") == 5 and not line.startswith("| Feature")
                            for line in text.splitlines())
    for name in ("neutron.Neutron.nothing", "nothing.at_all", "fit.nothing"):
        with pytest.raises((AttributeError, ModuleNotFoundError)):
            resolve(name)
    for file, name in re.findall(r"`(test_\w+\.py)::(test_\w+)`", text.split("## Where")[1]):
        assert f"def {name}(" in (ROOT / "tests" / file).read_text(encoding="utf-8")


def test_point_charges_around_a_transition_metal():
    """Ni2+ (3d8, 3F) in an octahedron of charges -Z e at the distance a.

    10 Dq = (5/3) Z e^2 <r^4> / a^5; the levels of 3F are A2 -12 Dq, T2 -2 Dq, T1 +6 Dq.
    (M. T. Hutchings, Solid State Phys. 16, 227 (1964).)
    """
    charge, a, r4 = 2.0, 2.08, 0.27
    env = Environment(a * reference_shape("octahedron"), -charge, ion="Ni2+")
    field = point_charge_field(env, shielding=False, rk={2: 0.4, 4: r4})
    dq = charge * COULOMB * r4 / a**5 / 6
    h = Hamiltonian(Ion("Ni2+", basis="term"))
    expected = np.repeat([-12.0, -2.0, 6.0], [3, 9, 9])
    np.testing.assert_allclose(h.solve(field).energies, dq * expected, rtol=1e-9)
    dq *= radial_integrals("Ni2+")[4] / r4
    np.testing.assert_allclose(h.solve(point_charge_field(env)).energies, dq * expected, rtol=1e-9)


def test_multiplets_with_their_own_factors_are_fitted_together():
    """One field A_n^m <r^n>, three multiplets without mixing, operator factors of the user."""
    planted = {"A20": -70.0, "A40": 25.0, "A44": 310.0, "A60": -12.0, "A64": -20.0}
    parts = []
    for label, scale in (("3H4", 1.1), ("3H5", 0.9), ("3F3", 1.2)):
        ion = Ion("Pr3+", basis="multiplet", multiplet=label)
        true = ion.stevens_factors()
        parts.append((Hamiltonian(ion), true, {k: scale * v for k, v in true.items()}))

    def levels(params, own=True):
        out = []
        for h, true, theta in parts:
            used = tuple((theta if own else true).values())
            stevens = convert(params, "ar", "stevens", theta=used)
            field = convert(stevens, "stevens", "starkfield", theta=tuple(true.values()))
            energies = h.energies(field)
            out.append((energies - energies[0])[1:])
        return np.concatenate(out)

    observed = levels(planted)
    start = {n: 0.8 * v for n, v in planted.items()}
    result = fit(lambda p: levels(p) - observed, list(planted), start)
    assert result.values == pytest.approx(planted, rel=1e-6)
    assert result.determined
    other = fit(lambda p: levels(p, own=False) - observed, list(planted), start)
    assert other.rms > 0.5


def test_g_values_from_the_zeeman_splitting():
    """The splitting of a doublet in a small field is g(n) mu_B B, with g from its states."""
    h = Hamiltonian(Ion("Er3+", basis="multiplet"))
    params = {"B20": 200.0, "B22i": -60.0, "B40": -300.0, "B43": 120.0, "B65i": -40.0}
    g = h.solve(params).g_tensor(0)
    for n in (*np.eye(3), np.array([0.6, 0.0, 0.8])):
        e = zeeman_levels(h, params, [1e-4 * n]).energies[0]
        assert (e[1] - e[0]) / (MU_B * 1e-4) == pytest.approx(g.along(n), rel=1e-5)


def test_phonon_energy_and_coupling_are_fitted():
    """Recovered from the vibronic levels of Yb3+ near a phonon that is close to a level."""
    ion = Ion("Yb3+", basis="multiplet")
    scheme = Hamiltonian(ion).solve({"B20": 250.0, "B40": -400.0, "B44": 700.0, "B60": 100.0,
                                     "B64": 150.0})

    def levels(p):
        mode = (p["energy"], {"B20": p["coupling"], "B43": 0.5 * p["coupling"]})
        energies = VibronicModel(scheme, [mode], n_quanta=3).energies
        return (energies - energies[0])[2:24:2]

    planted = {"energy": 1.05 * float(scheme.relative[1]), "coupling": 60.0}
    observed = levels(planted)
    result = fit(lambda p: levels(p) - observed, list(planted),
                 {"energy": 0.97 * planted["energy"], "coupling": 35.0})
    assert result.values == pytest.approx(planted, rel=1e-6)
    assert result.determined
