"""Other dopants: against Monte Carlo, small exact systems and published cases."""
import numpy as np
import pytest

from scipy.optimize import brentq

from starkfield import dopants as d
from starkfield import library
from starkfield.constants import H_SI, K_B_SI, MU_0, MU_B_SI
from starkfield.grade import Graded
from starkfield.hyperfine import SpinSystem
from starkfield.nuclei import moment

HBAR = H_SI / (2 * np.pi)
C2 = np.diag([-1.0, -1.0, 1.0])            # the two-fold axis b of Y2SiO5 in (D1, D2, b)
# two anisotropic moments (mu_B) of different directions, and two transition moments
M1, M2 = np.array([1.0, -2.0, 0.5]), np.array([-3.0, 0.5, 4.0])
T1 = np.array([1.0, 0.3 - 0.8j, 0.2j])
T2 = np.array([0.5j, 1.0, -0.7 + 0.2j])


def tensor(xx, yy, zz, xy, xz, yz):
    return np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])


# Er3+:Y2SiO5 site 1, axes (D1, D2, b). Ground: McAuslan et al., arXiv:1201.4610, p. 7 (from
# Guillot-Noel 2006); excited: Sun et al. 2008 as quoted in the supplement of arXiv:1809.01058
G_GROUND = tensor(2.92, 8.19, 5.52, -3.08, -3.68, 5.96)
G_EXCITED = tensor(1.95, 4.23, 7.89, -2.21, -3.58, 4.99)
Y_DENSITY = 1.83e22                        # Y per cm^3 of Y2SiO5 (Boettger 2006, Sec. II)


def spin(g):
    return SpinSystem.from_tensors(g=g)


def sphere(n=100):
    """(directions (3, n, 2n), weights) for an average over the sphere."""
    z, weight = np.polynomial.legendre.leggauss(n)
    phi = np.pi * np.arange(2 * n) / n
    s = np.sqrt(1 - z**2)[:, None]
    u = np.stack([s * np.cos(phi), s * np.sin(phi), np.broadcast_to(z[:, None], (n, 2 * n))])
    return u, weight[:, None] / (4 * n)


def element(a, u, b):
    """a . (3 u u^T - 1) . b* for directions u (3, ...)."""
    return 3 * np.tensordot(a, u, 1) * np.tensordot(np.conj(b), u, 1) - a @ np.conj(b)


def positions(rng, batch, n, radius):
    """(distances, directions) of n points at random in a ball, batch times."""
    r = radius * rng.random((batch, n)) ** (1 / 3)
    u = rng.normal(size=(3, batch, n))
    return r, u / np.linalg.norm(u, axis=0)


# ---------------------------------------------------------------- the average and the closed forms

def test_dipole_average():
    z = np.array([0, 0, 1.0])
    assert d.dipole_average(2 * z, 3 * z) == pytest.approx(6 * 4 / (3 * np.sqrt(3)), rel=1e-4)
    u, w = sphere()
    for a, b in ((M1, M2), (T1, T2)):
        value = d.dipole_average(a, b)
        assert value == pytest.approx((w * np.abs(element(a, u, b))).sum(), rel=1e-3)
        assert d.dipole_average(b, a) == pytest.approx(value, rel=1e-4)
        R = np.linalg.qr(np.random.default_rng(1).normal(size=(3, 3)))[0]
        assert d.dipole_average(R @ a, R @ b) == pytest.approx(value, rel=1e-3)
    assert d.dipole_average(T1 * np.exp(2j), T2) == pytest.approx(d.dipole_average(T1, T2))


def test_isotropic_spin_is_the_closed_form():
    """Klauder and Anderson for one kind of spin: 1/T2 = pi mu0 (g mu_B)^2 n p/(9 sqrt 3 hbar)."""
    g, n, p = 8.38, 3e17, 0.3
    dm = d.moments(spin(g * np.eye(3)), 0, 1, (0.1, 0.2, -0.3)).change
    rate = d.instantaneous_diffusion(dm, dm, n, p)
    exact = np.pi * MU_0 * (g * MU_B_SI) ** 2 * n * 1e6 * p / (9 * np.sqrt(3) * HBAR)
    assert rate.value == pytest.approx(exact, rel=1e-4)
    assert rate.factor == 1 and rate.unit == "1/s" and "static first-order" in rate.because


def test_echo_of_two_spins():
    """One flipped partner, exactly: two spins 1/2 with Ising coupling J (Hz), a pi/2 and a
    pulse of angle theta on the partner: the echo is 1 - p (1 - cos 2 pi J tau)."""
    sx, sz = np.array([[0, 1], [1, 0]]) / 2, np.diag([0.5, -0.5])
    sy = np.array([[0, -1j], [1j, 0]]) / 2
    one = np.eye(2)

    def turn(op, angle):
        return np.cos(angle / 2) * np.eye(4) - 2j * np.sin(angle / 2) * op

    J, tau, theta = 1.0, 0.37, 2.0
    free = np.diag(np.exp(-2j * np.pi * J * tau * np.diag(np.kron(sz, sz))))
    partner, central = np.kron(one, sx), np.kron(sx, one)
    U = (free @ turn(central, np.pi) @ turn(partner, theta) @ free
         @ turn(central, np.pi / 2) @ turn(partner, theta / 2))
    rho = U @ np.kron(sz, one) @ U.conj().T
    signal = abs(np.trace(rho @ np.kron(sx + 1j * sy, one)))
    p = np.sin(theta / 2) ** 2
    assert signal == pytest.approx(abs(1 - p * (1 - np.cos(2 * np.pi * J * tau))))


def test_shift_of_two_dipoles():
    """The shift used above, K |dm . D . dm'|/r^3 with K = mu0 mu_B^2/(4 pi h), from the exact
    levels of two anisotropic spins 50 angstrom apart in 1 T."""
    g1, g2 = G_GROUND, G_EXCITED
    B, r = np.array([1.0, 0, 0]), 50e-10
    u = np.array([0.3, -0.5, 0.8]) / np.linalg.norm([0.3, -0.5, 0.8])
    a, b = spin(g1), spin(g2)
    moments_of = [np.array([-h / (MU_B_SI / H_SI / 1e9) for h in s.H1]) for s in (a, b)]
    dipolar = -MU_0 / (4 * np.pi * r**3) * MU_B_SI**2 / H_SI / 1e9 * sum(
        (3 * u[i] * u[j] - (i == j)) * np.kron(moments_of[0][i], moments_of[1][j])
        for i in range(3) for j in range(3))
    H = (np.kron(a.hamiltonian(B), np.eye(2)) + np.kron(np.eye(2), b.hamiltonian(B)) + dipolar)
    E, V = np.linalg.eigh(H)
    va, vb = (np.linalg.eigh(s.hamiltonian(B))[1] for s in (a, b))
    energy = [[E[np.argmax(np.abs(np.kron(va[:, i], vb[:, k]).conj() @ V))] for k in (0, 1)]
              for i in (0, 1)]
    shift = (energy[1][1] - energy[0][1]) - (energy[1][0] - energy[0][0])
    dm, dn = (d.moments(s, 0, 1, B).change for s in (a, b))
    K = MU_0 * MU_B_SI**2 / (4 * np.pi * H_SI * r**3) / 1e9
    assert shift == pytest.approx(-K * element(dm, u, dn).real, rel=1e-3)


@pytest.mark.parametrize("groups, flipped", [([M1], 1.0), ([M1, M2], 0.5)])
def test_instantaneous_diffusion_monte_carlo(groups, flipped):
    """Ions at random positions, the echo is the mean of prod (1 - p + p cos)."""
    n = 1e17                                                        # cm^-3, each group
    rate = d.instantaneous_diffusion(M1, groups, [n] * len(groups), flipped).value
    tau = 1 / (2 * rate)                                            # so that E = 1/e
    K = MU_0 * MU_B_SI**2 / (4 * np.pi * H_SI)
    u, w = sphere(60)
    scale = 2 * np.pi * tau * K * max((w * np.abs(element(M1, u, m))).sum() for m in groups)
    radius = (600 * scale) ** (1 / 3)                               # beyond it: 0.1 % of the decay
    count = round(n * 1e6 * 4 * np.pi / 3 * radius**3)
    rng = np.random.default_rng(3)
    total, batches = 0.0, 200
    for _ in range(batches):
        product = 1.0
        for m in groups:
            r, direction = positions(rng, 100, count, radius)
            phase = 2 * np.pi * tau * K * element(M1, direction, m).real / r**3
            product = product * np.prod(1 - flipped * (1 - np.cos(phase)), axis=1)
        total += product.mean()
    assert -np.log(total / batches) == pytest.approx(1.0, abs=0.03)


def test_le_dantec_2021():
    """arXiv:2106.14974, supplement 1.8: Er:CaWO4, g = 8.38 in the ab plane, 0.7e13 cm^-3 ions,
    excitation bandwidth/linewidth taken as the flipped fraction. Their Eq. 11 has 5/2 where
    Klauder and Anderson have 4 pi^2/(9 sqrt 3) = 2.533, and prints 400, 190 and 31 ms."""
    dm = d.moments(spin(np.diag([8.38, 8.38, 1.247])), 0, 1, (0.05, 0.05, 0)).change
    for bandwidth, width, printed in ((0.25, 10, 0.4), (0.58, 11, 0.19), (0.58, 1.8, 0.031)):
        p = bandwidth / width
        theirs = 2.5 * 1e-7 * (8.38 * MU_B_SI) ** 2 / HBAR * 0.7e19 * p
        T2 = 1 / d.instantaneous_diffusion(dm, dm, 0.7e13, p).value
        assert 1 / theirs == pytest.approx(printed, rel=0.02)
        assert T2 * theirs == pytest.approx(2.5 / (4 * np.pi**2 / (9 * np.sqrt(3))), rel=1e-4)
        assert T2 == pytest.approx(printed, rel=0.03)


# ---------------------------------------------------------------- flip-flops

def test_golden_rule_of_a_pair():
    """Two spins with coupling V and a detuning drawn from two Lorentzian lines of width G: the
    mean transfer probability grows as W t with W = 4 pi V^2/G, which is |2 pi V|^2 F with
    F = 1/(pi G)."""
    G, V, t = 1.0, 1e-4, 50.0
    step = 1e-3
    detuning = np.arange(-2000, 2000, step) + step / 2
    weight = G / np.pi / (detuning**2 + G**2)
    full = detuning**2 + 4 * V**2
    transfer = (weight * 4 * V**2 / full * np.sin(np.pi * t * np.sqrt(full)) ** 2).sum() * step
    assert transfer == pytest.approx((2 * np.pi * V) ** 2 / (np.pi * G) * t, rel=0.02)


def test_flip_flop_rate_against_random_positions():
    """<exp(-t sum_j W_j)> over random positions is exp(-sqrt(R t)); two groups, one detuned."""
    n, width, detuning = [2e17, 1e17], 5e6, [0.0, 3e6]
    R = 10 * d.flip_flop_rate(T1, [T1, T2], n, width, detuning).value      # the golden rule itself
    rng = np.random.default_rng(5)
    radius = (100 / (sum(n) * 1e6)) ** (1 / 3)
    rates = []
    for _ in range(40):
        rate = 0.0
        for m, density, off in zip([T1, T2], n, detuning):
            count = round(density * 1e6 * 4 * np.pi / 3 * radius**3)
            r, u = positions(rng, 500, count, radius)
            overlap = width / (np.pi * (off**2 + width**2))
            coupling = MU_0 / (4 * np.pi) * MU_B_SI**2 * np.abs(element(T1, u, m)) / r**3
            rate = rate + ((coupling / HBAR) ** 2 * overlap).sum(axis=1)
        rates.append(rate)
    rates = np.concatenate(rates)
    for t in (0.1 / R, 1 / R, 4 / R):
        assert np.exp(-rates * t).mean() == pytest.approx(np.exp(-np.sqrt(R * t)), abs=0.01)
    assert np.median(rates) / R == pytest.approx(1.099, rel=0.03)


def car_lattice(t, in_one_state):
    """1/T_ff of Car et al., arXiv:1811.10285, Eq. 4 and 5 (8.4 n^2 is their lattice sum), for a
    spin linewidth of 5 MHz, which their Table I takes as 2 pi 5e6 1/s."""
    u, w = sphere()
    xi = (w * np.abs(element(t, u, t)) ** 2).sum()
    coupling = MU_0 / (4 * np.pi) * in_one_state * MU_B_SI**2
    return 2 * np.pi / HBAR**2 * coupling**2 * 8.4 * xi / (2 * np.pi * 5e6)


def test_car_2018():
    """Er:Y2SiO5 at 0.3 mT in the D1-D2 plane: the angular factor of their Eq. 10, their Table I
    (165 ms and 32 us for 10 ppm), and what our rate for random positions is next to theirs."""
    gx, gy, gz = 0.5, 1.5, 15.0                             # z along the field: Eq. 10 has no gz
    t = d.moments(spin(np.diag([gx, gy, gz])), 0, 1, (0, 0, 0.3e-3)).transition
    u, w = sphere()
    assert (w * np.abs(element(t, u, t)) ** 2).sum() == pytest.approx(
        (gx**4 + gy**4 - gx**2 * gy**2) / 20, rel=1e-6)

    ground = spin(G_GROUND)
    # Er of site 1 without nuclear spin (78 %), half of 10 ppm of Y, half of them in one state
    ions = 10e-6 * Y_DENSITY / 2 * 0.78
    lattice, ours = {}, {}
    for angle in range(0, 180):
        B = 3e-4 * np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle)), 0])
        t = d.moments(ground, 0, 1, B).transition
        lattice[angle] = car_lattice(t, ions / 2 * 1e6)
        if angle in (27, 133):
            ours[angle] = d.flip_flop_rate(t, t, ions, 5e6, 0.0)
    assert 1 / lattice[133] == pytest.approx(165e-3, rel=0.25)      # g 11.4 here, 11.7 there
    assert 1 / lattice[27] == pytest.approx(32e-6, rel=0.15)        # g 1.65 here, 1.7 there
    # Table I: 165 ms/32 us. The 1.4e4 of their text is this times 6.3/2.3, the two ends of the
    # linewidths of the band in their Fig. 4
    spread = max(lattice.values()) / min(lattice.values())
    assert spread == pytest.approx(165e-3 / 32e-6, rel=0.15)
    # (g_z/g_y)^4, which they give as about 1e4 for g_z = 10 g_y
    w = np.sort(np.abs(np.linalg.eigvalsh(G_GROUND)))
    assert w[2] / w[1] == pytest.approx(8.3, rel=0.01)
    assert spread == pytest.approx((w[2] / w[1]) ** 4, rel=0.02)
    for angle in (27, 133):
        golden = 10 * ours[angle].value
        assert golden / lattice[angle] == pytest.approx(6.2, rel=0.05)
    # their measurements: 10 times longer than their value where fastest, about equal where slowest
    for angle, measured in ((27, 10 * 32e-6), (133, 165e-3)):
        low, high = ours[angle].range
        assert low < 1 / measured < high


def test_welinski_and_boettger_flip_flops():
    """Welinski et al., arXiv:1802.03354: 50 ppm, 8.7 mT near D1, a 10 MHz line, 2.1e4 1/s fitted
    for the ground-state spins of site 1. Boettger et al. (2006): 0.02 %, along D1, "below the
    kilohertz level", with the same line width. Both inside the stated factor 30."""
    for o in (0, 1):
        ms, _ = welinski()
        for abundance in (1.0, 0.77):
            each = [50e-6 * Y_DENSITY / 4 * abundance] * 2
            detuning = [m.frequency - ms[o].frequency for m in ms]
            rate = d.flip_flop_rate(ms[o].transition, [m.transition for m in ms], each, 10e6,
                                    detuning)
            assert rate.factor == 30 and rate.range[0] < 2.1e4 < rate.range[1]
    ms = [d.moments(spin(g), 0, 1, (2.25, 0, 0)) for g in (G_GROUND, C2 @ G_GROUND @ C2)]
    each = [0.02e-2 * Y_DENSITY / 4] * 2
    detuning = [m.frequency - ms[0].frequency for m in ms]
    rate = d.flip_flop_rate(ms[0].transition, [m.transition for m in ms], each, 10e6, detuning)
    assert rate.range[0] < 1e3


# ---------------------------------------------------------------- spectral diffusion

def welinski():
    """(Moments of the ground doublets, of the excited one at 400 MHz) for the two orientations of
    site 1 at their field. 8 degrees from D1 the g factors are those they give to +-0.3."""
    polar, azimuth = np.radians([93.0, 7.5])
    B = 8.7e-3 * np.array([np.sin(polar) * np.cos(azimuth), np.sin(polar) * np.sin(azimuth),
                           np.cos(polar)])
    ground = [d.moments(spin(g), 0, 1, B) for g in (G_GROUND, C2 @ G_GROUND @ C2)]
    excited = d.moments(spin(C2 @ G_EXCITED @ C2), 0, 1, B)
    to_g = H_SI / (MU_B_SI * 8.7e-3)
    assert [m.frequency * to_g for m in ground] == pytest.approx([4.75, 3.85], abs=0.3)
    assert excited.frequency * to_g == pytest.approx(3.27, abs=0.3)
    return ground, excited


def test_width_isotropic_is_boettger_eq_8_and_9():
    gg, ge, env, n, B, T = 6.1, 5.0, 6.1, 1.8e18, 2.25, 1.6
    dm = np.array([0, 0, (ge - gg) / 2])
    splitting = env * MU_B_SI * B / H_SI
    width = d.spectral_diffusion(dm, (0, 0, env), n, splitting, T)
    eq8 = np.pi / (9 * np.sqrt(3)) * MU_0 * (gg - ge) * env * MU_B_SI**2 * n * 1e6 / H_SI
    sech2 = np.cosh(env * MU_B_SI * B / (2 * K_B_SI * T)) ** -2
    assert width.value == pytest.approx(eq8 * sech2, rel=1e-4)
    assert d.spectral_diffusion(dm, (0, 0, env), n, splitting, 0).value == 0


def test_published_widths():
    """Er:Y2SiO5. Boettger et al. (2006), B along D1, Table I: Gamma_max = 4680, 820 and 240 kHz
    for 0.02, 0.005 and 0.0015 % (1.6 K fits), and 174 kHz at 3 T, 4.2 K, 0.005 % (p. 11).
    Welinski et al.: 430 kHz for 50 ppm, an excited-state spin, the ground-state spins of site 1
    as partners (site 2 flips too fast to count). All inside the stated factor 15; theirs is not
    inside 10. The two orientations of site 1 have different moments."""
    ground = [spin(g) for g in (G_GROUND, C2 @ G_GROUND @ C2)]
    excited = spin(G_EXCITED)
    B = (3.0, 0, 0)
    env = [d.moments(s, 0, 1, B) for s in ground]
    dm = moment(excited, 0, B) - moment(ground[0], 0, B)
    partners = [m.change for m in env]
    for percent, printed in ((0.02, 4680), (0.005, 820), (0.0015, 240)):
        each = [percent / 100 * Y_DENSITY / 4] * 2          # half on site 1, two orientations
        full = d.spectral_diffusion(dm, partners, each, 0.0, 1.6)       # both states equally filled
        assert full.factor == 15 and full.range[0] < printed * 1e3 < full.range[1]
    each = [0.005e-2 * Y_DENSITY / 4] * 2
    at_3T = d.spectral_diffusion(dm, partners, each, [m.frequency for m in env], 4.2)
    assert at_3T.range[0] < 174e3 < at_3T.range[1]
    ms, observed = welinski()
    width = d.spectral_diffusion(observed.change, [m.change for m in ms],
                                 [50e-6 * Y_DENSITY / 4] * 2, [m.frequency for m in ms], 1.9)
    assert width.range[0] < 430e3 < width.range[1]


def test_boettger_parameters():
    """Their Eq. 7 and 11 with Table I (0.02 %, 1.6 K, 2.25 T): the echo of the module has
    amplitude 1/e at 2 tau = T_M, and its square is their intensity, Eq. 3, with the exact share of
    the width where their Eq. 4 has rate tau + 1 - q."""
    g, B, T = 6.1, 2.25, 1.6
    x = g * MU_B_SI * B / (2 * K_B_SI * T)
    width = 4680e3 / np.cosh(x) ** 2
    rate = 0.9e3 + 1.14e-3 * 1e3 * g**3 * B**5 / np.tanh(x)
    assert rate == pytest.approx(15.8e3, rel=0.01)
    T_M, exponent = d.phase_memory(width, rate, linewidth=3.2e3)
    assert 25e-6 < T_M.value < 35e-6 and 1 < exponent < 2
    echo = d.diffusion_echo(T_M.value / 2, width, rate, linewidth=3.2e3)
    assert echo == pytest.approx(np.exp(-1))
    tau, wait = 5e-6, 1e-4
    q = np.exp(-rate * wait)
    share = telegraph_share(rate * tau, wait / tau)
    echo = d.diffusion_echo(tau, width, rate, wait, 3.2e3)
    assert echo**2 == pytest.approx(np.exp(-4 * np.pi * tau * (3.2e3 + width / 2 * share)))
    assert share == pytest.approx(q * rate * tau + 1 - q, rel=2e-3)     # first order in rate tau
    assert rate * tau + 1 - q - share > 0.9 * (1 - q) * rate * tau      # Eq. 4 as printed


def telegraph_share(rate, waiting):
    """S of one telegraph neighbour exactly, tau = 1, w = rate/2 the flip rate. A neighbour of
    shift v gives E = p^2 + q r^2 (its 2 x 2 transfer matrices over the two delays; q = exp(-rate
    waiting) is what it keeps over the waiting time), p = e^-w (cosh mu + w sinh mu / mu),
    r = e^-w v sinh mu / mu, mu^2 = w^2 - v^2. A Poisson gas decays with int (1 - E) dv/v^2, which
    is pi/2 when nothing is left of the echo's refocusing."""
    w, q, step, top = rate / 2, np.exp(-rate * waiting), 0.01, 2000.0
    v = np.arange(step / 2, top, step)
    mu = np.sqrt((w * w - v * v).astype(complex))
    mu[np.abs(mu) < 1e-9] = 1e-9
    p = np.exp(-w) * (np.cosh(mu) + w * np.sinh(mu) / mu)
    r = np.exp(-w) * v * np.sinh(mu) / mu
    tail = (1 - np.exp(-rate) * (1 + q) / 2) / top
    return 2 / np.pi * (((1 - (p**2 + q * r**2).real) / v**2).sum() * step + tail)


@pytest.mark.parametrize("rate", [0.01, 0.05, 0.25, 1.0, 3.0, 10.0, 100.0])
def test_echo_of_one_rate_is_the_exact_telegraph_echo(rate):
    """At every rate tau and waiting time, also 0 < waiting < tau (tau = 1)."""
    for waiting in (0.0, 0.3, 1 / rate, 50 / rate):
        ours = -np.log(d.diffusion_echo(1.0, 1.0, rate, waiting)) / np.pi
        assert ours == pytest.approx(telegraph_share(rate, waiting), rel=2e-4)


def test_fast_neighbours_are_not_harmless():
    """Narrowing goes only as 1/sqrt(rate tau): a group at rate tau = 10 or 100 shows more of its
    width than a group at 0.05. Far out the share is 2 sqrt(2/(pi rate tau))."""
    share = {x: -np.log(d.diffusion_echo(1.0, 1.0, x)) / np.pi for x in (0.05, 10.0, 100.0, 1e8)}
    assert [share[x] for x in (0.05, 10.0, 100.0)] == pytest.approx([0.048, 0.471, 0.159], rel=0.01)
    assert share[1e8] == pytest.approx(2 * np.sqrt(2 / (np.pi * 1e8)), rel=1e-4)


@pytest.mark.parametrize("width, rate, waiting", [(6000, 1000, 0.0), (1e4, 1e6, 0.0),
                                                  (1e4, 1e4, 3e-5), (2e5, 5e5, 1e-2)])
def test_phase_memory_of_one_rate_is_exact(width, rate, waiting):
    """Printed with factor 1, so it must be the root of the exact echo."""
    T_M, _ = d.phase_memory(width, rate, waiting)
    tau = T_M.value / 2
    assert T_M.factor == 1
    assert np.pi * tau * width * telegraph_share(rate * tau, waiting / tau) == \
        pytest.approx(1, rel=1e-3)


@pytest.mark.parametrize("rate, flips, waiting", [(0, 0, 0), (0, 1e3, 0), (1e3, 0, 1e-3),
                                                  (1e2, 1e5, 1e-4), (0, 1e3, 10.0)])
def test_exponent_rises_with_tau(rate, flips, waiting):
    """So a phase memory time is the only one."""
    tau = np.geomspace(1e-9, 1e3, 400)
    exponent = -np.log(d.diffusion_echo(tau, 1e-3, rate, waiting, flip_flops=flips))
    assert (np.diff(exponent) >= 0).all()
    if not rate and not flips:
        assert not exponent.any() and d.phase_memory(1e4, 0.0)[0].value == np.inf


@pytest.mark.parametrize("waiting", [0.0, 1.0, 40.0])
def test_no_jump_at_no_flip_flops(waiting):
    for rate in (0.0, 0.2):
        one = d.diffusion_echo(1.0, 0.3, rate, waiting)
        assert d.diffusion_echo(1.0, 0.3, rate, waiting, flip_flops=1e-20) == \
            pytest.approx(one, rel=1e-9)


@pytest.mark.parametrize("rate_tau, waiting", [(0.1, 0.0), (0.25, 0.0), (0.02, 50.0), (0.25, 4.0),
                                              (3.0, 0.0), (10.0, 0.5), (3.0, 4.0)])
def test_diffusion_echo_monte_carlo(rate_tau, waiting):
    """Partners at random positions whose states flip at random (Poisson) times."""
    tau, rate = 1.0, rate_tau
    end = 2 * tau + waiting
    # a width that makes the exponent of the form 1
    width = 1 / -np.log(d.diffusion_echo(tau, 1.0, rate, waiting))
    exponent = -np.log(d.diffusion_echo(tau, width, rate, waiting))
    assert exponent == pytest.approx(1)
    dm = np.array([0, 0, 1.0])
    n = 1e18 * width / d.spectral_diffusion(dm, dm, 1e18, 0.0, 1.0).value     # gives ``width``
    K = MU_0 * MU_B_SI**2 / (4 * np.pi * H_SI)
    rng = np.random.default_rng(7)
    u, w = sphere(60)
    mean = (w * np.abs(element(dm, u, dm))).sum()
    radius = (150 * 2 * np.pi * tau * K * mean) ** (1 / 3)      # beyond it: under 0.5 %
    count = round(n * 1e6 * 4 * np.pi / 3 * radius**3)
    total, batches = 0.0, 400                                   # standard error about 0.01
    for _ in range(batches):
        r, direction = positions(rng, 100, count, radius)
        shift = K * element(dm, direction, dm).real / r**3
        flips = rng.poisson(rate / 2 * end, (100, count))           # R = 2 w
        times = np.sort(np.where(np.arange(flips.max())[:, None, None] < flips,
                                 end * rng.random((flips.max(), 100, count)), end), axis=0)
        edges = np.concatenate([np.zeros((1, 100, count)), times, np.full((1, 100, count), end)])
        sign = (-1.0) ** np.arange(len(edges) - 1)[:, None, None]

        def integral(a, b):
            return (sign * np.diff(np.clip(edges, a, b), axis=0)).sum(axis=0)

        # the two starting states of a partner are equally likely: the mean over them is a cosine
        phase = np.pi * shift * (integral(0, tau) - integral(tau + waiting, end))
        total += np.prod(np.cos(phase), axis=1).mean()
    assert -np.log(total / batches) == pytest.approx(1.0, abs=0.03)


def telegraph(rng, w):
    """For each rate in w: the integral over (0, 1) of a +-1 that starts at 1 and flips at random
    at that rate, and its value at the end."""
    k = rng.poisson(w)
    index = np.arange(k.max())[:, None]
    times = np.sort(np.where(index < k, rng.random((k.max(), len(w))), 1.0), axis=0)
    edges = np.concatenate([np.zeros((1, len(w))), times, np.ones((1, len(w)))])
    signs = (-1.0) ** np.arange(len(edges) - 1)[:, None]
    return (signs * np.diff(edges, axis=0)).sum(axis=0), (-1.0) ** k


@pytest.mark.parametrize("rate, flip_flops, waiting", [
    (0.0, 0.01, 0.0), (0.0, 0.25, 0.0), (0.05, 0.1, 50.0), (0.0, 0.25, 1.0), (0.0, 0.1, 4.0),
    (0.125, 0.125, 4.0), (0.0, 4.0, 0.0), (0.0, 1.0, 0.5), (10.0, 10.0, 0.0), (0.0, 30.0, 4.0)])
def test_flip_flop_bath_monte_carlo(rate, flip_flops, waiting):
    """Neighbours at random positions, each with its own rate: ``rate`` plus one drawn from Levy's
    law of index 1/2, (R/2)/Z^2 with Z normal, whose mean of exp(-rate t) is exp(-sqrt(R t)). A
    Poisson gas decays by exp(-n int d^3r (1 - <cos phase>)). With the shift K el(u)/r^3 and
    s = r^3/(K |el|) the integral over r is (4 pi/3) K <|el|> int ds (1 - <cos(phase at 1/s)>),
    which is sampled with the density 1/(1 + s)^2. tau = 1."""
    bath = dict(waiting=waiting, flip_flops=flip_flops)
    width = 1 / -np.log(d.diffusion_echo(1.0, 1.0, rate, **bath))    # the exponent of the form is 1
    assert -np.log(d.diffusion_echo(1.0, width, rate, **bath)) == pytest.approx(1)
    dm = np.array([0, 0, 1.0])
    n = 1e18 * width / d.spectral_diffusion(dm, dm, 1e18, 0.0, 1.0).value     # gives ``width``
    u, w = sphere(60)
    K = MU_0 * MU_B_SI**2 / (4 * np.pi * H_SI)
    static = n * 1e6 * 4 * np.pi / 3 * K * (w * np.abs(element(dm, u, dm))).sum()
    rng = np.random.default_rng(11)
    total, chunks, size = 0.0, 8, 100_000
    for _ in range(chunks):
        own = flip_flops / 2 / rng.standard_normal(size) ** 2
        each = (rate + own) / 2                                     # w = R/2
        fast, slow = each > 100, np.minimum(each, 100.0)
        first, sign = telegraph(rng, slow)
        second, _ = telegraph(rng, slow)
        # the integrals of a fast one are normal (central limit), of variance (1 - 1/(2 w))/w
        w_fast = np.maximum(each, 100.0)
        sigma = np.sqrt((1 - 0.5 / w_fast) / w_fast)
        first, second = (np.where(fast, sigma * rng.standard_normal(size), i)
                         for i in (first, second))
        # during the waiting time only the parity of the number of flips matters
        sign = sign * np.where(rng.random(size) < -np.expm1(-2 * each * waiting) / 2, -1, 1)
        x = rng.random(size)
        s = x / (1 - x)
        phase = np.pi / s * (first - sign * second)
        total += ((1 - np.cos(phase)) * (1 + s) ** 2).mean()
    assert static * total / chunks == pytest.approx(1.0, abs=0.02)


def test_phase_memory_of_a_flip_flop_bath():
    """While flip_flops tau is small the exponent goes as tau^1.5: x = 1.5 and T_M as R^(-1/3)."""
    T_M, x = d.phase_memory(1e8, 0.0, flip_flops=1e3)
    short = (np.pi * 1e8 * 0.748 * np.sqrt(1e3)) ** (-2 / 3)
    assert T_M.value == pytest.approx(2 * short, rel=0.02) and x == pytest.approx(1.5, abs=0.01)
    assert d.diffusion_echo(T_M.value / 2, 1e8, 0.0, flip_flops=1e3) == pytest.approx(np.exp(-1))
    graded = d.phase_memory(Graded(1e8, "Hz", 15, "width"), 0.0,
                            flip_flops=Graded(1e3, "1/s", 30, "flips"))[0]
    assert graded.factor == pytest.approx((15 * np.sqrt(30)) ** (2 / 3), rel=0.03)
    assert graded.because == "width; flips"


# ---------------------------------------------------------------- where the moments hold

def test_holds_of_a_doublet(caplog):
    """Spin 1/2, g = 2: the change of moment is -2 along B, so a field (holds, 0, 0) on top of
    (0, 0, B) turns it by 0.1: ``holds`` = B/10, and there it has changed by 10 %."""
    two = spin(2 * np.eye(3))
    at = d.moments(two, 0, 1, (0, 0, 1e-4))
    assert at.holds == pytest.approx(1e-5) and "holds only" in caplog.text
    moved = d.moments(two, 0, 1, (at.holds, 0, 1e-4)).change
    assert np.linalg.norm(moved - at.change) / 2 == pytest.approx(0.1, rel=0.01)
    caplog.clear()
    assert d.moments(two, 0, 1, (0, 0, 0.1)).holds == pytest.approx(0.01) and not caplog.text


def test_er167_at_zero_field(caplog):
    """167Er:Y2SiO5 site 1 at B = 0: the levels have no moment there, and 1 uT, which the
    neighbours make, gives them one of 10 mu_B. A zero rate must not pass."""
    er = library.load("er167-y2sio5-1-z1-mcauslan2012").spin_hamiltonian().system()
    for b in (1, 15):
        caplog.clear()
        zero = d.moments(er, 0, b)
        assert zero.holds < 1e-9 and "holds only" in caplog.text
        with pytest.raises(ValueError, match="flip-flops with like ions"):
            d.instantaneous_diffusion(zero.change, zero.change, 1e16, 1.0)
        assert np.linalg.norm(d.moments(er, 0, b, (1e-6, 0, 0)).change) > 5
        caplog.clear()
        assert d.moments(er, 0, b, (8.7e-3, 0, 0)).holds > 1e-4 and not caplog.text


def test_clock_point(caplog):
    """An anisotropic spin 1/2 with I = 1/2 at B = 0: four levels of no moment. The first-order
    coupling is gone, and both rates say so."""
    clock = SpinSystem.from_tensors(g=2 * np.eye(3), A=np.diag([1.0, 2.0, 4.0]), I=0.5)
    at = d.moments(clock, 0, 1)
    assert at.holds < 1e-9 and "holds only" in caplog.text
    with pytest.raises(ValueError, match="second-order shifts"):
        d.instantaneous_diffusion(at.change, M1, 1e17, 1.0)
    with pytest.raises(ValueError, match="clock transition"):
        d.spectral_diffusion(at.change, M1, 1e17, 1e9, 1.0)
    assert d.flip_flop_rate(at.transition, at.transition, 1e17, 1e6, 0).value > 0


def test_phase_memory_and_grades():
    T_M, x = d.phase_memory(1e6, 1.0)             # rate tau = 6e-4: S is rate tau
    assert T_M.value == pytest.approx(2 / np.sqrt(np.pi * 1e6), rel=1e-3)
    assert x == pytest.approx(2, rel=1e-3)
    assert T_M.factor == 1
    T_M, x = d.phase_memory(0.0, 1e3, linewidth=100.0)
    assert T_M.value == pytest.approx(1 / (np.pi * 100)) and x == pytest.approx(1)
    never = d.phase_memory(0.0, 0.0)[0]
    assert never.value == np.inf and "no decay" in str(never)
    still = d.phase_memory(Graded(1e4, "Hz", 15, "width"), 0.0, linewidth=100.0)[0]   # no rates
    assert still.value == pytest.approx(1 / (np.pi * 100)) and still.factor == pytest.approx(1)
    width, rate = Graded(1e4, "Hz", 2, "width"), Graded(1e3, "1/s", 100, "rate")
    T_M, _ = d.phase_memory(width, rate)
    assert T_M.factor == pytest.approx(np.sqrt(200), rel=0.1)    # sqrt(200) for small rate tau
    assert T_M.because == "width; rate"
    # x against the slope of ln(-ln E)
    T_M, x = d.phase_memory(1e4, 1e3, waiting=1e-3, linewidth=200.0)
    tau = T_M.value / 2 * np.array([0.999, 1.001])
    y = np.log(-np.log(d.diffusion_echo(tau, 1e4, 1e3, 1e-3, 200.0)))
    assert x == pytest.approx((y[1] - y[0]) / np.log(tau[1] / tau[0]), rel=1e-4)


@pytest.mark.parametrize("rate, flips", [(1.0, 0), (100.0, 0), (1e3, 0), (1e6, 0), (0, 10.0),
                                         (0, 1e6)])
def test_no_spectral_diffusion_to_speak_of(rate, flips):
    """Er:CaWO4 at 10 mK, 0.7e13 cm^-3: a width of 4.8e-15 Hz. No refusal and no error, a huge
    time (or inf): the echo is lost by something else."""
    width = Graded(4.8e-15, "Hz", 15, "width")
    T_M, _ = d.phase_memory(width, graded(rate, 30, "rate"),
                            flip_flops=graded(flips, 30, "flips"))
    assert T_M.value > 1e20 and np.isfinite(T_M.factor) and str(T_M)
    assert d.diffusion_echo(1.0, width.value, rate, flip_flops=flips) == pytest.approx(1)
    assert d.phase_memory(width, 0.0)[0].value == np.inf


# ---------------------------------------------------------------- the range of a phase memory time

@pytest.fixture(scope="module")
def exact():
    """A function: T_M for neighbours with the rate ``rate`` plus their own from Levy's law of
    ``flips``, without the module's closed form. One neighbour has the share (1 - q) M + q D, q
    what it keeps over the waiting time, M and D tabulated from its transfer matrices."""
    at = np.geomspace(1e-3, 1e3, 121)
    M, D = np.array([[telegraph_share(x, w) for x in at] for w in (1e30, 0.0)])
    def shares(x):
        small, large = x < at[0], x > at[-1]
        fall = np.sqrt(at[-1] / np.maximum(x, at[-1]))          # both go as x^-1/2 far out
        return (np.where(small, 1.0, np.where(large, M[-1] * fall, np.interp(np.log(x + 1e-300),
                                                                             np.log(at), M))),
                np.where(small, x, np.where(large, D[-1] * fall, np.interp(np.log(x + 1e-300),
                                                                           np.log(at), D))))

    u = np.arange(np.log(1e-7), np.log(9.0), 0.02)
    z = np.exp(u)
    weight = np.sqrt(2 / np.pi) * np.exp(-z**2 / 2) * z * 0.02      # half of a normal Z

    def memory(width, rate, flips, waiting, linewidth=0.0):
        own = rate + flips / (2 * z**2)
        q = np.exp(-own * waiting)

        def over(tau):
            M, D = shares(own * tau)
            share = weight @ ((1 - q) * M + q * D) / weight.sum()
            return 2 * np.pi * tau * (linewidth + width / 2 * share) - 1

        high = 1e-12
        while over(high) < 0:
            high *= 10
        return 2 * brentq(over, high / 10 if high > 1e-12 else 0.0, high, xtol=1e-30)

    return memory


def graded(value, factor, name):
    return Graded(value, "", factor, name) if value else 0.0


@pytest.mark.parametrize("waiting", [0.0, "tau", 1e-3, 0.1])
@pytest.mark.parametrize("width, rate, flips", [
    (1e5, 0, 1e2), (1e5, 0, 1e3), (1e5, 0, 1e4), (2e6, 0, 1e5), (2e7, 0, 1e6),
    (1e5, 1e3, 0), (1e5, 1e4, 0), (1e5, 3e3, 3e3)])
def test_range_of_phase_memory_holds_the_exact_value(exact, width, rate, flips, waiting):
    """Every value of the graded inputs, not only their ends, gives a T_M inside the range, and the
    larger side of the range is reached. 0.1 %: what the table of ``exact`` is good to."""
    if waiting == "tau":
        waiting = d.phase_memory(width, rate, flip_flops=flips)[0].value / 2
    T_M, _ = d.phase_memory(graded(width, 15, "width"), graded(rate, 30, "rate"), waiting,
                            flip_flops=graded(flips, 30, "flips"))
    low, high = T_M.range
    values = [exact(w, rate * f, flips * f, waiting)
              for w in (width / 15, width, width * 15) for f in np.geomspace(1 / 30, 30, 9)]
    assert low * 0.999 <= min(values) and max(values) <= high * 1.001
    if not (rate and flips):                    # with both, f moves them together
        nominal = exact(width, rate, flips, waiting)
        assert T_M.value == pytest.approx(nominal, rel=1e-3)
        assert T_M.factor == pytest.approx(max(max(values) / nominal, nominal / min(values)),
                                           rel=0.01)


def test_range_after_a_long_wait(exact):
    """After a long wait more flips narrow the line, and T_M grows with R: the two corners of the
    inputs are then not the ends of the range."""
    flips = Graded(1e4, "1/s", 30, "flips")
    T_M, _ = d.phase_memory(1e5, 0.0, waiting=0.1, flip_flops=flips)
    assert T_M.factor >= 1
    for f in np.geomspace(1 / 30, 30, 61):
        assert T_M.range[0] * 0.999 <= exact(1e5, 0.0, 1e4 * f, 0.1) <= T_M.range[1] * 1.001


# ---------------------------------------------------------------- limits and inputs

def test_limits_and_groups():
    z = (0, 0, 1.0)
    assert d.instantaneous_diffusion(M1, M2, 0, 1).value == 0
    assert d.instantaneous_diffusion(M1, (0, 0, 0), 1e17, 1).value == 0
    assert d.flip_flop_rate(T1, T1, 0, 1e6, 0).value == 0
    assert d.spectral_diffusion(z, z, 1e17, 1e10, 1e-9).value == 0
    one = d.instantaneous_diffusion(M1, M2, 3e17, 0.4).value
    two = d.instantaneous_diffusion(M1, [M2, M2], [1e17, 2e17], 0.4).value
    assert two == pytest.approx(one)
    one = d.flip_flop_rate(T1, T2, 3e17, 1e6, 2e5).value
    assert d.flip_flop_rate(T1, [T2, T2], [1e17, 2e17], 1e6, 2e5).value == pytest.approx(one)
    # everything turned together
    R = np.linalg.qr(np.random.default_rng(2).normal(size=(3, 3)))[0]
    B = np.array([0.1, -0.2, 0.3])
    plain = d.moments(spin(G_GROUND), 0, 1, B)
    turned = d.moments(spin(R @ G_GROUND), 0, 1, R @ B)
    assert np.allclose(turned.change, R @ plain.change)
    assert d.flip_flop_rate(turned.transition, turned.transition, 1e17, 1e6, 0).value == \
        pytest.approx(d.flip_flop_rate(plain.transition, plain.transition, 1e17, 1e6, 0).value,
                      rel=1e-3)


@pytest.mark.parametrize("call, words", [
    (lambda: d.instantaneous_diffusion(M1, M2, -1, 1), "density"),
    (lambda: d.instantaneous_diffusion(M1, M2, 1e25, 1), "density"),
    (lambda: d.instantaneous_diffusion(M1, [M1, M2], 1e17, 1), "one for each of the 2"),
    (lambda: d.instantaneous_diffusion(M1, M2, 1e17, 50), "excited"),
    (lambda: d.instantaneous_diffusion((1, 0), M2, 1e17, 1), "3-vector"),
    (lambda: d.instantaneous_diffusion(T1, M2, 1e17, 1), "change of moment is real"),
    (lambda: d.spectral_diffusion(M1, T2, 1e17, 1e9, 1), "change of moment is real"),
    (lambda: d.flip_flop_rate(d.moments(spin(np.eye(3)), 0, 1, (0, 0, 1)), T1, 1e17, 1e6, 0),
     "give .change or .transition"),
    (lambda: d.flip_flop_rate(T1, T1, 1e17, 0, 0), "width"),
    (lambda: d.flip_flop_rate(T1, T1, 1e17, 1e6, [0, 1]), "detuning"),
    (lambda: d.spectral_diffusion(M1, M2, 1e17, 1e10, -1), "temperature"),
    (lambda: d.phase_memory(1e4, d.flip_flop_rate(T1, T1, 1e17, 1e6, 0)), "as flip_flops"),
    (lambda: d.instantaneous_diffusion((0, 0, 0), M2, 1e17, 1), "clock transition"),
    (lambda: d.diffusion_echo(1e-6, Graded(1e4, "Hz", 2, "w"), 1e3), "value"),
    (lambda: d.moments(spin(np.eye(3)), 0, 0, (0, 0, 1)), "same level"),
    (lambda: d.moments(spin(np.eye(3)), 0, 1), "degenerate"),
])
def test_refused(call, words):
    with pytest.raises(ValueError, match=words):
        call()
