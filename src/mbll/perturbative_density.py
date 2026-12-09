"""Weak-field expansion of the occupied projector in weak_field_density_nth_order.tex.

The local algebra uses b = eB/hbar in inverse square Angstroms. Outputs use
the signed dimensionless flux per chemical cell, phi = b * area / (2*pi).
"""
from collections import defaultdict
from dataclasses import asdict
from functools import lru_cache
from math import comb, factorial
import numpy as np
from scipy.linalg import eigh, eigvalsh
from .geometry import FLUX_QUANTUM_T_A2
from .resume import digest
from .storage import save_npz
from .zero_field import PlaneWaveModel


def _partial_orders(maximum):
    for degree in range(maximum+1):
        for y in range(degree+1):
            yield degree-y, y


def _star_products(field_order, x, y):
    """Leibniz terms of d_x^x d_y^y [X star Y] at one power of b.

    Keys are (field power, Cartesian x derivatives, Cartesian y derivatives).
    Field coefficients already include 1/n!, while momentum derivatives are raw.
    """
    multiplicities = defaultdict(int)
    for s in range(field_order+1):
        for a in range(field_order-s+1):
            b = field_order-a-s
            for ell in range(s+1):
                magnetic = (-1)**ell*comb(s, ell)
                for i in range(x+1):
                    for j in range(y+1):
                        left = (a, i+s-ell, j+ell)
                        right = (b, x-i+ell, y-j+s-ell)
                        multiplicities[left, right] += magnetic*comb(x, i)*comb(y, j)
    for (left, right), count in multiplicities.items():
        if count:
            s = field_order-left[0]-right[0]
            yield left, right, count*(-.5j)**s/factorial(s)


@lru_cache(maxsize=4)
def _response_plan(order):
    """Common contractions for all k, ordered so every input is already known."""
    steps = []
    root = (0, 0, 0)
    for n in range(order+1):
        for x, y in _partial_orders(order-n):
            target = (n, x, y)
            if target == root:
                continue
            # Products with an undifferentiated P or H at order zero are
            # handled exactly by the diagonal occupations and band energies.
            products = [(l, r, c) for l, r, c in _star_products(*target)
                        if l != root and r != root]
            # In P star P, reversed products are Hermitian adjoints.
            pairs = [(l, r, c/2 if l == r else c) for l, r, c in products if l <= r]
            steps.append((target, pairs, products))
    return steps


def _block_coefficients(energies, occupied, h_derivatives, order):
    """Full Hermitian band-basis P_1,...,P_order from the two projector identities.

    h_derivatives[n,x,y] is the Cartesian derivative of the stripped H_n,
    rotated from the fixed orbital basis at this k. Missing derivatives are zero.
    """
    energies = np.asarray(energies, dtype=float)
    o, e = slice(0, occupied), slice(occupied, None)
    inv_gap = 1./(energies[o, None]-energies[None, e])
    shape = (len(energies), len(energies))
    projectors = {}
    for target, pairs, products in _response_plan(order):
        # Idempotency fixes the occupied/occupied and empty/empty blocks.
        known = np.zeros(shape, complex)
        for left, right, c in pairs:
            known += c*(projectors[left] @ projectors[right])
        matrix = known+known.conj().T
        matrix[o, o] *= -1
        # The occupied/empty block of -[H_target,P_0] is +H_target[occ,emp].
        stationarity = np.zeros(inv_gap.shape, complex)
        if target in h_derivatives:
            stationarity += h_derivatives[target][o, e]
        for left, right, c in products:
            h = h_derivatives.get(left)
            if h is None:
                continue
            p = projectors[right]
            stationarity -= c*(h[o, :] @ p[:, e])
            stationarity += c.conjugate()*(p[o, :] @ h[:, e])
        matrix[o, e] = stationarity*inv_gap
        matrix[e, o] = matrix[o, e].conj().T
        projectors[target] = matrix
    return tuple(projectors[n, 0, 0] for n in range(1, order+1))


@lru_cache(maxsize=8)
def _graph_plan(order, h_keys):
    """Index the Leibniz products for the graph equation in one fixed band frame."""
    steps = []
    slots = {}
    for target, _, products in _response_plan(order):
        left = np.array([slots[l] for l, r, c in products], dtype=np.intp)
        right = np.array([slots[r] for l, r, c in products], dtype=np.intp)
        weights = np.array([c for l, r, c in products], dtype=complex)
        h_terms = []
        for key in h_keys:
            if key in slots:
                mask = left == slots[key]
                if mask.any():
                    h_terms.append((key, right[mask], weights[mask]))
        slots[target] = len(steps)
        steps.append((target, (left, right, weights), h_terms))
    return steps


def _known_product(a, b, indices):
    """Coefficient of a star product with its two undifferentiated endpoints removed."""
    left, right, weights = indices
    if not len(weights):
        return np.zeros((a.shape[1], b.shape[2]), complex)
    weighted = a[left]*weights[:, None, None]
    inner = len(weights)*a.shape[2]
    return weighted.transpose(1, 0, 2).reshape(a.shape[1], inner) @ b[right].reshape(inner, b.shape[2])


def _graph_coefficients(energies, occupied, h_derivatives, order):
    """P = S star (S† star S)^(-1) star S†, with graph columns S = (I,T)^t."""
    plan = _graph_plan(order, tuple(sorted(h_derivatives)))
    empty = len(energies)-occupied
    inv_gap = 1./(energies[None, :occupied]-energies[occupied:, None])
    # Entries are raw Cartesian derivatives of field coefficients at a single k.
    # T has zero constant term in this local frame. The constant Gram matrix
    # and its inverse are identities, handled explicitly in the recursion.
    graph = np.zeros((len(plan), empty, occupied), complex)
    adjoint = np.empty((len(plan), occupied, empty), complex)
    effective = np.zeros((len(plan), occupied, occupied), complex)
    gram = np.empty_like(effective)
    inverse = np.empty_like(effective)
    lower = np.empty_like(graph)
    result = []
    for i, (target, indices, h_terms) in enumerate(plan):
        # H star S = S star h with h = H_oo + H_oe star T.
        source = -_known_product(graph, effective, indices)
        h = h_derivatives.get(target)
        if h is not None:
            effective[i] = h[:occupied, :occupied]
            source += h[occupied:, :occupied]
        for key, right, weights in h_terms:
            t = (weights @ graph[right].reshape(len(right), -1)).reshape(empty, occupied)
            action = h_derivatives[key][:, occupied:] @ t
            effective[i] += action[:occupied]
            source += action[occupied:]
        graph[i] = source*inv_gap
        adjoint[i] = graph[i].conj().T
        gram[i] = _known_product(adjoint, graph, indices)
        inverse[i] = -gram[i]-_known_product(gram, inverse, indices)
        lower[i] = graph[i]+_known_product(graph, inverse, indices)
        if target[1:] == (0, 0):
            ee = _known_product(lower, adjoint, indices)
            result.append(np.block([[(inverse[i]+inverse[i].conj().T)/2, lower[i].conj().T],
                                    [lower[i], (ee+ee.conj().T)/2]]))
    return tuple(result)


def projector_coefficients(energies, occupied, h_derivatives, order):
    """Full P_1,...,P_order in the fixed band frame, including all off-diagonal elements."""
    if order <= 4:
        return _block_coefficients(energies, occupied, h_derivatives, order)
    return _graph_coefficients(np.asarray(energies), occupied, h_derivatives, order)


def projector_response(energies, occupied, h_grad, h_hess, w=None, w_grad=None, z=None):
    """Second-order interface for Cartesian H derivatives, W and Z."""
    derivatives = {(0, 1, 0): h_grad[0], (0, 0, 1): h_grad[1],
                   (0, 2, 0): h_hess[0][0], (0, 1, 1): h_hess[0][1],
                   (0, 0, 2): h_hess[1][1]}
    if w is not None:
        derivatives[1, 0, 0] = w
    if w_grad is not None:
        derivatives[1, 1, 0], derivatives[1, 0, 1] = w_grad
    if z is not None:
        derivatives[2, 0, 0] = z
    return projector_coefficients(energies, occupied, derivatives, 2)


def _stripped_kinetic(kinetic, order=2):
    """Weyl symbols of the input momentum words through the requested power of b.

    Appending K_x or K_y on the right gives the ordinary monomial product
    plus +ib/2 d_y or -ib/2 d_x, respectively. Both supported frames have
    positive orientation. This also retains explicit magnetic commutators.
    """
    coefficients = [{} for _ in range(order+1)]
    for term in kinetic.terms:
        current = {(0, 0, 0): 1.}
        for letter in term.word:
            following = {}
            is_x = int(letter == 'x')
            for (power, m, n), value in current.items():
                ordinary = (power, m+is_x, n+1-is_x)
                following[ordinary] = following.get(ordinary, 0.) + value
                derivative = n if is_x else -m
                if derivative and power < order:
                    key = (power+1, m-1+is_x, n-is_x)
                    following[key] = following.get(key, 0.) + .5j*derivative*value
            current = following
        for (power, m, n), value in current.items():
            poly = coefficients[power]
            poly[m, n] = poly.get((m, n), 0.) + value*term.coefficient
    return [{key: value for key, value in poly.items() if np.any(value)} for poly in coefficients]


def _derivative(poly, direction):
    result = {}
    for (m, n), coefficient in poly.items():
        if m and direction[0]:
            result[m-1, n] = result.get((m-1, n), 0.) + m*direction[0]*coefficient
        if n and direction[1]:
            result[m, n-1] = result.get((m, n-1), 0.) + n*direction[1]*coefficient
    return result


class _BlochDerivatives:
    def __init__(self, solver, order):
        self.solver = solver
        self.order = order
        self.directions = solver.model.kinetic.directions(solver.model.a2)
        self.polynomials = {}
        for n, symbol in enumerate(_stripped_kinetic(solver.model.kinetic, order)):
            partials = {(0, 0): symbol}
            for x, y in _partial_orders(order-n):
                if x:
                    partials[x, y] = _derivative(partials[x-1, y], self.directions[:, 0])
                elif y:
                    partials[x, y] = _derivative(partials[x, y-1], self.directions[:, 1])
                if partials[x, y] and (n, x, y) != (0, 0, 0):
                    self.polynomials[n, x, y] = partials[x, y]

    def band_derivatives(self, k, vectors):
        """Cartesian symbol derivatives in the eigenbasis fixed at this momentum."""
        solver = self.solver
        momenta = (solver.indices+k) @ solver.geometry.reciprocal.T @ self.directions.T
        x, y = momenta.T
        orbitals = vectors.reshape(len(x), solver.flavors, solver.dimension)
        derivatives = {}
        for index, poly in self.polynomials.items():
            blocks = sum((x**m*y**n)[:, None, None]*v for (m, n), v in poly.items())
            if np.isrealobj(vectors) and not np.any(blocks.imag):
                blocks = blocks.real
            applied = (blocks @ orbitals).reshape(vectors.shape)
            derivatives[index] = vectors.conj().T @ applied
        return derivatives

    def band_response(self, k, energies, vectors, occupied):
        return projector_coefficients(energies, occupied, self.band_derivatives(k, vectors), self.order)


def _real_density(projector, solver, shape):
    """Trace internal components and synthesize G-G' harmonics on a midpoint grid."""
    g = solver.indices
    blocks = projector.reshape(len(g), solver.flavors, len(g), solver.flavors)
    weights = np.trace(blocks, axis1=1, axis2=3)
    d1, d2 = np.moveaxis(g[:, None, :] - g[None, :, :], -1, 0)
    phase = np.exp(1j*np.pi*(d1/shape[0]+d2/shape[1]))
    fourier = np.zeros(shape, complex)
    np.add.at(fourier, (d1 % shape[0], d2 % shape[1]), weights*phase)
    return np.fft.ifft2(fourier, norm='forward').real/solver.geometry.area


def _require_gap(lower, upper, label):
    tolerance = 128*np.finfo(float).eps*max(abs(lower), abs(upper), 1.)
    if upper-lower <= tolerance:
        raise ValueError(f'{label} requires a common occupied–empty gap '
                         f'(occupied edge {lower:.10g}, empty edge {upper:.10g} eV)')


def _bz_quadrature(shape):
    """Gamma-centered quadrature, sharing even-mesh boundary weights between ±k."""
    axes, weights = [], []
    for count in shape:
        half = count//2
        axes.append(np.arange(-half, half+1)/count)
        axis_weights = np.full(len(axes[-1]), 1./count)
        if count % 2 == 0:
            axis_weights[[0, -1]] *= .5
        weights.append(axis_weights)
    x, y = np.meshgrid(*axes, indexing='ij')
    return np.column_stack((x.ravel(), y.ravel())), np.outer(*weights).ravel()


def weak_field_density(config, emit=print):
    """Compute all requested density coefficients in powers of flux, by external flavor."""
    task = config.density
    settings = task.perturbation
    orders = np.arange(settings.order+1)
    points, weights = _bz_quadrature(settings.k_mesh)
    solvers = [PlaneWaveModel(b.model, settings.cutoff) for b in config.external_flavors]
    # A common gap fixes the rank of each independent block throughout the BZ.
    gamma = [eigvalsh(s.hamiltonian((0, 0))) for s in solvers]
    edges = np.sort(np.concatenate(gamma))
    count = int(task.filling)
    if count:
        _require_gap(edges[count-1], edges[count], 'Zero-field perturbation at Gamma')
    ranks = [np.count_nonzero(e < edges[count]) for e in gamma]
    result, traces = [], []
    lower = edges[count-1] if count else -np.inf
    upper = edges[count]
    for flavor, solver, rank in zip(config.external_flavors, solvers, ranks, strict=True):
        emit(f'Weak-field projector for {flavor.label}: {rank} occupied bands, '
             f'{len(points)} zero-field momenta, dimension {solver.dimension}')
        symbols = _BlochDerivatives(solver, settings.order)
        sums = np.zeros((len(orders), solver.dimension, solver.dimension), complex)
        for k, weight in zip(points, weights, strict=True):
            h = solver.hamiltonian(k)
            energies, vectors = eigh(h if np.any(h.imag) else h.real, driver='evd')
            if rank:
                lower = max(lower, energies[rank-1])
            if rank < solver.dimension:
                upper = min(upper, energies[rank])
            if count and np.isfinite(lower) and np.isfinite(upper):
                _require_gap(lower, upper, 'Fixed-filling zero-field perturbation')
            if rank == 0:
                continue
            filled = vectors[:, :rank]
            sums[0] += weight*(filled @ filled.conj().T)
            if rank < solver.dimension:
                response = symbols.band_response(k, energies, vectors, rank)
                for n, projector in enumerate(response, start=1):
                    sums[n] += weight*(vectors @ projector @ vectors.conj().T)
        scale = 2*np.pi/solver.geometry.area
        sums *= (scale**orders)[:, None, None]
        traces.append(np.trace(sums, axis1=1, axis2=2).real)
        result.append([_real_density(proj, solver, task.grid_size) for proj in sums])
    traces = np.array(traces)
    chern = traces[:, 1].sum()
    if abs(chern) > .05:
        raise ValueError(f'Fixed filling requires zero total occupied Chern number '
                         f'(integrated Streda slope {chern:.6g}). Refine the perturbation k_mesh '
                         'and cutoff to distinguish quadrature error from a Chern insulator.')
    number_terms = traces.sum(axis=0)[1:]*(task.p/task.q)**orders[1:]
    if np.max(abs(number_terms)) > settings.filling_tolerance:
        raise ValueError('The weak-field terms change the requested filling by '
                         f'{number_terms.tolist()} electrons per cell. Refine the perturbation '
                         'k_mesh and cutoff to resolve the fixed-filling trace.')
    return np.array(result), traces, np.array([lower, upper]), np.array(ranks)


def _exact_reference(config):
    """Read the matching fixed-flux reference for a low-order comparison."""
    task = config.density
    directory = config.input_path.parent/'data'
    lattice = config.model.lattice
    with np.load(directory/'density.npz', allow_pickle=False) as exact:
        reference = exact['rho_per_A2']
        by_flavor = exact['rho_by_flavor_per_A2']
        xi1, xi2 = exact['xi1'], exact['xi2']
        exact_interval = exact['fermi_interval_eV']
        counts, weights = exact['occupied_counts'], exact['occupation_sums']
        exact_signature = str(exact['calculation_signature'])
        if (int(exact['p']), int(exact['q']), float(exact['filling'])) != (task.p, task.q, task.filling):
            raise ValueError('Exact density has different flux or filling')
        if (not np.array_equal(exact['a1_A'], lattice.a1) or not np.array_equal(exact['a2_A'], lattice.a2)
                or by_flavor.shape != (len(config.external_flavors), *task.grid_size)):
            raise ValueError('Exact density has a different chemical cell, flavor count or grid size')
        for axis, size in zip((xi1, xi2), task.grid_size):
            if not np.array_equal(axis, (np.arange(size)+.5)/size):
                raise ValueError('Exact density does not use the chemical-cell midpoint grid')
    if task.filling:
        if not np.all(np.isfinite(exact_interval)):
            raise ValueError('The exact density needs empty bands above the requested filling')
        _require_gap(*exact_interval, 'The exact fixed-field comparison')
        if np.any(counts != counts[:, :1]) or not np.array_equal(weights, counts):
            raise ValueError('The exact density at this filling has a partially filled magnetic band')
    return dict(rho_exact_per_A2=reference, rho_by_flavor=by_flavor,
                exact_interval_eV=exact_interval, exact_calculation_signature=exact_signature)


def run_perturbative_density(config, emit=print, *, resume=None):
    """Calculate the successive weak-field densities at one signed flux and filling."""
    task = config.density
    settings = task.perturbation
    name = settings.task_name
    lattice = config.model.lattice
    path = config.input_path.parent/'data'/f'{name}.npz'
    xi1, xi2 = [(np.arange(n)+.5)/n for n in task.grid_size]
    exact = _exact_reference(config) if settings.compare_ll else {}
    labels = [b.label for b in config.external_flavors]
    signature = ''
    reused = False
    points, k_weights = _bz_quadrature(settings.k_mesh)
    if resume is not None:
        grids = [resume.signature('weak_field', 0, 1, points, cutoff=settings.cutoff, config=b)
                 for b in config.block_configs()]
        signature = digest(dict(exact=exact.get('exact_calculation_signature'), grids=grids, settings=asdict(settings),
                                flux=[task.p, task.q], filling=task.filling, shape=task.grid_size, labels=labels,
                                source=resume.sources['src/perturbative_density.py']))
        view = resume.view_signature(name,
            dict(grid=signature, x=task.plot_x_window_A, y=task.plot_y_window_A))
        previous = resume.previous_view(name, view)
        if previous is not None:
            resume.event(name, task.p, task.q, True)
            emit('Reuse weak-field densities and their figures')
            return previous
        resume.begin_view(name)
        if path.exists() and not resume.force:
            with np.load(path, allow_pickle=False) as saved:
                if str(saved['calculation_signature']) == signature:
                    coeff = saved['rho_coefficients_by_flavor_per_A2']
                    traces = saved['trace_coefficients_by_flavor']
                    interval = saved['zero_field_interval_eV']
                    ranks = saved['occupied_bands_by_flavor']
                    reused = True
    if not reused:
        coeff, traces, interval, ranks = weak_field_density(config, emit)
    flux = task.p/task.q
    orders = np.arange(settings.order+1)
    increments = coeff*(flux**orders)[None, :, None, None]
    terms = increments.sum(axis=0)
    cumulative = np.cumsum(terms, axis=0)
    # An increment can be smaller than an ulp of the accumulated density.
    steps = terms[1:]
    step_rms = np.sqrt(np.mean(steps**2, axis=(1, 2)))
    step_max = np.max(abs(steps), axis=(1, 2))
    if not np.all(np.isfinite(cumulative)) or not np.all(np.isfinite(step_rms)):
        raise ArithmeticError('Nonfinite weak-field density or increment. Check the gap and expansion order.')
    integrated = cumulative.mean(axis=(1, 2))*lattice.area
    info = dict(p=task.p, q=task.q, filling=task.filling, orders=orders.tolist(),
                k_mesh=list(settings.k_mesh), cutoff=settings.cutoff,
                zero_field_interval_eV=[float(x) if np.isfinite(x) else None for x in interval],
                occupied_bands_by_flavor=ranks.tolist(), trace_coefficients_by_flavor=traces.tolist(),
                integrated_electrons_per_cell=integrated.tolist(), step_orders=orders[1:].tolist(),
                rms_step_per_A2=step_rms.tolist(), max_abs_step_per_A2=step_max.tolist())
    if settings.compare_ll:
        difference = exact['rho_exact_per_A2']-cumulative
        rms = np.sqrt(np.mean(difference**2, axis=(1, 2)))
        maximum = np.max(abs(difference), axis=(1, 2))
        exact.update(rho_exact_minus_cumulative_per_A2=difference, rms_difference_per_A2=rms,
                     max_abs_difference_per_A2=maximum,
                     rho_exact_minus_cumulative_by_flavor_per_A2=exact.pop('rho_by_flavor')[:, None]
                         - np.cumsum(increments, axis=1))
        info.update(rms_difference_per_A2=rms.tolist(), max_abs_difference_per_A2=maximum.tolist())
        emit('Exact minus weak-field density RMS, in A^-2: '+', '.join(f'{v:.6g}' for v in rms))
    else:
        emit('Successive density increment RMS, in A^-2: '+', '.join(f'{v:.6g}' for v in step_rms))
    if not reused:
        save_npz(path, xi1=xi1, xi2=xi2, a1_A=lattice.a1, a2_A=lattice.a2,
                 p=task.p, q=task.q, filling=task.filling, field_T=flux*FLUX_QUANTUM_T_A2/lattice.area,
                 orders=orders, k_mesh=settings.k_mesh, k_fractional=points, k_weights=k_weights, cutoff=settings.cutoff,
                 external_flavor_labels=labels, step_orders=orders[1:], rms_step_per_A2=step_rms,
                 max_abs_step_per_A2=step_max,
                 occupied_bands_by_flavor=ranks, zero_field_interval_eV=interval,
                 trace_coefficients_by_flavor=traces,
                 rho_coefficients_by_flavor_per_A2=coeff, rho_terms_per_A2=terms,
                 rho_cumulative_per_A2=cumulative, integrated_electrons_per_cell=integrated,
                 calculation_signature=signature, **exact)
    paths = [path]
    if config.plot.enabled:
        from .plotting import plot_density_convergence, plot_perturbative_density
        if settings.compare_ll:
            paths.extend(plot_perturbative_density(config, task, cumulative, difference))
        else:
            paths.extend(plot_density_convergence(config, task, cumulative[-1], steps, step_rms, step_max))
    if resume is not None:
        resume.event(name, task.p, task.q, reused)
        resume.finish_view(name, view, paths, info)
    return paths, info
