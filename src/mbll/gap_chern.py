"""Diophantine gap labels from sampled band extrema and signed electron counts."""
from dataclasses import dataclass

import numpy as np


GAP_DTYPE = np.dtype([
    ('p', 'i8'), ('q', 'i8'), ('filled_bands', 'i8'), ('reference_bands', 'f8'),
    ('relative_rank', 'f8'), ('nu', 'f8'), ('lower_eV', 'f8'), ('upper_eV', 'f8'),
    ('C_mod_q', 'f8'), ('s', 'f8'), ('C', 'f8'),
])


def _integer_line(left, right):
    """Find an integer (s, C) common to both rational fillings, exactly."""
    if not (left['relative_rank'].is_integer() and right['relative_rank'].is_integer()):
        return None
    p, q, rank = (int(left[key]) for key in ('p', 'q', 'relative_rank'))
    pp, qq, rr = (int(right[key]) for key in ('p', 'q', 'relative_rank'))
    chern, remainder = divmod(rr*q - rank*qq, pp*q - p*qq)
    if remainder:
        return None
    intercept, remainder = divmod(rank - p*chern, q)
    return None if remainder else (intercept, chern)


def _energy_overlaps(gaps, left, right, min_overlap):
    """Yield consecutive-flux gap pairs with positive intersection and its width."""
    i, j = left.start, right.start
    while i < left.stop and j < right.stop:
        a, b = gaps[i], gaps[j]
        lo, hi = a['lower_eV'], a['upper_eV']
        next_lo, next_hi = b['lower_eV'], b['upper_eV']
        overlap = min(hi, next_hi) - max(lo, next_lo)
        if overlap > min_overlap * max(hi-lo, next_hi-next_lo):
            yield i, j, overlap
        if hi <= next_hi:
            i += 1
        if hi >= next_hi:
            j += 1


def _supported_links(candidates):
    # A relaxed overlap can admit several integer lines at the same endpoint.
    incoming = {(j, line) for i, j, line in candidates}
    outgoing = {(i, line) for i, j, line in candidates}
    return [(i, j, line) for i, j, line in candidates
            if (i, line) in incoming or (j, line) in outgoing]


def _gap_rows(flux_pairs, band_ranges, references, threshold, window):
    ranges = np.asarray(band_ranges)
    breaks = np.flatnonzero(np.any(np.diff(ranges[:, :2], axis=0) != 0, axis=1)) + 1
    rows, slices = [], []
    start = 0
    for (p, q), bands, reference in zip(flux_pairs, np.split(ranges, breaks), references, strict=True):
        p, q = int(p), int(q)
        lower, upper = bands[:-1, 4], bands[1:, 3]
        keep = np.isfinite(lower) & np.isfinite(upper) & (upper-lower > threshold)
        if window is not None:
            keep &= (upper > window[0]) & (lower < window[1])
        ranks = bands[:-1, 2][keep].astype(int) + 1
        relative = ranks - reference
        chunk = np.empty(len(ranks), dtype=GAP_DTYPE)
        chunk['p'], chunk['q'], chunk['filled_bands'] = p, q, ranks
        chunk['reference_bands'], chunk['relative_rank'], chunk['nu'] = reference, relative, relative/q
        chunk['lower_eV'], chunk['upper_eV'] = lower[keep], upper[keep]
        chunk['C_mod_q'] = np.where(relative == np.floor(relative), relative * pow(p, -1, q) % q, np.nan)
        chunk['C'] = chunk['s'] = np.nan
        rows.append(chunk)
        slices.append(slice(start, start+len(chunk)))
        start += len(chunk)
    return np.concatenate(rows), slices


def label_gaps_by_overlap(flux_pairs, band_ranges, references, threshold, window=None, *, min_overlap=0.5):
    """Return internal mesh gaps and links corroborated at three successive fluxes.

    Rows in band_ranges are (p,q,rank,min,max), in flux and ascending rank order,
    as exported by the spectrum solver. Links index rows in the returned gap table.
    Unresolved labels are NaN. A nonintegral relative rank has no integer congruence.
    The intersection must strictly exceed min_overlap times the larger gap width.
    """
    if not 0. <= min_overlap <= 1.:
        raise ValueError('min_overlap must be a fraction between zero and one')
    gaps, slices = _gap_rows(flux_pairs, band_ranges, references, threshold, window)
    candidates = []
    for left, right in zip(slices, slices[1:]):
        for i, j, _ in _energy_overlaps(gaps, left, right, min_overlap):
            line = _integer_line(gaps[i], gaps[j])
            if line is not None:
                candidates.append((i, j, line))
    supported = _supported_links(candidates)
    # Two supported branches can meet at a sampled fraction. Leave that junction open.
    labels, conflicts = {}, set()
    for i, j, line in supported:
        for k in (i, j):
            if labels.setdefault(k, line) != line:
                conflicts.add(k)
    if conflicts:
        supported = _supported_links([edge for edge in supported
                                      if edge[0] not in conflicts and edge[1] not in conflicts])
    links = []
    for i, j, (intercept, chern) in supported:
        gaps['s'][[i, j]] = intercept
        gaps['C'][[i, j]] = chern
        links.append((i, j))
    return gaps, np.asarray(links, dtype=int).reshape(-1, 2)


def _choose_denominator_label(gaps, index, left, right):
    q, residue = int(gaps['q'][index]), int(gaps['C_mod_q'][index])
    seed = residue if 2*residue <= q else residue - q
    # Neighbor lists only contain positive intersections with the central gap.
    def compatible(neighbors):
        return [(j, int(gaps['C'][j]), overlap) for j, overlap in neighbors
                if np.isfinite(gaps['C'][j]) and int(gaps['C'][j]) % q == residue]

    left, right = compatible(left), compatible(right)
    direct = {}
    for _, chern, overlap in left + right:
        direct[chern] = max(direct.get(chern, 0.), overlap)
    if len(direct) <= 1:
        return next(iter(direct), seed)

    bilateral = {}
    lower, upper = gaps['lower_eV'], gaps['upper_eV']
    for i, c_left, _ in left:
        for j, c_right, _ in right:
            if c_left == c_right:
                overlap = min(upper[i], upper[j]) - max(lower[i], lower[j])
                if overlap > 0.:
                    bilateral[c_left] = max(bilateral.get(c_left, 0.), overlap)
    # When the rule leaves a choice, take the largest overlap, then smallest |C|, then positive.
    scores = bilateral or direct
    return max(scores, key=lambda c: (scores[c], -abs(c), c))


def label_gaps_by_denominator(flux_pairs, band_ranges, references):
    """Assign every positive internal gap an integer label, then link equal labels.

    Flux slices are supplied in magnetic-flux order. Visit them by decreasing q,
    then increasing p. Only already assigned gaps in the immediately adjacent
    slices may contribute. A nonintegral relative count has no residue and is kept with a NaN label.
    """
    gaps, slices = _gap_rows(flux_pairs, band_ranges, references, 0., None)
    # Process one flux slice at a time so full continuum spectra need only local candidate lists.
    visited = set()
    links = []
    for k in sorted(range(len(slices)), key=lambda k: (-int(flux_pairs[k][1]), int(flux_pairs[k][0]))):
        p, q = map(int, flux_pairs[k])
        group = slices[k]
        left = [[] for _ in range(group.start, group.stop)]
        right = [[] for _ in range(group.start, group.stop)]
        if k-1 in visited:
            for j, i, overlap in _energy_overlaps(gaps, slices[k-1], group, 0.):
                left[i-group.start].append((j, overlap))
        if k+1 in visited:
            for i, j, overlap in _energy_overlaps(gaps, group, slices[k+1], 0.):
                right[i-group.start].append((j, overlap))
        for i, before, after in zip(range(group.start, group.stop), left, right):
            if not np.isfinite(gaps['C_mod_q'][i]):
                continue
            chern = _choose_denominator_label(gaps, i, before, after)
            gaps['C'][i] = chern
            gaps['s'][i] = (int(gaps['relative_rank'][i]) - p*chern) // q
            links.extend((j, i) for j, _ in before if gaps['C'][j] == chern)
            links.extend((i, j) for j, _ in after if gaps['C'][j] == chern)
        visited.add(k)
    return gaps, np.asarray(sorted(links), dtype=int).reshape(-1, 2)


@dataclass
class ChannelSlice:
    """One independent block at one flux. Rank zero and full rank are exterior gaps."""
    edges: np.ndarray
    reference: float
    chern_by_count: np.ndarray


def label_channel(flux_pairs, edges_by_flux, references):
    """Label the block alone, before combining spins, valleys, or other direct-sum blocks."""
    bands, exterior, slices = [], [], []
    lo = min(np.min(edges[:, 0]) for edges in edges_by_flux)
    hi = max(np.max(edges[:, 1]) for edges in edges_by_flux)
    margin = max(1., hi-lo)
    for (p, q), edges, ref in zip(flux_pairs, edges_by_flux, references, strict=True):
        n = len(edges)
        bands.append(np.column_stack((np.full(n, p), np.full(n, q), np.arange(n), edges)))
        # Isolate the two exterior sectors from the internal-gap assignment. Each
        # extends to the same energy beyond the whole scan and carries count 0 or n.
        exterior.extend([(p, q, -1, lo-margin, lo-margin),
                         (p, q, n-1, edges[0, 0], edges[-1, 1]),
                         (p, q, n, hi+margin, hi+margin)])
        slices.append(ChannelSlice(edges, ref, np.full(n+1, np.nan)))
    for ranges in (np.concatenate(bands), np.asarray(exterior)):
        gaps, _ = label_gaps_by_denominator(flux_pairs, ranges, references)
        bounds = np.searchsorted(gaps['p']/gaps['q'], [p/q for p, q in flux_pairs])
        for block, group in zip(slices, np.split(gaps, bounds[1:]), strict=True):
            block.chern_by_count[group['filled_bands']] = group['C']
    return slices


def common_gap_edges(edges_by_channel):
    """Positive internal gaps of a direct sum and the occupied rank in each channel."""
    edges = np.concatenate(edges_by_channel)
    lower, upper = np.sort(edges[:, 1])[:-1], np.sort(edges[:, 0])[1:]
    opened = upper > lower
    lower, upper = lower[opened], upper[opened]
    ranks = np.column_stack([np.searchsorted(block[:, 1], lower, side='right')
                             for block in edges_by_channel])
    return lower, upper, ranks


def sum_channel_gaps(flux_pairs, channels, multiplicities, *, rank_limits=None, window=None):
    """Intersect independent channel gaps and add their occupied Chern numbers exactly."""
    mult = np.asarray(multiplicities, dtype=int)
    if len(mult) != len(channels) or not len(mult) or np.any(mult < 1):
        raise ValueError('Supply a positive multiplicity for every channel')
    dtype = np.dtype(GAP_DTYPE.descr + [('channel_filled_bands', 'i8', (len(mult),)),
                                         ('channel_C', 'f8', (len(mult),)), ('channel_s', 'f8', (len(mult),))])
    groups, slices = [], []
    start = 0
    for k, ((p, q), *blocks) in enumerate(zip(flux_pairs, *channels, strict=True)):
        p, q = int(p), int(q)
        lower, upper, counts = common_gap_edges([b.edges for b in blocks])
        ranks = counts @ mult
        if rank_limits is not None:
            keep = ranks < rank_limits[k]
            lower, upper, counts, ranks = lower[keep], upper[keep], counts[keep], ranks[keep]
        vals = np.column_stack([b.chern_by_count[counts[:, i]] for i, b in enumerate(blocks)])
        block_refs = np.asarray([b.reference for b in blocks])
        ref = block_refs @ mult
        rel, chern = ranks-ref, vals @ mult
        chunk = np.empty(len(lower), dtype=dtype)
        chunk['p'], chunk['q'] = p, q
        chunk['lower_eV'], chunk['upper_eV'] = lower, upper
        chunk['channel_filled_bands'], chunk['channel_C'] = counts, vals
        chunk['channel_s'] = (counts-block_refs-p*vals)/q
        chunk['filled_bands'], chunk['reference_bands'] = ranks, ref
        chunk['relative_rank'], chunk['nu'] = rel, rel/q
        chunk['C_mod_q'] = np.where(rel == np.floor(rel), rel*pow(p, -1, q) % q, np.nan)
        chunk['C'], chunk['s'] = chern, (rel-p*chern)/q
        groups.append(chunk)
        slices.append(slice(start, start+len(chunk)))
        start += len(chunk)
    gaps = np.concatenate(groups)
    links = np.asarray([(i, j) for before, after in zip(slices, slices[1:])
                        for i, j, _ in _energy_overlaps(gaps, before, after, 0.)], dtype=int).reshape(-1, 2)
    i, j = links.T
    # Equal totals can mask a change of gap in two different blocks.
    same = ((gaps['channel_C'][i] == gaps['channel_C'][j]) &
            (gaps['channel_s'][i] == gaps['channel_s'][j])).all(axis=1)
    return gap_window(gaps, links[same], window)


def gap_window(gaps, links, window):
    """Crop after assignment, retaining endpoints of links that enter the energy window."""
    if window is None:
        return gaps, links
    low, high = window
    take = (gaps['upper_eV'] > low) & (gaps['lower_eV'] < high)
    links = links[take[links].any(axis=1)]
    take[links.ravel()] = True
    return gaps[take], (np.cumsum(take)-1)[links]


def label_gaps(flux_pairs, band_ranges, references, threshold=0., window=None, *, min_overlap=None):
    """Default to denominator ordering over all positive gaps, before cropping for display.

    A positional width threshold from older case scripts does not filter these gaps.
    An explicit min_overlap selects the historical three-slice method.
    """
    if min_overlap is not None:
        return label_gaps_by_overlap(flux_pairs, band_ranges, references, threshold, window,
                                     min_overlap=min_overlap)
    gaps, links = label_gaps_by_denominator(flux_pairs, band_ranges, references)
    return gap_window(gaps, links, window)


def wannier_gap_table(gaps, direction, window=None):
    """Return the seven numeric Wannier columns and equally ordered electron Chern labels."""
    if window is not None:
        low, high = window
        gaps = gaps[(gaps['upper_eV'] > low) & (gaps['lower_eV'] < high)]
    table = np.column_stack((gaps['p'], gaps['q'], gaps['filled_bands'], direction*gaps['nu'],
                             gaps['lower_eV'], gaps['upper_eV'], gaps['upper_eV']-gaps['lower_eV']))
    return table, gaps['C']
