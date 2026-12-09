"""Independent Hamiltonian blocks and the energy ordering of their direct sum."""
from dataclasses import replace
import numpy as np
from .config import block_dimension


def block_selections(config, selection, p, q, cutoff, n_levels=None):
    blocks = config.block_configs()
    if len(blocks) == 1 or selection.count(q) is None:
        return [(b, selection) for b in blocks]
    dimensions = [block_dimension(b.model, b.basis, p, q, cutoff, n_levels) for b in blocks]
    count = selection.count(q, dimension=sum(dimensions))
    if count > sum(dimensions):
        raise ValueError(f'At {p}/{q}, {count} requested bands exceed total dimension {sum(dimensions)}')
    # The lowest N states of the union can only come from the lowest N of each block.
    return [(b, replace(selection, n_bands=min(count, d), bands_per_cell=None))
            for b, d in zip(blocks, dimensions)]


def merge_states(arrays, selection, q):
    """Sort at each k, retaining both the block ID and rank within its block."""
    if len(arrays) == 1:
        values = arrays[0]
        shape = values['energy_eV'].shape
        return dict(energy_eV=values['energy_eV'], boundary_weight=values['boundary_weight'],
                    external_flavor=np.broadcast_to(0, shape),
                    flavor_band=np.broadcast_to(np.arange(shape[1]), shape),
                    state_counts=np.full(shape[0], shape[1], dtype=int))
    energies = np.concatenate([a['energy_eV'] for a in arrays], axis=1)
    weights = np.concatenate([a['boundary_weight'] for a in arrays], axis=1)
    sizes = [a['energy_eV'].shape[1] for a in arrays]
    ids = np.repeat(np.arange(len(arrays)), sizes)
    ranks = np.concatenate([np.arange(size) for size in sizes])
    count = selection.count(q, dimension=sum(sizes))
    order = np.argsort(energies, axis=1, kind='stable')[:, :count]
    return dict(energy_eV=np.take_along_axis(energies, order, axis=1),
                boundary_weight=np.take_along_axis(weights, order, axis=1),
                external_flavor=ids[order], flavor_band=ranks[order],
                state_counts=np.full(len(energies), order.shape[1], dtype=int))


def joint_diagnostics(config, infos, merged):
    if len(infos) == 1:
        return dict(infos[0])
    result = dict(infos[0])
    result.pop('flavor_levels', None)
    result.update(dimension=sum(i['dimension'] for i in infos),
                  basis_order='direct sum in input external_flavor order',
                  maximum_boundary_weight=float(merged['boundary_weight'].max(initial=0.)),
                  minimum_states_per_k=int(merged['state_counts'].min()),
                  maximum_states_per_k=int(merged['state_counts'].max()),
                  external_flavors=[dict(info, label=f.label, color=f.color)
                                    for f, info in zip(config.external_flavors, infos)])
    return result


def flavor_metadata(config):
    return dict(external_flavor_labels=[f.label for f in config.external_flavors],
                external_flavor_colors=[f.color for f in config.external_flavors])
