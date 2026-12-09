"""Neighbor-projector continuation within each signed remote sector of the BM spectrum."""
import numpy as np


def remote_sections(states,energy,seed,mesh,proj,iterations,edge_width):
    m=mesh.m
    candidate_count=states.shape[-1]
    mid=candidate_count//2
    coordinates=np.arange(m*m).reshape(m,m)
    state_grid=states.reshape(len(states),len(mesh.g),4,candidate_count)
    result=np.zeros((len(states),candidate_count,10),complex)
    result[:,mid-1:mid+1,4:6]=np.eye(2)
    minimum_gap=1.
    for section,edge,out in ((slice(0,mid-1),mid-5,slice(0,4)),
                             (slice(mid+1,None),mid+4,slice(6,10))):
        energies=np.abs(energy[:,section])
        d=energies-np.abs(energy[:,edge,None])
        x=np.clip((energies-proj.frozen)/.070,0.,1.)
        f=1-x*x*(3-2*x)
        # All sufficiently deep target states remain exactly frozen on either side.
        x=np.clip((d+edge_width)/edge_width,0.,1.)
        f=np.maximum(f,1-x*x*(3-2*x))
        if np.any(np.sum(f==1.,axis=1)>4):
            raise ValueError('More than four same-sign remote bands enter the frozen window.')
        weight=np.sqrt(1-f)*np.exp(-.5*(np.maximum(d,0.)/edge_width)**2)
        trial=seed[:,section]
        initial=trial@trial.conj().swapaxes(-1,-2)
        init_matrix=np.zeros_like(initial)
        diagonal=np.arange(f.shape[1])
        init_matrix[:,diagonal,diagonal]=f
        scaled=weight[:,:,None]*weight[:,None,:]
        values,basis=np.linalg.eigh(init_matrix+.98*scaled*initial)
        basis=basis[:,:,-4:]
        p0=basis@basis.conj().swapaxes(-1,-2)
        links=[]
        for step in ((1,0),(0,1),(1,1)):
            dest=np.roll(coordinates,(-step[0],-step[1]),axis=(0,1)).ravel()
            wrap=np.rint(mesh.k+np.array(step)/m-mesh.k[dest]).astype(int)
            link=np.empty_like(initial)
            for shift in np.unique(wrap,axis=0):
                target=np.array([mesh.index.get(tuple(g+shift),-1) for g in mesh.g])
                keep=target>=0
                for i in np.flatnonzero(np.all(wrap==shift,axis=1)):
                    lhs=state_grid[i,keep,:,section].reshape(-1,len(diagonal))
                    rhs=state_grid[dest[i],target[keep],:,section].reshape(-1,len(diagonal))
                    link[i]=lhs.conj().T@rhs
            inv=np.argsort(dest)
            links.extend(((dest,link),(inv,link[inv].conj().swapaxes(-1,-2))))
        for _ in range(iterations):
            average=.07*p0
            for dest,link in links:
                projected=link@basis[dest]
                average=average+(.91/6)*(projected@projected.conj().swapaxes(-1,-2))
            values,basis=np.linalg.eigh(init_matrix+scaled*average)
            basis=basis[:,:,-4:]
        minimum_gap=min(minimum_gap,float(np.min(values[:,-4]-values[:,-5])))
        result[:,section,out]=basis
    return result,minimum_gap
