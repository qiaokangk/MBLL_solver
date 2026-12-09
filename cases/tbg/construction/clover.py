"""AB/BA-centered Koshino seed and C3-constrained spread minimization."""
import numpy as np
from scipy.linalg import eigh
from .continuum_projection import Projection
from .ten import SymmetryMesh, polar
from mbll.tb.links import frame_positions
from mbll.tb.projection import real_space
from mbll.storage import save_npz, save_json

SITES = np.array([[-1/3,2/3],[1/3,1/3]])
OFFSET = np.array([1/3,-1/3])
DIRECTIONS = ((1,0),(0,1),(1,1))


def dag(a):
    return a.conj().swapaxes(-1,-2)


def make_seed(config, options, m, pw_radius):
    full = Projection(config,options,pw_radius+2.)
    for site,(top,bottom) in zip(SITES,((1,0),(0,1))):
        tunnel=sum(block[:2,2:]*np.exp(2j*np.pi*np.dot(g,site))
                   for g,block in config.model.potential.coefficients.items())
        if np.unravel_index(np.argmax(abs(tunnel)),(2,2))!=(top,bottom):
            raise ValueError('Koshino anchors must follow local dimer registration.')
    cell=np.stack((config.model.a1,config.model.a2))
    freq=np.fft.fftfreq(m)
    points=np.stack(np.meshgrid(freq,freq,indexing='ij'),axis=-1).reshape(-1,2)+OFFSET/m
    lattice=SymmetryMesh(full,m,points,full.pw.indices,offset=OFFSET)
    ng=len(full.pw.indices)
    n=len(points)
    frame=np.zeros((n,ng,4,2),complex)
    energy=np.empty((n,2,2),complex)
    gap,anchor=np.inf,np.inf
    for i,k in enumerate(points):
        p=(k+full.pw.indices)@lattice.b
        q=(k+lattice.grow)@lattice.b-lattice.kappa[lattice.fl]
        rows=np.flatnonzero(np.linalg.norm(q,axis=1)<=pw_radius*full.pw.shortest_reciprocal_length+1e-12)
        mid=len(rows)//2
        e,v=eigh(full.hamiltonian(k)[np.ix_(rows,rows)],subset_by_index=(mid-2,mid+1),
                 check_finite=False,overwrite_a=True)
        gap=min(gap,e[1]-e[0],e[3]-e[2])
        ev=np.zeros((ng*4,2),complex)
        ev[rows]=v[:,1:3]
        val=ev.reshape(ng,4,2)
        b=np.exp(1j*p@(SITES[0]@cell)) @ val[:,1,:]
        a=np.exp(1j*p@(SITES[1]@cell)) @ val[:,0,0]
        anchor=min(anchor,*abs(b),abs(a))
        if anchor<1e-10:
            raise ArithmeticError('Singular site phase on the shifted mesh.')
        phase=b.conj()/abs(b)
        rel=(a*phase[0]).conj()/abs(a)
        u=phase[:,None]*np.array([[1,rel],[1,-rel]])/np.sqrt(2)
        frame[i]=(ev@u).reshape(ng,4,2)
        energy[i]=dag(u)@(e[1:3,None]*u)
    return frame,energy,points,lattice,cell,float(gap),float(anchor)


def rotations(frame,mesh):
    # C3 leaves the two sites invariant modulo translations. Its orbital sewing is diagonal.
    bra=frame.reshape(len(frame),-1,2)
    source=mesh.ops[4][1]
    reps=[]
    error=0.
    for i,k in enumerate(mesh.k):
        rows=np.flatnonzero(np.any(bra[i]!=0,axis=1))
        mapping=mesh.rowmap(mesh.ops[4],i,rows,mesh.index)
        trans=mesh.transform(bra,mapping)
        d=polar(dag(bra[i,rows])@trans)
        error=max(error,np.max(abs(trans-bra[i,rows]@d)),abs(d[0,1]),abs(d[1,0]))
        reps.append(d)
    reps=np.array(reps)
    cell=2*np.pi*np.linalg.inv(mesh.b).T
    centers=SITES@cell
    shift=(centers@mesh.ops[4][0].T-centers)@np.linalg.inv(cell)
    # A local orbital can acquire a constant character and its cell translation.
    characters=np.diagonal(reps,axis1=1,axis2=2)*np.exp(2j*np.pi*mesh.k@shift.T)
    error=max(error,float(np.max(abs(characters-characters.mean(axis=0)))))
    if error>1.e-7:
        raise ArithmeticError(f'Initial site gauge fails threefold sewing: {error}')
    return source,reps,float(error)


def neighbor_links(frame,mesh):
    m=mesh.m
    coords=np.stack(np.unravel_index(np.arange(m*m),(m,m)),axis=-1)
    result=[]
    for step in DIRECTIONS:
        step=np.array(step)
        j=np.ravel_multi_index(((coords+step)%m).T,(m,m))
        wrap=np.rint(mesh.k+step/m-mesh.k[j]).astype(int)
        links=np.empty((m*m,2,2),complex)
        for g in np.unique(wrap,axis=0):
            # <u_k|u_(k+b)> with folded destination Fourier mode G+g.
            indices=np.array([mesh.index.get(tuple(v+g),-1) for v in mesh.g])
            keep=indices>=0
            take=np.flatnonzero(np.all(wrap==g,axis=1))
            for block in np.array_split(take,max(1,len(take)//100)):
                left=frame[block][:,keep].reshape(len(block),-1,2)
                right=frame[j[block]][:,indices[keep]].reshape(len(block),-1,2)
                links[block]=dag(left)@right
        bond=np.exp(2j*np.pi*(SITES@step)/m)
        result.append((j,np.argsort(j),links,bond))
    return result


def functional(u,links,gradient=True):
    g=np.zeros_like(u) if gradient else None
    val=0.
    ind=np.arange(2)
    for j,back,l,bond in links:
        z=dag(u)@l@u[j]
        diag=z[:,ind,ind]
        phase=np.angle(diag*bond)
        val+=np.sum(abs(z[:,0,1])**2+abs(z[:,1,0])**2)+np.sum(phase*phase)
        if gradient:
            d=2*z.copy()
            d[:,ind,ind]=2j*phase/diag.conj()
            g+=-d@dag(z)+(dag(z)@d)[back]
    return val/len(u),None if not gradient else (g-dag(g))*.5


def optimize(u,links,src,d,niter):
    d2=d@d[src]
    m=int(round(np.sqrt(len(u))))
    f=2*np.pi*np.fft.fftfreq(m)
    x,y=np.meshgrid(f,f,indexing='ij')
    lap=2*(3-np.cos(x)-np.cos(y)-np.cos(x+y))+.15*(2*np.pi/m)**2
    def sym(v):
        return (v+d@v[src]@dag(d)+d2@v[src[src]]@dag(d2))/3
    def precondition(v):
        vk=np.fft.fft2(v.reshape(m,m,2,2),axes=(0,1))
        z=np.fft.ifft2(vk/lap[:,:,None,None],axes=(0,1)).reshape(v.shape)
        return sym(.5*(z-dag(z)))
    def dot(a,b):
        return np.vdot(a,b).real/len(a)
    def retract(v):
        return polar(v)
    step=.45
    oldg=oldz=direction=None
    initial=None
    for iteration in range(niter+1):
        objective,g=functional(u,links)
        if initial is None:
            initial=objective
        g=sym(g)
        norm=np.sqrt(dot(g,g))
        if iteration==0:
            rng=np.random.default_rng(248)
            y=rng.normal(size=g.shape)+1j*rng.normal(size=g.shape)
            tangent=sym(.5*(y-dag(y)))
            eps=1.e-5
            fd=(functional(u@retract(np.eye(2)+eps*tangent),links,False)[0]
                -functional(u@retract(np.eye(2)-eps*tangent),links,False)[0])/(2*eps)
            np.testing.assert_allclose(fd,dot(g,tangent),rtol=2e-5,atol=1e-8)
        if iteration==niter or norm<2e-10:
            break
        z=precondition(g)
        beta=0. if oldg is None else max(0.,dot(g,z-oldz)/dot(oldg,oldz))
        direction=-z if oldg is None else -z+beta*direction
        slope=dot(g,direction)
        if slope>=-.03*dot(g,z):
            direction,slope=-z,-dot(g,z)
        while step>1.e-10:
            trial=u@retract(np.eye(2)+step*direction)
            new,_=functional(trial,links,False)
            if new<=objective+1.e-4*step*slope:
                break
            step*=.5
        if step<=1.e-10:
            # Near a minimum the objective difference can round to zero before
            # the gradient reaches tolerance. Restart with steepest descent.
            for trial_step in (.5,.2,.05):
                trial=u@retract(np.eye(2)-trial_step*z)
                new,next_gradient=functional(trial,links)
                next_gradient=sym(next_gradient)
                if (new<=objective+8*np.spacing(objective)
                        and dot(next_gradient,next_gradient)<dot(g,g)):
                    u,step,oldg=trial,trial_step,None
                    break
            else:
                break
            continue
        oldg,oldz=g,z
        u=trial
        step=min(1.4*step,8.)
    residual=float(np.max(abs(u-d@u[src]@dag(d))))
    if residual>1e-8:
        raise ArithmeticError(f'Localized frame fails C3: {residual}')
    return u,dict(iterations=iteration,initial_objective=initial,final_objective=objective,
                  gradient_rms=norm,rotation_sewing_residual=residual)


def build(config,options,m,niter,path):
    if m%2==0 or m%3:
        raise ValueError('Use an odd multiple of three for the shifted C3-symmetric grid.')
    path.mkdir(parents=True,exist_ok=True)
    radius = options['clover_cutoff']
    frame,energy,k,mesh,cell,gap,anchor=make_seed(config,options,m,radius)
    src,d,seed_error=rotations(frame,mesh)
    links=neighbor_links(frame,mesh)
    u,diagnostic=optimize(np.tile(np.eye(2,dtype=complex),(m*m,1,1)),links,src,d,niter)
    frame= (frame.reshape(m*m,-1,2)@u).reshape(frame.shape)
    _, position = frame_positions(frame,mesh.g,k-OFFSET/m,m,cell)
    save_npz(path/'centers.npz', centers_fractional=position['centers_fractional'])
    energy=dag(u)@energy@u
    n=np.rint(np.fft.fftfreq(m)*m).astype(int)
    r=np.stack(np.meshgrid(n,n,indexing='ij'),axis=-1).reshape(-1,2)
    hop=(np.fft.fft2(energy.reshape(m,m,2,2),axes=(0,1))/m**2).reshape(-1,2,2)
    hop*=np.exp(-2j*np.pi*(r@OFFSET)/m)[:,None,None]
    index={tuple(key):j for j,key in enumerate(r)}
    err=float(np.max(abs(hop-dag(hop[[index[tuple(-v)] for v in r]]))))
    if err>1e-10:
        raise ArithmeticError('Non-Hermitian Fourier transform on shifted grid.')
    save_npz(path/'uncut.npz',shifts=r,hopping=hop)
    density=real_space(frame,mesh.g,k-OFFSET/m,m,SITES,cell)
    save_npz(path/'orbitals.npz',**density,trial_centers=SITES,cell_A=cell)
    diagnostic.update(mesh=m,plane_wave_radius=radius,offset=OFFSET.tolist(),min_direct_remote_gap_eV=gap,minimum_anchor=anchor,
                      seed_sewing_residual=seed_error,hopping_hermiticity_eV=err,
                      fft_centers=density['centers_fractional'].tolist(),fft_norms=density['fft_norms'])
    save_json(path/'localization.json',diagnostic)
    print(config.model.name,m,diagnostic,flush=True)
