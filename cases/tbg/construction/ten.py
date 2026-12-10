"""Ten-band symmetry-adapted projection of the Song–Bernevig continuum model."""
from itertools import product
import numpy as np
from scipy.linalg import eigh
from .signed_neighbors import remote_sections
from .smooth import smooth_frame
from .continuum_projection import Projection
from mbll.tb.links import frame_positions
from mbll.tb.projection import fourier, real_space
from mbll.zero_field import PlaneWaveModel
from mbll.storage import save_npz, save_json


def polar(z):
    u,_,vh=np.linalg.svd(z,full_matrices=False)
    return u@vh


def site_trials(projector,k,indices,cell):
    """Ten covariant spinors. The three domain-wall trials form one induced orbit."""
    kcart=k@projector.b.T
    cart=(indices+k)@projector.b.T
    q=cart[:,None,:]-projector.k0[None,:,:]@projector.b.T
    w=projector.width
    z=w*(q[:,:,0]+1j*q[:,:,1])
    env=np.exp(-.5*w*w*np.sum(q*q,axis=2))
    phase=np.exp(-1j*cart@(projector.centers@cell).T)
    g=np.zeros((len(indices),4,10),complex)
    u=np.exp(1j*np.pi/4)
    g[:,:,0]=np.column_stack((u*np.ones(len(indices)),.69j*u*z[:,1],
                              u.conjugate()*np.ones(len(indices)),-.69j*u.conjugate()*z[:,3]))
    g[:,:,1]=np.column_stack((-.69j*u.conjugate()*z[:,0].conj(),u.conjugate()*np.ones(len(indices)),
                              .69j*u*z[:,2].conj(),u*np.ones(len(indices))))
    g[:,:,2]=np.column_stack((z[:,0],-z[:,1].conj(),-z[:,2],z[:,3].conj()))
    for orb,fl in enumerate((1,2,0,3),3):
        g[:,fl,orb]=phase[:,orb]
    # These are the three symmetry-related DW spinors from the eight-band trials.
    # Rehome each into its original ten-band cell by a lattice Bloch phase.
    a,b=cell[0]-cell[1],cell[0]
    native=[(b-a)/2,-b/2,a/2]
    angular=np.exp(2j*np.pi/3)**np.array([[0,1,0,-1],[1,0,1,1],[-1,-1,-1,0]])
    for orb,j in zip((7,8,9),(2,0,1)):
        length=projector.centers[orb]@cell-native[j]
        # The opposite layer parity of this triplet couples both central Gamma irreps.
        spin=np.array([1j,-1j,1j,-1j])*angular[j]
        g[:,:,orb]=np.exp(-1j*(q@native[j]+kcart@length))*spin
    return (env[:,:,None]*g).reshape(-1,10)


class SymmetryMesh:
    def __init__(self,proj,m,points,indices,offset=(0.,0.)):
        self.g=indices
        self.k=points
        self.b=proj.b.T
        self.kappa=proj.k0@self.b
        self.fl=np.tile(np.arange(4),len(indices))
        self.grow=np.repeat(indices,4,axis=0)
        self.m=m
        self.index={tuple(g):i for i,g in enumerate(indices)}
        self.ops=[]
        for j,mirror,anti in product(range(3),range(2),range(2)):
            theta=j*2*np.pi/3
            rot=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
            op=rot@np.diag([1,(-1)**mirror])
            src=np.rint(((points@self.b)@op@np.linalg.inv(self.b))*m-offset).astype(int)%m
            origin=np.ravel_multi_index(src.T,(m,m))
            bits=self.fl^(3*mirror)^anti
            spin=np.exp(1j*theta*(1-2*(self.fl%2)))
            self.ops.append((op,origin,bits,spin,bool(anti)))

    def rowmap(self,op,i,rows,lookup):
        rot,source,bits,spin,anti=op
        j=source[i]
        f=self.fl[rows]
        # Pull back the *periodic-gauge* plane wave. The difference of the two
        # rotated Dirac origins is a component-dependent reciprocal translation.
        p=(self.k[i]+self.grow[rows])@self.b
        shift=self.kappa[bits[rows]]-self.kappa[f]@rot
        gs=(p@rot+shift)@np.linalg.inv(self.b)-self.k[j]
        integer=np.rint(gs).astype(int)
        if np.max(abs(gs-integer))>2e-10:
            raise ArithmeticError('The point-group operation fails reciprocal sewing.')
        ix=np.fromiter((lookup.get(tuple(x),-1) for x in integer),int,count=len(rows))
        valid=ix>=0
        return j,valid,4*ix[valid]+bits[rows][valid],spin[rows][valid],anti

    @staticmethod
    def transform(frame,mapping):
        j,valid,rows,phase,anti=mapping
        result=np.zeros((len(valid),frame.shape[-1]),complex)
        vals=frame[j,rows]
        result[valid]=phase[:,None]*(vals.conj() if anti else vals)
        return result


def build_symmetric(cfg, options, output, edge_width, mesh_size, refit_width):
    angle = cfg.model.name
    proj = Projection(cfg, options, options['plane_wave_cutoff'])
    m=mesh_size or options['mesh']
    cell=np.stack((cfg.model.a1,cfg.model.a2))
    freq=np.fft.fftfreq(m)
    points=np.stack(np.meshgrid(freq,freq,indexing='ij'),axis=-1).reshape(-1,2)
    pw=PlaneWaveModel(cfg.model,options['plane_wave_cutoff']+2.)
    mesh=SymmetryMesh(proj,m,points,pw.indices)
    nrow=pw.dimension
    seed=np.zeros((len(points),nrow,10),np.complex128)
    frame=np.zeros_like(seed)
    active=[]
    energies=np.empty((len(points),32))
    states=np.zeros((len(points),nrow,32),complex)
    trial_coeff=np.empty((len(points),32,10),complex)
    for i,k in enumerate(points):
        momentum=(k+mesh.grow)@mesh.b-mesh.kappa[mesh.fl]
        rows=np.flatnonzero(np.linalg.norm(momentum,axis=1)<=proj.pw.cutoff_radius+1e-11)
        active.append(rows)
        h=pw.hamiltonian(k)[np.ix_(rows,rows)]
        mid=len(rows)//2
        energy,v=eigh(h,subset_by_index=(mid-16,mid+15),check_finite=False)
        trial=polar(site_trials(proj,k,pw.indices,cell)[rows])
        seed[i,rows]=trial
        states[i,rows]=v
        energies[i]=energy
        trial_coeff[i]=v.conj().T@trial
    selected,min_selection=remote_sections(states,energies,trial_coeff,mesh,proj,
                                           options['disentangle_iterations'],edge_width)
    min_proj=np.inf
    for i,rows in enumerate(active):
        trial=seed[i,rows]
        sub=states[i,rows]@selected[i]
        overlap=sub.conj().T@trial
        u,sv,vh=np.linalg.svd(overlap)
        min_proj=min(min_proj,float(sv[-1]))
        frame[i,rows]=sub@(u@vh)
    del selected,trial_coeff
    print(f'{angle}: projection singular value {min_proj:g}, selection gap {min_selection:g}',flush=True)
    if min_proj<1e-9 or min_selection<1e-9:
        raise ArithmeticError('The ten-dimensional symmetry-adapted subspace is not isolated or the trial projection is singular.')
    seeds=[]
    maps=[]
    seed_res=0.
    for i,rows in enumerate(active):
        rep,perms=[],[]
        for op in mesh.ops:
            mapping=mesh.rowmap(op,i,rows,mesh.index)
            transformed=mesh.transform(seed,mapping)
            d=polar(seed[i,rows].conj().T@transformed)
            seed_res=max(seed_res,float(abs(transformed-seed[i,rows]@d).max()))
            perms.append(mapping)
            rep.append(d)
        maps.append(perms)
        seeds.append(rep)
    print(f'Analytic representation, maximum residual {seed_res:g}',flush=True)
    if seed_res>1e-8:
        raise ArithmeticError('Analytic trial columns do not carry a closed site representation.')
    del seed
    smooth_frame(frame.reshape(len(points),len(pw.indices),4,10),np.zeros((len(points),10,10)),
                 pw.indices,proj.centers,options['smooth_iterations'])
    final=np.zeros_like(frame)
    mingauge=np.inf
    hgrid=[]
    coefficients=[]
    before_filter=[]
    min_filter=1.
    for i,(k,rows) in enumerate(zip(points,active)):
        avg=sum(mesh.transform(frame,mp)@d.conj().T for mp,d in zip(maps[i],seeds[i]))/len(mesh.ops)
        u,sv,vh=np.linalg.svd(avg,full_matrices=False)
        mingauge=min(mingauge,float(sv[-1]))
        w=u@vh
        v=states[i,rows]
        energy=energies[i]
        a=v.conj().T@w
        before_filter.append(a)
        if refit_width is not None:
            a,s=spectral_refit(energy,a,refit_width)
            min_filter=min(min_filter,s)
            w=v@a
        final[i,rows]=w
        coefficients.append(a)
        hgrid.append(a.conj().T@(energy[:,None]*a))
    del frame
    symmetry_error=0.
    for i,rows in enumerate(active):
        for mp,d in zip(maps[i],seeds[i]):
            residual=mesh.transform(final,mp)-final[i,rows]@d
            symmetry_error=max(symmetry_error,float(np.max(abs(residual))))
    if min_filter<1e-9 or mingauge<1e-5 or symmetry_error>2e-8:
        raise ArithmeticError(f'Singular value before/after filtering {mingauge}, {min_filter}, sewing error {symmetry_error}')
    np.testing.assert_allclose(np.linalg.eigvalsh(hgrid)[:,4:6],energies[:,15:17],rtol=0,atol=2e-12)
    data=output
    data.mkdir(parents=True,exist_ok=True)
    w = final.reshape(len(points),len(pw.indices),4,10)
    _, position = frame_positions(w,pw.indices,points,m,cell)
    save_npz(data/'centers.npz', centers_fractional=position['centers_fractional'])
    density=real_space(final.reshape(len(points),len(pw.indices),4,10),pw.indices,points,m,proj.centers,cell)
    shifts,h=fourier(np.array(hgrid).reshape(m,m,10,10))
    save_npz(data/'uncut.npz',shifts=shifts,hopping=h)
    save_npz(data/'spectral_coefficients.npz',energies=energies,coefficients=np.array(coefficients),
             before_filter=np.array(before_filter))
    save_npz(data/'orbitals.npz',**density,trial_centers=proj.centers,cell_A=cell)
    offset=np.linalg.norm((density['centers_fractional']-proj.centers)@cell,axis=1)/proj.a
    save_json(data/'symmetry.json',dict(mesh=m,remote_edge_width_eV=edge_width,refit_width_eV=refit_width,
              minimum_filter_overlap=min_filter,minimum_polar_overlap=min_proj,minimum_selection_gap=min_selection,
              minimum_final_polar_singular_value=mingauge,frame_sewing_max=symmetry_error,
              seed_sewing_max=seed_res,fft_center_offset_a=offset.tolist()))
    print(angle,'ten symmetric frame',symmetry_error,'FFT offsets',offset,flush=True)


def spectral_refit(energy,frame,width):
    """Suppress distant admixture without rotating an exactly frozen state out of the frame."""
    mid=len(energy)//2
    edges=np.repeat(abs(energy[[mid-5,mid+4]]),mid)
    outside=np.maximum(abs(energy)-edges,0.)
    weights=1/(1+(outside/width)**2)
    u,s,vh=np.linalg.svd(weights[:,None]*frame,full_matrices=False)
    return u@vh,float(s[-1])
