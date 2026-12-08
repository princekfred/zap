#!/usr/bin/env python3
"""Run spin-resolved CCpy EOM-CCSD(T)(a)* from a spin_eom JSON input."""
import argparse, csv, json, math
from pathlib import Path
import numpy as np
from pyscf.cc import eom_uccsd
from pyscf.fci import cistring, spin_op
from ccpy import Molecule, RHF, CCSD, EOMCCSDTA, EOMCCSDTA_star

EV = 27.211386245988

def apply_ops(state, ops):
    sign = 1
    for create, orbital in ops:
        occupied = bool(state & (1 << orbital))
        if occupied == create:
            return None
        if (state & ((1 << orbital)-1)).bit_count() & 1:
            sign = -sign
        state ^= 1 << orbital
    return state, sign

def classify_right(R, r0, system):
    nocc = system.noccupied_alpha
    assert nocc == system.noccupied_beta
    nmo = system.norbitals
    strings = [int(x) for x in cistring.make_strings(range(nmo), nocc)]
    idx = {s:i for i,s in enumerate(strings)}
    if len(strings)**2 > 100000:
        raise ValueError('FCI spin diagnostic exceeds 100000 determinants')
    arr = np.zeros((len(strings),len(strings)),dtype=float)
    reference=((1<<nocc)-1) | (((1<<nocc)-1)<<nmo)
    arr[idx[(1<<nocc)-1],idx[(1<<nocc)-1]] = r0
    def occ(i): return i//2 + (nmo if i%2 else 0)
    def vir(a): return nocc + a//2 + (nmo if a%2 else 0)
    mask=(1<<nmo)-1
    def add(ops,v):
        got=apply_ops(reference,ops)
        if got:
            bit,sign=got
            arr[idx[bit & mask],idx[bit>>nmo]]+=sign*v
    t1=eom_uccsd.spatial2spin_eomee((R.a.T,R.b.T))
    t2=eom_uccsd.spatial2spin_eomee((R.aa.transpose(2,3,0,1),R.ab.transpose(2,3,0,1),R.bb.transpose(2,3,0,1)))
    for i,a in np.argwhere(t1!=0):
        add([(False,occ(i)),(True,vir(a))],t1[i,a])
    for i,j,a,b in np.argwhere(t2!=0):
        add([(False,occ(i)),(False,occ(j)),(True,vir(b)),(True,vir(a))],0.25*t2[i,j,a,b])
    norm=np.linalg.norm(arr)
    if norm < 1e-12:
        raise RuntimeError('vanishing right excitation state')
    arr /= norm
    ss=spin_op.contract_ss(arr,nmo,(nocc,nocc))
    s2=float(np.vdot(arr,ss).real)
    spin = min((1,3,5),key=lambda m:abs(s2-(m*m-1)/4))
    residual=float(np.linalg.norm(ss-((spin*spin-1)/4)*arr))
    if residual>1e-5: spin=None
    sym=system.point_group_irrep_to_number
    labels=system.orbital_symmetries[:nmo]
    weights={name:0.0 for name in sym}
    for ia,a in enumerate(strings):
        for ib,b in enumerate(strings):
            weight=abs(arr[ia,ib])**2
            if weight < 1e-24: continue
            k=0
            for i,label in enumerate(labels):
                if ((a>>i)&1) ^ ((b>>i)&1): k ^= sym[label]
            weights[system.point_group_number_to_irrep[k]]+=weight
    irrep=max(weights,key=weights.get)
    return spin,s2,residual,irrep,weights[irrep]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input',type=Path)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--per-irrep',type=int,default=1)
    p.add_argument('--multiplicities',nargs='+',type=int,default=[1,3,5])
    args=p.parse_args()
    if args.per_irrep < 1 or any(m not in (1,3,5) for m in args.multiplicities): raise ValueError('invalid selection')
    config=json.loads(args.input.read_text())
    x=config['molecule']
    geometry='; '.join(f'{symbol} {xyz[0]} {xyz[1]} {xyz[2]}' for symbol,xyz in x['atoms'])
    mol=Molecule(geometry,x['basis'],unit=x.get('unit','Angstrom').lower(),charge=x.get('charge',0),multiplicity=1,
                 symmetry=x.get('symmetry','C1')!='C1',cholesky_tei=True,cholesky_tol=1e-12,verbose=False)
    if mol.point_group.casefold() != x.get('symmetry','C1').casefold():
        raise ValueError(f'detected {mol.point_group} differs from requested {x.get("symmetry","C1")}')
    mf=RHF(mol,verbose=0,e_tol=1e-12,d_tol=1e-10)
    mf.kernel()
    if not mf.converged: raise RuntimeError('RHF did not converge')
    nmo=int(x.get('active_nmo',mf.mo_coeff.shape[1]))
    if nmo>mf.mo_coeff.shape[1]: raise ValueError('active_nmo exceeds full MO count')
    options={'maximum_iterations':300,'amp_convergence':1e-9,
             'energy_convergence':1e-9,'davidson_max_subspace_size':100}
    cc=CCSD(mf,nfrozen=0,ndelete=mf.mo_coeff.shape[1]-nmo,**options)
    cc.solve()
    if not cc.converged: raise RuntimeError('CCSD did not converge')
    rows=[]
    irreps=cc.system.point_group_irrep_to_number.keys()
    duplicate_count = 0
    for multiplicity in args.multiplicities:
        eom=EOMCCSDTA(cc,**options)
        eom.initial_guess(method='cisd',multiplicity=multiplicity,nacto=cc.system.noccupied_alpha,nactu=cc.system.nunoccupied_alpha,
                          roots_per_irrep={irrep:args.per_irrep for irrep in irreps},use_symmetry=True)
        try:
            eom.solve()
        except ValueError as exc:
            if 'guess has none' in str(exc): continue
            raise
        if not eom.converged or not all(eom.root_converged): raise RuntimeError(f'right EOM {multiplicity} not converged')
        left=eom.left.solve()
        if not left.converged: raise RuntimeError(f'left EOM {multiplicity} not converged')
        diff=np.max(np.abs(left.omega-eom.omega))
        if diff>1e-6: raise RuntimeError(f'left/right EOM mismatch: {diff}')
        corrected=EOMCCSDTA_star(left,variant='A')
        corrected.solve()
        if not corrected.converged: raise RuntimeError('correction not converged')
        parent=eom.reference_energy+eom.hbar.correlation_energy
        total=corrected.energy()
        accepted = []
        for i,R in enumerate(eom.R):
            spin,s2,sres,irrep,iweight=classify_right(R,eom.r0[i],eom.system)
            if spin!=multiplicity or iweight<1-1e-6 or irrep!=eom.root_irreps[i]:
                raise RuntimeError(f'root spin/symmetry mismatch: guess {multiplicity} {eom.root_irreps[i]}, spin {spin} s2 {s2} residual {sres} irrep {irrep} weight {iweight}')
            v = R.flatten()
            v = v / np.linalg.norm(v)
            if any(old_irrep == irrep and abs(float(np.vdot(old_v, v))) > 0.999999
                   and abs(old_energy - float(eom.omega[i])) < 1e-7
                   for old_irrep, old_energy, old_v in accepted):
                duplicate_count += 1
                continue
            accepted.append((irrep, float(eom.omega[i]), v))
            corr=corrected.deltas[i]['A']
            if not all(map(math.isfinite,(corr,total[i],parent))): raise RuntimeError('nonfinite energy')
            rows.append(dict(multiplicity=spin,irrep=irrep,energy_eh=float(total[i]),excitation_ev=float((total[i]-parent)*EV),
                             omega_eh=float(eom.omega[i]),triples_correction_eh=float(corr),s2=s2,spin_residual=sres,
                             hbar_reference_eh=float(parent),ccsd_ground_eh=float(cc.energy()),r_l_energy_error_eh=float(abs(eom.omega[i]-left.omega[i]))))
    rows.sort(key=lambda r:r['excitation_ev'])
    if not rows: raise RuntimeError('no roots found')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(f'Wrote {len(rows)} EOM-CCSD(T)(a)* roots to {args.output}; omitted {duplicate_count} duplicate eigenvectors')
if __name__=='__main__': main()
