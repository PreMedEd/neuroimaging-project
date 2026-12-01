""Data loaders and exploratory analyses. Run locally with original study files."""
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.stats import ttest_rel, t
from scipy.linalg import cho_factor, cho_solve, eigvalsh
from threadpoolctl import threadpool_limits

TARGETS = {'5HT2A':'HTR2A','5HT1A':'HTR1A','5HT1B':'HTR1B',
           '5HT6':'HTR6','D1':'DRD1','D2':'DRD2'}
GENES = list(TARGETS.values()) + ['HTR4','GNAQ','GNA11','GNAI1','GNAI2','GNAI3','GNAO1','GNAS','ARRB1','ARRB2']


def find_zip(root, prefix):
    paths = sorted(Path(root).glob(prefix + '*.zip'))
    if not paths:
        raise FileNotFoundError(f'No ZIP starting with {prefix!r} in {root}')
    return paths[0]


def member(z, suffix):
    names = [n for n in z.namelist() if n.endswith(suffix) and not n.startswith('__MACOSX')]
    if len(names) != 1:
        raise ValueError(f'Expected one {suffix}, got {names}')
    return z.read(names[0])


def assay_curves(root):
    """Extract first named assay per target from the supplied Jain workbook.
    Keep only numeric entries; starred or missing entries are not imputed.
    Each compound header is followed by a block of log10 molar concentrations.
    """
    with ZipFile(find_zip(root, 'The polypharmacology')) as z:
        book = pd.ExcelFile(BytesIO(member(z, 'concentration-response curves.xlsx')))
        rows = []
        for target in TARGETS:
            sheet = pd.read_excel(book, sheet_name=target, header=None)
            assay = next(str(x) for x in sheet.iloc[1,:3] if isinstance(x,str))
            for drug in ('LSD','Psilocin'):
                hits = np.argwhere(sheet.eq(drug).to_numpy())
                if not len(hits):
                    raise ValueError(f'Missing {drug} in {target}')
                r,c = hits[0]
                # First assay has three replicate columns per compound.
                assert sheet.iloc[r,c+1:c+3].isna().all()
                for rr in range(r+1,len(sheet)):
                    val = sheet.iat[rr,1]
                    if pd.isna(val):
                        break
                    x = pd.to_numeric(val, errors='coerce')
                    if pd.isna(x):
                        continue  # e.g. starred concentration
                    if not -15 <= x <= -3:
                        raise ValueError('Unexpected concentration value')
                    for j in range(3):
                        y = pd.to_numeric(sheet.iat[rr,c+j],errors='coerce')
                        if pd.notna(y):
                            rows.append((drug,target,assay,float(x),j+1,float(y),rr+1,c+j+1))
    return pd.DataFrame(rows,columns=['compound','target','assay','log10_molar','replicate','response','excel_row','excel_column'])


def expression(root):
    exp = pd.read_csv(Path(root)/'trimmed_means.zip',index_col=0)
    if not exp.index.is_unique:
        raise ValueError('Duplicate gene identifiers')
    meta = pd.read_csv(Path(root)/'metadata.csv',usecols=['sample_name','cluster_label','class_label'])
    xy = pd.read_csv(Path(root)/'tsne.csv')
    xy = xy.merge(meta,on='sample_name',validate='one_to_one')
    cluster_class = meta.dropna(subset=['cluster_label','class_label'])[['cluster_label','class_label']].drop_duplicates()
    if cluster_class.cluster_label.duplicated().any():
        raise ValueError('Ambiguous cluster class')
    labels = cluster_class.set_index('cluster_label').class_label
    cols = sorted(set(exp.columns)&set(labels.index),key=lambda x:(labels[x],x))
    available = [g for g in GENES if g in exp.index]
    return exp.loc[available,cols].astype(float),xy,labels.loc[cols]


def hansen_maps(root):
    with ZipFile(find_zip(root,'hansen_receptors')) as z:
        a = np.loadtxt(BytesIO(member(z,'results/receptor_data_scale200.csv')),delimiter=',')
        names = np.load(BytesIO(member(z,'data/receptor_names_pet.npy')),allow_pickle=False)
    if a.shape != (200,19) or len(names)!=19 or not np.isfinite(a).all():
        raise ValueError('Unexpected Hansen matrix')
    return pd.DataFrame(a,columns=names.astype(str),index=np.arange(1,201))


def paired_fc(path):
    """Compute within-block correlations, Fisher z, then average by participant."""
    d = loadmat(path)
    ts = np.asarray(d['concTS'],float)
    block_size = int(d['TR'].item())
    drug, placebo = (d[k].ravel() for k in ('LSDsubjInd','PLsubjInd'))
    n = ts.shape[1]
    if len(ts)%block_size or len(ts)!=len(drug) or len(ts)!=len(placebo) or not np.isfinite(ts).all():
        raise ValueError('Invalid time series or block boundaries')
    edges = np.triu_indices(n,1)
    conditions = ({},{})
    for start in range(0,len(ts),block_size):
        stop = start+block_size
        a,b = [np.unique(v[start:stop]) for v in (drug,placebo)]
        if len(a)!=1 or len(b)!=1 or ((a[0]>0)==(b[0]>0)):
            raise ValueError('Mixed subject or condition within block')
        which,sub = (0,int(a[0])) if a[0]>0 else (1,int(b[0]))
        block = ts[start:stop]
        if np.any(block.std(0)==0):
            raise ValueError('Constant regional signal')
        corr = np.corrcoef(block,rowvar=False)
        z = np.arctanh(np.clip(corr[edges],-1+1e-7,1-1e-7))
        conditions[which].setdefault(sub,[]).append(z)
    if set(conditions[0])!=set(conditions[1]):
        raise ValueError('Unpaired subjects')
    subjects = sorted(conditions[0])
    zd,zp = [np.stack([np.mean(c[s],axis=0) for s in subjects]) for c in conditions]
    delta=zd-zp
    means=delta.mean(axis=1)
    se=means.std(ddof=1)/np.sqrt(len(means))
    ci=t.ppf(.975,len(means)-1)*se
    stat,p=ttest_rel(zd.mean(1),zp.mean(1))
    return dict(subjects=subjects,drug=zd,placebo=zp,delta=delta,n=n,edges=edges,
                blocks=[sum(map(len,c.values())) for c in conditions],
                sc=np.asarray(d['sc'],float),mean=float(means.mean()),p=float(p),t=float(stat),
                ci=(float(means.mean()-ci),float(means.mean()+ci)))


def square(values,n,diagonal=0):
    mat=np.zeros((n,n)); i,j=np.triu_indices(n,1)
    mat[i,j]=mat[j,i]=values
    np.fill_diagonal(mat,diagonal)
    return mat


def receptor_maps232(root):
    d=loadmat(Path(root)/'5HTvecs_sch232.mat')
    maps={k.removeprefix('mean').removesuffix('_sch232'):v.ravel() for k,v in d.items() if k.startswith('mean')}
    if not all(v.shape==(232,) and np.isfinite(v).all() and v.min()>=0 and v.mean()>0 for v in maps.values()):
        raise ValueError('Unexpected Singleton receptor maps')
    return maps



# The assay responses are interpolated in log concentration, not administered dose.
# Receptor maps are mean-normalized separately before combining them.
PET_TARGETS = {'5HT2A':'5HT2a', '5HT1A':'5HT1a', '5HT1B':'5HT1b',
               '5HT6':'5HT6', 'D1':'D1', 'D2':'D2'}
LSD_TARGETS = ('5HT2A', '5HT1A', '5HT1B')


def assay_weights(curves, compound, logc, targets):
    """Interpolate reported replicate means within each assay's measured range.

    Negative responses are retained in the table but clipped to zero for the
    nonnegative relative weighting heuristic. This is not receptor occupancy.
    """
    records = []
    for target in targets:
        sub = curves[(curves.compound == compound) & (curves.target == target)]
        if sub.assay.nunique() != 1:
            raise ValueError(f'Expected one assay for {compound}, {target}')
        mean = sub.groupby('log10_molar').response.mean().sort_index()
        if len(mean) < 2 or not mean.index.min() <= logc <= mean.index.max():
            raise ValueError(f'Concentration outside measured range for {target}')
        response = float(np.interp(logc, mean.index, mean.to_numpy()))
        records.append((target, sub.assay.iloc[0], response, max(response, 0.0)))
    table = pd.DataFrame(records, columns=['target','assay','response','positive_response'])
    total = table.positive_response.sum()
    if total <= 0:
        raise ValueError('No positive interpolated response at this concentration')
    table['weight'] = table.positive_response / total
    return table


def weighted_profile(maps, weights):
    """Weighted mean of separately mean-normalized, nonnegative PET maps."""
    cols = []
    for target in weights.target:
        v = np.asarray(maps[target], dtype=float).ravel()
        if not np.isfinite(v).all() or v.min() < 0 or v.mean() <= 0:
            raise ValueError(f'Invalid nonnegative PET map: {target}')
        cols.append(v / v.mean())
    return np.column_stack(cols) @ weights.weight.to_numpy()


def hansen_response_profile(pet, weights):
    # Hansen's combined maps may already be standardized; use within-target
    # z scores, NOT mean normalization, for this separate descriptive index.
    columns = [PET_TARGETS[t] for t in weights.target]
    x = pet[columns].astype(float)
    sd = x.std(ddof=0)
    if (sd <= 0).any() or not np.isfinite(x.to_numpy()).all():
        raise ValueError('Invalid Hansen PET distribution')
    return pd.Series(((x-x.mean())/sd).to_numpy() @ weights.weight.to_numpy(),
                     index=pet.index, name='regional_score')

def pilot_network(root,fc,extra_profiles=None):
    """Exploratory stationary linear BOLD-scale model, not neuronal simulation.
    A=-I+gW+alpha*diag(profile), symmetric A; unit white noise covariance.
    C=-0.5 A^-1 if stable. Fit g on training placebo FC, alpha on training delta.
    Fixed profiles, identical alpha grid, leave-one-participant-out scoring.
    No cross-atlas join or drug-specific exposure estimates.
    """
    W=fc['sc'].copy(); n=fc['n']; edges=fc['edges']
    if n!=232 or W.shape!=(n,n) or not np.allclose(W,W.T) or W.min()<0 or not np.isfinite(W).all():
        raise ValueError('Pilot requires matching symmetric Schaefer-232 structural matrix')
    np.fill_diagonal(W,0)
    with threadpool_limits(limits=1):
        W/=eigvalsh(W)[-1]
        maps=receptor_maps232(root)
        r2=maps['5HT2A']/maps['5HT2A'].mean()
        r1=maps['5HT1A']/maps['5HT1A'].mean()
        profiles={'Uniform':np.ones(n),'5-HT2A':r2,'5-HT2A + 5-HT1A':(r2+r1)/2}
        if extra_profiles:
            for name, profile in extra_profiles.items():
                profile = np.asarray(profile, dtype=float)
                if (name in profiles or profile.shape != (n,) or not np.isfinite(profile).all()
                        or profile.min() < 0 or not np.isclose(profile.mean(), 1)):
                    raise ValueError(f'Invalid additional profile: {name}')
                profiles[name] = profile
        def model_z(g,alpha,profile):
            # -A must be positive definite for stability.
            negA=np.eye(n)-g*W-np.diag(alpha*profile)
            try:
                C=cho_solve(cho_factor(negA),np.eye(n))*.5
            except np.linalg.LinAlgError:
                return None
            sd=np.sqrt(np.diag(C)); corr=C/np.outer(sd,sd)
            return np.arctanh(np.clip(corr[edges],-1+1e-7,1-1e-7))
        gains=np.linspace(.1,.9,9); amplitudes=np.linspace(-.2,.2,17)
        base=np.stack([model_z(g,0,np.ones(n)) for g in gains])
        banks={}
        for name,profile in profiles.items():
            for j,g in enumerate(gains):
                vals=[model_z(g,a,profile) for a in amplitudes]
                good=[i for i,v in enumerate(vals) if v is not None]
                banks[name,j]=(amplitudes[good],np.stack([vals[i]-base[j] for i in good]))
        records=[]; predictions={name:[] for name in ['Zero change','Training mean',*profiles]}
        for i,sub in enumerate(fc['subjects']):
            train=np.arange(len(fc['subjects']))!=i
            pmean=fc['placebo'][train].mean(0); target=fc['delta'][train].mean(0)
            observed=fc['delta'][i]
            j=np.argmin(np.mean((base-pmean)**2,axis=1))
            def store(name,pred,g=np.nan,a=np.nan):
                rmse=np.sqrt(np.mean((pred-observed)**2))
                corr=np.corrcoef(pred,observed)[0,1] if np.std(pred)>0 and np.std(observed)>0 else np.nan
                records.append((sub,name,g,a,rmse,corr)); predictions[name].append(pred)
            store('Zero change',np.zeros_like(observed))
            store('Training mean',target)
            for name in profiles:
                alphas,preds=banks[name,j]
                k=np.argmin(np.mean((preds-target)**2,axis=1))
                store(name,preds[k],gains[j],alphas[k])
    return pd.DataFrame(records,columns=['participant','model','coupling','perturbation','RMSE','pattern_r']),{k:np.mean(v,axis=0) for k,v in predictions.items()}
