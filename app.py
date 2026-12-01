"""LSD & Psilocybin neuroimaging project"""
import nibabel as nib
from nilearn import plotting
from zipfile import ZipFile
from analysis import find_zip, member
from pathlib import Path
from io import BytesIO
import numpy as np
import pandas as pd
from gzip import decompress
from matplotlib.colors import LogNorm
import streamlit as st
import streamlit.components.v1 as components
import matplotlib.pyplot as plt
from analysis import (assay_curves, expression, hansen_maps, paired_fc,
                      square, pilot_network, assay_weights, hansen_response_profile,
                      weighted_profile, receptor_maps232, PET_TARGETS, LSD_TARGETS)

st.set_page_config(page_title='LSD & Psilocybin neuroimaging project',layout='wide')
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'figure.dpi':140,'axes.titleweight':'medium'})
st.title('LSD & Psilocybin neuroimaging project')
st.caption('Edgar Lopez-Garcia · George A. Miller Scholars · PSYCH 115 · UC Berkeley')
st.sidebar.header('Data & analysis')
root=Path(st.sidebar.text_input('Local data folder',str(Path(__file__).parent/'data'))).expanduser()
page=st.sidebar.radio('Research sections',['Overview','Pharmacology','Drug response modeling','Transcriptomics','PET receptor map',
                                  'Diffusion MRI','Empirical fMRI','LSD network model','Methods & limitations'])
figure_size=st.sidebar.selectbox('Figure size',['Compact','Standard','Large'],index=0)

@st.cache_data
def load_curves(root): return assay_curves(root)
@st.cache_data
def load_expression(root): return expression(root)
@st.cache_data
def load_pet(root): return hansen_maps(root)
@st.cache_data
def load_fc(path): return paired_fc(path)
@st.cache_data
def run_model(root): return pilot_network(root,load_fc(root/'sch.mat'))

@st.cache_data
def run_weighted_model(root, logc):
    curves = load_curves(root)
    maps = receptor_maps232(root)
    weights = assay_weights(curves, 'LSD', logc, LSD_TARGETS)
    equal = weights.copy()
    equal['weight'] = 1 / len(equal)
    profiles = {
        'Equal weight (3 receptors)': weighted_profile(maps, equal),
        'Jain-weighted (3 receptors)': weighted_profile(maps, weights),
    }
    table, pred = pilot_network(root, load_fc(root/'sch.mat'), profiles)
    return table, pred, weights


def show(fig):
    # Preserve each plot's aspect ratio rather than stretching it across the page.
    pixels_per_inch, max_width = {
        'Compact': (70, 650),
        'Standard': (90, 850),
        'Large': (110, 1100),
    }[figure_size]
    width = min(max_width, round(fig.get_figwidth() * pixels_per_inch))
    try:
        with BytesIO() as buf:
            fig.savefig(buf, format='png', dpi=180, facecolor=fig.get_facecolor())
            st.image(buf.getvalue(), width=width)
    finally:
        plt.close(fig)

def download(df,name,index=False):
    st.download_button('Export analysis CSV',df.to_csv(index=index),name,'text/csv',key=name)

def matrix(ax,m,title,lim=None,cmap='RdBu_r'):
    im=ax.imshow(m,cmap=cmap,aspect='equal',vmin=-lim if lim else None,vmax=lim if lim else None)
    ax.set(title=title,xlabel='Region index',ylabel='Region index'); return im

try:
    if page=='Overview':
        st.subheader('Research question')
        st.markdown('Can differences in receptor distribution across the brain help explain changes in functional connectivity after LSD or psilocybin?')
        st.markdown('This project combines receptor signaling data, human gene expression, and neuroimaging to investigate how LSD and psilocybin affect brain connectivity.')
        a,b,c=st.columns(3); a.metric('Compounds','2'); b.metric('Hansen PET targets','19'); c.metric('Imaging studies','2')
        st.markdown('**Analysis sequence:** LSD & psilocin receptor responses → descriptive transcriptomics → PET availability → structural and functional connectivity →  network-model comparison.')
        st.info('The current network model focuses on LSD. Psilocybin functional connectivity is analyzed separately. The drug response explorer combines Jain assay data with Hansen PET maps. The LSD model also tests a three-receptor Jain-weighted profile using Singleton’s own matched atlas.')
    elif page == 'Pharmacology':
        st.header('Experimental receptor responses')

        d = load_curves(root)

        fig, axs = plt.subplots(
            2, 3,
            figsize=(12, 6),
            sharex=True,
            layout='constrained'
        )

        for ax, target in zip(axs.flat, d.target.unique()):
            sub = d[d.target == target]

            for drug, color in [
                ('LSD', '#246B78'),
                ('Psilocin', '#AA633C')
            ]:
                s = sub[sub.compound == drug]

                summary = s.groupby(
                    'log10_molar'
                ).response.agg(['mean', 'std', 'count'])

                ax.errorbar(
                    summary.index,
                    summary['mean'],
                    yerr=summary['std'],
                    marker='o',
                    markersize=3,
                    color=color,
                    label=drug,
                    capsize=2
                )

            ax.set_title(sub.assay.iloc[0])
            ax.grid(alpha=0.15)

        handles, labels = axs.flat[0].get_legend_handles_labels()

        fig.legend(
            handles, labels,
            loc='outside upper center',
            ncol=2,
            frameon=False
        )

        fig.supxlabel('Log10 concentration (mol/L)')
        fig.supylabel('Reported assay response')

        show(fig)

        st.caption(
            'Jain et al. experimental measurements. '
            'Error bars represent replicate standard deviations. '
            'Responses are assay-specific.'
        )

        download(d, 'assay_responses.csv')
    elif page=='Drug response modeling':
        st.header('Drug-specific receptor response')
        st.markdown('Compare receptor responses at different assay concentrations and combine them with regional PET maps.')
        curves = load_curves(root)
        pet = load_pet(root)
        left, right = st.columns(2)
        compound = left.radio('Compound', ['LSD','Psilocin'], horizontal=True)
        targets = right.multiselect('Receptor targets', list(PET_TARGETS),
                                    default=list(PET_TARGETS))
        if not targets:
            st.info('Select at least one receptor.')
            st.stop()
        # Restrict to shared measured range, no extrapolation.
        subset = curves[(curves.compound == compound) & curves.target.isin(targets)]
        bounds = subset.groupby('target').log10_molar.agg(['min','max'])
        low, high = float(bounds['min'].max()), float(bounds['max'].min())
        if not np.isfinite([low, high]).all() or low >= high:
            st.warning('The selected receptors have no shared concentration range.')
            st.stop()
        logc = st.slider('Experimental log10 concentration (mol/L)', low, high,
                         min(high,max(low,-8.0)), .1)
        st.caption(f'Assay concentration: {10**logc:.3g} mol/L. Not an administered dose or a brain exposure estimate.')
        try:
            weights = assay_weights(curves, compound, logc, targets)
        except ValueError as e:
            st.info(str(e) + '. Choose another concentration or receptor set.')
            st.stop()
        score = hansen_response_profile(pet, weights)
        a,b = st.columns(2)
        with a:
            fig,ax = plt.subplots(figsize=(5.4,3.3),layout='constrained')
            for target in targets:
                m = subset[subset.target == target].groupby('log10_molar').response.mean()
                ax.plot(m.index,m,marker='o',ms=2,label=target)
                r = weights.loc[weights.target == target,'response'].iloc[0]
                ax.scatter(logc,r,s=22)
            ax.axvline(logc,color='gray',ls='--',lw=1)
            ax.set(xlabel='Log10 concentration (M)',ylabel='Reported assay response',title='Measured means and interpolation')
            ax.legend(fontsize=7,ncol=2,frameon=False); show(fig)
        with b:
            fig,ax = plt.subplots(figsize=(5.4,3.3),layout='constrained')
            ax.barh(weights.target,weights.weight,color='#246B78')
            ax.invert_yaxis(); ax.set(xlim=(0,1),xlabel='Relative weight',title='Assay-derived receptor weights'); show(fig)
        st.dataframe(weights[['target','assay','response','weight']].round(4),hide_index=True)
        st.caption('Weights are positive interpolated responses divided by their sum. Negative experimental values are retained in the table but set to zero for weighting. Assays have different signaling readouts; their relative magnitudes are a modeling assumption, not comparable absolute in-vivo efficacy.')
        st.subheader('Regional receptor-weighted PET index (Schaefer 200)')
        fig,ax = plt.subplots(figsize=(9,2.8),layout='constrained')
        ax.bar(score.index,score,color=np.where(score>=0,'#246B78','#AA633C'),width=1)
        ax.axhline(0,color='gray',lw=.7)
        ax.set(xlabel='Hansen parcel index',ylabel='Weighted PET z-score'); show(fig)
        st.caption('Weighted sum of within-target standardized PET values. Positive scores indicate relatively higher weighted availability, not activation. Normalized weights compare spatial patterns, not overall drug effect magnitude.')
        region = st.selectbox('Inspect parcel',score.index.tolist(),index=0)
        detail = weights.copy()
        z = (pet-pet.mean())/pet.std(ddof=0)
        detail['PET_z'] = [z.loc[region,PET_TARGETS[t]] for t in detail.target]
        detail['contribution'] = detail.weight * detail.PET_z
        st.metric(f'Parcel {region} modeled index',f'{score.loc[region]:.3f}')
        st.dataframe(detail[['target','weight','PET_z','contribution']].round(4),hide_index=True)
        download(weights,'jain_assay_weights.csv')
        download(score.to_frame(),'regional_response_index.csv',True)
        st.info('The Hansen PET analysis uses 200 cortical regions. The LSD network model uses the three matching Singleton receptor maps across 232 regions.')
    elif page=='Transcriptomics':
        st.header('Receptor expression across cell types')
        exp,xy,labels=load_expression(root)
        genes=st.multiselect('Genes',exp.index.tolist(),default=exp.index.tolist()[:6])
        if genes:
            raw=exp.loc[genes]; logged=np.log1p(raw)
            z = logged.sub(logged.mean(axis=1),axis=0).div(logged.std(axis=1).replace(0,np.nan),axis=0)
            fig,ax=plt.subplots(figsize=(12,max(3,len(genes)*.42))); im=ax.imshow(z,cmap='RdBu_r',aspect='auto',vmin=-3,vmax=3)
            ax.set_yticks(range(len(genes)),genes); ax.set(xlabel='Cell clusters, grouped by broad cell class'); fig.colorbar(im,ax=ax,label='Within-gene z-score of log1p expression'); fig.tight_layout();show(fig)
        gene=st.selectbox('Cell type t-SNE map',exp.index.tolist()); mapped=xy.cluster_label.map(exp.loc[gene]); ok=mapped.notna()
        fig,ax=plt.subplots(figsize=(8,5)); im=ax.scatter(xy.loc[ok,'tsne_1'],xy.loc[ok,'tsne_2'],c=np.log1p(mapped[ok]),s=2,cmap='viridis',rasterized=True); fig.colorbar(im,ax=ax,label='log1p cluster trimmed mean'); ax.set(xlabel='t-SNE 1',ylabel='t-SNE 2'); fig.tight_layout();show(fig)
        st.caption('Each point represents a nucleus, colored by the expression level of its cell type cluster.')
        download(exp,'cluster_expression.csv',True)
    elif page=='PET receptor map':
        st.header('Receptor distribution across brain')
        pet=load_pet(root); z=(pet-pet.mean())/pet.std(ddof=0)
        fig,ax=plt.subplots(figsize=(11,5)); im=ax.imshow(z.T,cmap='RdBu_r',aspect='auto',vmin=-3,vmax=3); ax.set_yticks(range(len(pet.columns)),pet.columns); ax.set(xlabel='Hansen Schaefer-200 parcel index'); fig.colorbar(im,ax=ax,label='Within-target z-score'); fig.tight_layout();show(fig)
        target=st.selectbox('Molecular target',pet.columns); fig,ax=plt.subplots(figsize=(9,3)); ax.plot(pet.index,z[target],color='#246B78',lw=1); ax.axhline(0,color='gray',lw=.7); ax.set(xlabel='Parcel index',ylabel='Relative PET signal (z)',title=target); fig.tight_layout();show(fig)
        st.caption('Receptor and transporter maps from Hansen et al. (2022). Each target is standardized individually to show its relative distribution across the brain.')
        st.caption('These PET maps show relative target availability, not drug-induced activity. Hansen and Singleton parcels have not yet been aligned.')
        st.subheader(f'Brain distribution of: {target}')

        # Match receptor names to their PET image file

        prefixes = {'MOR': ('MU_',), 'NET': ('NAT_',),
                    'GABAa': ('GABAa_', 'GABAa-bz_')}
        wanted = prefixes.get(target, (target + '_',))
        with ZipFile(find_zip(root, 'hansen_receptors')) as archive:
            images = sorted(n for n in archive.namelist()
                            if '/PET_nifti_images/' in n
                            and Path(n).name.startswith(wanted)
                            and n.endswith(('.nii', '.nii.gz')))
            if images:

                # Use Cimbi-36 as the default PET tracer for 5-HT2A

                default = next((i for i, n in enumerate(images)
                                if '5HT2a_cimbi_' in n), 0)
                selected = st.selectbox('PET tracer / source map', images, index=default,
                                        format_func=lambda n: Path(n).name)
                raw = archive.read(selected)
            else:
                raw = None

        if raw is None:
            st.info('No anatomical PET map available for this target')
        else:
            if selected.endswith('.gz'):
                raw = decompress(raw)
            pet_img = nib.Nifti1Image.from_bytes(raw)
            values = pet_img.get_fdata()
            valid = values[np.isfinite(values) & (values != 0)]
            if not valid.size:
                raise ValueError('Selected receptor image has no finite nonzero values')
            signed = bool(np.any(valid < 0))
            limit = float(np.percentile(np.abs(valid), 99))
            fig = plt.figure(figsize=(9, 3.5))
            plotting.plot_stat_map(
                pet_img, display_mode='ortho',
                cmap='RdBu_r' if signed else 'viridis',
                vmin=-limit if signed else 0, vmax=limit,
                symmetric_cbar=signed, draw_cross=False,
                black_bg=False, colorbar=True, figure=fig,
                title=f'{target} | {Path(selected).name.split("_")[1]}'
            )
            show(fig)
            if st.checkbox('Explore PET slices interactively', value=True):
                view = plotting.view_img(pet_img, cmap='RdBu_r' if signed else 'viridis',
                                         symmetric_cmap=signed, threshold=None,
                                         vmax=limit, black_bg=False)
                components.html(view.get_standalone(), height=500, scrolling=True)
            st.caption(
                f'PET image: {Path(selected).name}. '
                f'The display limit is the 99th percentile of absolute nonzero voxel values ({limit:.3g}). '
                'The original data are unchanged. This individual source image may differ from the combined map above. '
                'It does not show drug-induced activity. '
                'Source: Hansen et al. (2022), Table S3.'
            )
        download(pet,'hansen_receptor_values.csv',True)
    elif page=='Empirical fMRI':
        st.header('Changes in functional connectivity')
        study=st.radio('Study',['LSD (Schaefer 232)','Psilocybin (Lausanne 462)'],horizontal=True); f=load_fc(root/('sch.mat' if study.startswith('LSD') else 'psilo.mat'))
        a,b,c,d=st.columns(4); a.metric('Paired participants',len(f['subjects'])); b.metric('Regions',f['n']); c.metric('Mean Δ Fisher z',f'{f["mean"]:.4f}'); d.metric('Paired p (unadjusted)',f'{f["p"]:.4f}')
        st.caption(
            '95% confidence interval for mean connectivity change: '
            f'[{f["ci"][0]:.4f}, {f["ci"][1]:.4f}]. '
            'Results are preliminary.'
        )
        selected_subject = st.selectbox('Connectivity view', ['Group mean', *f['subjects']],
                                        format_func=lambda x: str(x) if x=='Group mean' else f'Participant {x}')
        if selected_subject == 'Group mean':
            z0=f['placebo'].mean(0); z1=f['drug'].mean(0); delta=f['delta'].mean(0)
        else:
            idx=f['subjects'].index(selected_subject)
            z0=f['placebo'][idx]; z1=f['drug'][idx]; delta=f['delta'][idx]
        lim=max(np.max(np.abs(z0)),np.max(np.abs(z1)),1e-6); dl=np.quantile(np.abs(delta),.99) or 1
        st.caption('Statistics above are group-level; matrices below reflect the selected view.')
        fig,axs=plt.subplots(1,3,figsize=(10.5,3.5),constrained_layout=True)
        matrix(axs[0],square(z0,f['n']),'Placebo',lim); im=matrix(axs[1],square(z1,f['n']),'Drug',lim); fig.colorbar(im,ax=axs[:2],shrink=.75,label='Fisher z'); im=matrix(axs[2],square(delta,f['n']),'Drug − placebo',dl); fig.colorbar(im,ax=axs[2],shrink=.75,label='Δ Fisher z'); show(fig)
        region = st.slider('Inspect functional connectivity of region (1-based)',1,f['n'],1)
        row = square(delta,f['n'])[region-1].copy(); row[region-1] = np.nan
        fig,ax=plt.subplots(figsize=(8,2.6),layout='constrained')
        ax.plot(np.arange(1,f['n']+1),row,lw=.8,color='#246B78')
        ax.axhline(0,color='gray',lw=.7); ax.set(xlabel='Connected region',ylabel='Δ Fisher z',title=f'Region {region}: drug − placebo'); show(fig)
        df=pd.DataFrame({'participant':f['subjects'],'placebo_z':f['placebo'].mean(1),'drug_z':f['drug'].mean(1),'delta_z':f['delta'].mean(1)})
        fig,ax=plt.subplots(figsize=(4.5,3.1));
        for _,r in df.iterrows(): ax.plot([0,1],[r.placebo_z,r.drug_z],marker='o',color='#246B78',alpha=.5)
        ax.set_xticks([0,1],['Placebo','Drug']); ax.set_ylabel('Mean functional connectivity (Fisher z)'); fig.tight_layout();show(fig)
        st.caption('Difference matrix display limits are the 99th percentile of absolute changes. Within-block Pearson correlations; Fisher transform before averaging scan blocks within participant. Diagonals excluded. Different cohorts and atlases cannot establish a head-to-head drug difference.')
        if f['sc'].shape!=(f['n'],f['n']): st.warning('The structural and functional datasets have different numbers of brain regions. Network modeling requires matching brain regions first.')
        download(df,'participant_connectivity.csv')
        st.subheader('Reference functional brain network (fMRI)')

        with ZipFile(find_zip(root, 'hansen_receptors')) as z:
            fc_ref = np.load(BytesIO(member(
                z, '/schaefer/fc_weighted.npy'
            )))

            coords = np.loadtxt(
                BytesIO(member(
                    z, '/schaefer/coordinates/Schaefer_100_centres.txt'
                )),
                usecols=(1, 2, 3)
            )

        if fc_ref.shape != (100, 100) or coords.shape != (100, 3):
            raise ValueError('Reference functional atlas dimensions differ')
        fc_ref = fc_ref.copy()
        np.fill_diagonal(fc_ref, 0)
        fig = plt.figure(figsize=(8, 3.2))

        plotting.plot_connectome(
            fc_ref,
            coords,
            edge_threshold=f'{st.slider("Reference fMRI edge percentile",90,99,98)}%',
            node_size=5,
            node_color='#246B78',
            edge_cmap='RdBu_r',
            display_mode='ortho',
            colorbar=True,
            figure=fig
        )

        show(fig)

        st.caption(
            'Reference functional connectivity from Hansen et al. (2022), Schaefer 100. '
            'Only the strongest connections are shown for clarity. '
            'This map does not represent drug-induced changes.'
        )
    elif page=='Diffusion MRI':
        st.header('Structural connectivity (diffusion MRI)')
        st.subheader('Anatomical reference connectome')

        with ZipFile(find_zip(root, 'hansen_receptors')) as z:
            sc = np.load(BytesIO(member(z, '/schaefer/sc_weighted.npy')))
            coords = np.loadtxt(BytesIO(member(
                z, '/schaefer/coordinates/Schaefer_100_centres.txt'
            )), usecols=(1, 2, 3))

        if (sc.shape != (100, 100) or coords.shape != (100, 3)
                or not np.isfinite(sc).all() or not np.isfinite(coords).all()
                or np.any(sc < 0) or not np.allclose(sc, sc.T)):
            raise ValueError('Unexpected Hansen structural network')

        # Select the strongest 40 unique edges for display only.
        # 40 is the default; the slider changes the display count.
        i, j = np.triu_indices(len(sc), 1)
        weights = sc[i, j]
        positive_edges = np.flatnonzero(weights > 0)
        if not len(positive_edges):
            raise ValueError('Reference structural network has no positive edges')
        n_edges = st.slider('Strongest structural connections to display', 1, min(300,len(positive_edges)), min(40,len(positive_edges)))
        keep = positive_edges[np.argsort(weights[positive_edges])[-n_edges:]]
        displayed = np.zeros_like(sc)
        displayed[i[keep], j[keep]] = weights[keep]
        displayed[j[keep], i[keep]] = weights[keep]
        fig = plt.figure(figsize=(8, 3.2))
        plotting.plot_connectome(
            displayed, coords, node_size=5, node_color='#246B78',
            edge_cmap='Blues', edge_vmin=0, edge_vmax=float(weights.max()),
            display_mode='ortho', colorbar=True, figure=fig
        )
        show(fig)
        st.caption(
            f'Hansen et al. reference structural connectome (Schaefer 100). '
            f'{len(keep)} of {len(positive_edges)} nonzero unique connections shown for clarity. '
            'The lines represent connections between parcel centers, not individual white-matter fibers. '
            'This is separate from the Singleton LSD model.'
        )

        st.subheader('Structural matrix used in the LSD model')
        structural = load_fc(root/'sch.mat')['sc']
        if (structural.shape != (232, 232) or not np.isfinite(structural).all()
                or np.any(structural < 0) or not np.allclose(structural, structural.T)):
            raise ValueError('Unexpected Singleton structural matrix')
        # Mask absent edges and use a logarithmic color scale for positive weights.
        display = structural.copy()
        np.fill_diagonal(display, 0)
        positive = display[display > 0]
        if not positive.size:
            raise ValueError('Structural matrix has no positive edges')
        lo, hi = np.percentile(positive, [1, 99])
        if hi <= lo:
            lo, hi = positive.min(), positive.max()
        if hi <= lo:
            hi = lo * 1.01
        cmap = plt.get_cmap('viridis').copy()
        cmap.set_bad('#f1f1f1')
        fig, ax = plt.subplots(figsize=(5.2, 4.1), layout='constrained')
        im = ax.imshow(np.ma.masked_less_equal(display, 0), cmap=cmap,
                       norm=LogNorm(vmin=lo, vmax=hi, clip=True),
                       interpolation='nearest', aspect='equal')
        ax.set(xlabel='Region index', ylabel='Region index',
               title='Singleton structural matrix (232 regions)')
        fig.colorbar(im, ax=ax, label='Structural weight (log scale)')
        show(fig)
        st.caption(
            'Gray denotes absent connections or the excluded diagonal. '
            'Color limits use the 1st–99th percentiles of positive weights '
            '(or the positive range if those coincide). '
            'This scaling is for display only; the model uses the original structural weights.'
        )

    elif page=='LSD network model':
        st.header('Testing the receptor-based model')
        st.markdown('A stationary linear model of regional BOLD-scale fluctuations uses the Schaefer-232 structural network and receptor maps. The Jain extension tests relative assay-derived weights; it does not simulate neuronal firing or establish in-vivo pharmacological causality.')
        f=load_fc(root/'sch.mat')
        use_jain = st.checkbox('Include Jain-weighted receptor model',value=True)
        if use_jain:
            logc = st.slider('LSD assay log10 concentration (M)',-12.0,-5.0,-8.0,.5)
            st.caption('Exploratory concentration scenario; not measured in these imaging participants. Do not select a concentration using held-out performance and then claim independent validation.')
            try:
                with st.spinner('Evaluating held-out network predictions...'):
                    table,pred,weights=run_weighted_model(root,logc)
            except ValueError as e:
                st.info(str(e) + '. Select another concentration or disable Jain weighting.')
                st.stop()
            st.dataframe(weights[['target','response','weight']].round(4),hide_index=True)
            st.caption('Three matched Singleton receptor maps: 5-HT2A, 5-HT1A and 5-HT1B. Equal-weight three-receptor comparator controls for adding the third receptor. All profiles have mean one; the fitted perturbation controls overall magnitude.')
        else:
            table,pred=run_model(root)
        summary=table.groupby('model',sort=False).agg(mean_RMSE=('RMSE','mean'),mean_pattern_r=('pattern_r','mean'))
        st.dataframe(summary.style.format('{:.6f}')); st.caption('Leave-one-participant-out, fit on training participants only. Lower RMSE is better. Pattern r is descriptive; undefined for zero change.')
        model=st.selectbox('Compare held-out prediction',list(pred),index=list(pred).index('Jain-weighted (3 receptors)') if use_jain else list(pred).index('Uniform')); obs=f['delta'].mean(0); lim=max(np.quantile(np.abs(obs),.99),np.quantile(np.abs(pred[model]),.99),1e-6)
        fig,axs=plt.subplots(1,2,figsize=(8.5,3.5),constrained_layout=True); matrix(axs[0],square(obs,232),'Observed ΔFC (fMRI)',lim); im=matrix(axs[1],square(pred[model],232),'Predicted ΔFC',lim); fig.colorbar(im,ax=axs,shrink=.8,label='Δ Fisher z');show(fig)
        fig,ax=plt.subplots(figsize=(4.5,3.1)); ax.scatter(obs,pred[model],s=3,alpha=.18,color='#246B78'); ax.set(xlabel='Observed group Δ Fisher z',ylabel='Mean held-out prediction',title=model); fig.tight_layout();show(fig)
        st.caption('Assay weights are exploratory, not known in-vivo signaling strengths. No spatial null test or external cohort validation is implemented. Both matrices use the same color scale. Group-average comparison is not a subject-specific forecast.')
        download(table,'held_out_network_scores.csv')
    elif page=='Methods & limitations':
        st.header('Methods & limitations')
        st.markdown('''**Data provenance.** Jain et al. (2025), Mendeley Data p54dxd7sf6/1; Allen Human Multiple Cortical Areas SMART-seq; Hansen et al. (2022), doi:10.1038/s41593-022-01186-3; Singleton et al. (2022), doi:10.1038/s41467-022-33578-1, Zenodo 6968138. Cite original PET studies from Hansen Table S3 as well.

**Network model.** The symmetric drift matrix is below. Structural weights are normalized by their largest eigenvalue. Receptor maps are mean-normalized; the dual profile is their equal average. The three-target Jain profile uses nonnegative interpolated assay means normalized to sum to one; the equal three-target comparator uses the same maps. For stable drift and identity noise, stationary covariance has a closed form. Training placebo connectivity selects coupling; training drug-minus-placebo connectivity selects perturbation. Identical grids are used across profiles, with unstable matrices excluded.''')
        st.latex(r'A=-I+gW+\alpha\,\mathrm{diag}(p),\qquad C=-\tfrac12 A^{-1}')
        st.markdown('''**Limitations.** BOLD is indirect, receptor availability does not equal activation, RNA does not equal protein or firing, and the structural connectome is group-level. The pilot does not establish pharmacological causality. The current project does not infer unbound brain concentration or use the old unverified Black–Leff parameters. The Jain extension uses within-range interpolation rather than fitted Black–Leff parameters. It weights only anatomically matched Singleton serotonin maps in the LSD model; Hansen maps are used separately. Future work requires fitted assay parameters, cross-atlas label matching, spatial null models and independent replication. Do not redistribute third-party data without reviewing source-specific permissions.''')
except (FileNotFoundError,ValueError,KeyError,AssertionError) as e:
    st.error(f'Cannot complete this analysis: {e}')
    st.caption('Check the local data folder and original filenames. See README.md for setup.')
