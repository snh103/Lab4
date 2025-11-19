import pandas as pd
import numpy as np

# Load dataset
fn = 'L4L5dataset.csv'
df = pd.read_csv(fn)
# Filter to twins (MZ=1, DZ=2)
_twins = df[df['gn_y_genrel_zyg__01'].isin([1,2])].copy()

# Helper to build twin pairs for a given column name (base column without suffix)
def make_pairs(twins, col_base):
    pairs = twins.merge(
        twins[['study_id', col_base]],
        left_on='gn_y_genrel_id__paired__01',
        right_on='study_id',
        suffixes=('_1', '_2')
    )
    c1 = f"{col_base}_1"
    c2 = f"{col_base}_2"
    # convert to numeric and handle missing codes
    pairs[[c1, c2]] = pairs[[c1, c2]].apply(pd.to_numeric, errors='coerce')
    pairs[[c1, c2]] = pairs[[c1, c2]].replace({777: np.nan, 888: np.nan, 999: np.nan})
    pairs = pairs.loc[pairs['study_id_1'] < pairs['study_id_2']].copy()
    pairs = pairs.dropna(subset=[c1, c2])
    return pairs, c1, c2

# Correlation function
def twin_corr(pairs, c1, c2, mask=None):
    if mask is None:
        df = pairs
    else:
        df = pairs.loc[mask]
    if len(df) <= 1:
        return np.nan
    return np.corrcoef(df[c1], df[c2])[0,1]

# Externalizing variable base name
ext_base = 'mh_p_cbcl__synd__ext_sum'
pairs_ext, e1, e2 = make_pairs(_twins, ext_base)
MZ_ext = pairs_ext['gn_y_genrel_zyg__01'] == 1
DZ_ext = pairs_ext['gn_y_genrel_zyg__01'] == 2
mz_corr_ext = twin_corr(pairs_ext, e1, e2, MZ_ext)
dz_corr_ext = twin_corr(pairs_ext, e1, e2, DZ_ext)

# UPPS negative urgency variable base name
upps_base = 'mh_y_upps__nurg_sum'
pairs_upps, u1, u2 = make_pairs(_twins, upps_base)
MZ_upps = pairs_upps['gn_y_genrel_zyg__01'] == 1
DZ_upps = pairs_upps['gn_y_genrel_zyg__01'] == 2
mz_corr_upps = twin_corr(pairs_upps, u1, u2, MZ_upps)
dz_corr_upps = twin_corr(pairs_upps, u1, u2, DZ_upps)

# Directed concordance: proportion of co-twins also >= q-quantile given a proband >= q-quantile
def directed_concordance(twins, pairs, col_base, c1, c2, q=0.85, mask=None):
    # compute threshold on the full twin sample for that variable
    vals = pd.to_numeric(twins[col_base], errors='coerce').replace({777: np.nan, 888: np.nan, 999: np.nan})
    thresh = np.nanquantile(vals, q)
    # use pairs DataFrame; count proband occurrences across both directions
    if mask is None:
        df = pairs
    else:
        df = pairs.loc[mask]
    if len(df) == 0:
        return np.nan
    proband_count = 0
    concordant_count = 0
    for _, row in df[[c1, c2]].iterrows():
        a = row[c1]
        b = row[c2]
        if pd.notna(a) and a >= thresh:
            proband_count += 1
            if pd.notna(b) and b >= thresh:
                concordant_count += 1
        if pd.notna(b) and b >= thresh:
            proband_count += 1
            if pd.notna(a) and a >= thresh:
                concordant_count += 1
    if proband_count == 0:
        return np.nan
    return concordant_count / proband_count

# compute directed concordance at q=0.85
q = 0.85
dc_mz_ext = directed_concordance(_twins, pairs_ext, ext_base, e1, e2, q=q, mask=MZ_ext)
dc_dz_ext = directed_concordance(_twins, pairs_ext, ext_base, e1, e2, q=q, mask=DZ_ext)
dc_mz_upps = directed_concordance(_twins, pairs_upps, upps_base, u1, u2, q=q, mask=MZ_upps)
dc_dz_upps = directed_concordance(_twins, pairs_upps, upps_base, u1, u2, q=q, mask=DZ_upps)
# Print results
print('Externalizing:')
print(f'  MZ r = {mz_corr_ext:.3f}, DZ r = {dz_corr_ext:.3f}, gap = {mz_corr_ext - dz_corr_ext:.3f}')
print('UPPS Negative Urgency:')
print(f'  MZ r = {mz_corr_upps:.3f}, DZ r = {dz_corr_upps:.3f}, gap = {mz_corr_upps - dz_corr_upps:.3f}')

# Also print sample sizes
print('\nSample sizes:')
print('Externalizing pairs total:', len(pairs_ext))
print('  MZ:', int(MZ_ext.sum()), 'DZ:', int(DZ_ext.sum()))
print('UPPS pairs total:', len(pairs_upps))
print('  MZ:', int(MZ_upps.sum()), 'DZ:', int(DZ_upps.sum()))
