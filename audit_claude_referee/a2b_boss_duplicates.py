"""A2b: are the BOSS-only missing-sSFR rows recoverable from a second (legacy) spectrum?"""
import pandas as pd, numpy as np
from ac_common import *
obj=load_pickle(); f=build_frame(obj)
prov=pd.read_csv(f'{DATA}/sdss_spectral_provenance_dr12.csv')
print(prov.columns.tolist()); print(prov.n_spectra_for_objid.value_counts().to_dict())
f['missing']=f.sSFR_status.astype(str).eq('NosSFR')
m=f.merge(prov, left_on='specobjid', right_on='source_specobjid', how='left')
mm=m[m.missing]
print('missing rows matched to provenance:', mm.source_specobjid.notna().sum(), '/', len(mm))
print('n_spectra_for_objid among missing:', mm.n_spectra_for_objid.value_counts(dropna=False).to_dict())
print('extra_specobjid non-null among missing:', mm.extra_specobjid.notna().sum())
print('non-missing n_spectra dist:', m.loc[~m.missing,'n_spectra_for_objid'].value_counts(dropna=False).to_dict())
