import sys; sys.path.insert(0,'/ssdsto1/data/mnt/wasp_lit')
import numpy as np, math, pandas as pd
import fitlib as F
c = pd.read_csv('/ssdsto1/data/mnt/wasp_lit/lit/claret2011_quadLD_VR.csv')
def ld(teff, filt, logg=4.5, met='L', mod='A'):
    s = c[(c.Filt == filt) & (c.Met == met) & (c.Mod == mod) & (c.logg == logg)].sort_values('Teff')
    return float(np.interp(teff, s.Teff, s.a)), float(np.interp(teff, s.Teff, s.b))

# WASP-4 b: Basturk et al. 2025 (global model: Table 4); Teff Bonomo 2017 5436 K; filter V
W4 = dict(P=1.3382314, k=0.15205, aR=5.411, inc=88.05, filt='V', teff=5436.0,
          tc_pred=2460928.602778, tc_tess=2460928.60266, texp=30.0)
W4['b'] = W4['aR'] * math.cos(math.radians(W4['inc']))
# WASP-145 A b: variants
W145 = dict(P=1.7690381, filt='R', teff=4900.0, tc_pred=2460930.644160, texp=30.0)
W145_VARIANTS = {
  'Kokori2023 (k=0.108, a/R=8.09, i=83.3)': dict(k=0.108, aR=8.09, inc=83.3),
  'Hellier2019 medians (k=sqrt(0.0116), b=0.97, i=83.3 -> a/R=b/cos i)': dict(k=math.sqrt(0.0116), aR=0.97/math.cos(math.radians(83.3)), inc=83.3),
}
def model_flux(t, pars, tc, u=None, nsub=3):
    if u is None: u = ld(pars['teff'], pars['filt'])
    b = pars['aR'] * math.cos(math.radians(pars['inc']))
    return F.transit_flux(t, tc, pars['P'], pars['k'], pars['aR'], b, u[0], u[1], texp=pars['texp'], nsub=nsub)
