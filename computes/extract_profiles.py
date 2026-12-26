"""
extract_profiles.py
-------------------
Depth-resolved velocity at several hundred columns of the slope band, one pass
per experiment, cached for the vertical diagnostics of Figure 5.

Why this exists. The history files are chunked one time record at a time over
the whole horizontal domain, so reading any subset of a record decompresses the
full slab. Extracting six hundred columns therefore costs the same as
extracting six, and it turns every vertical diagnostic from a set of single
points, where the mesoscale decorrelation between separate integrations is not
averaged down, into an area composite with the standing of the area integrals
of Figure 3.

The columns are drawn from the slope band, thinned to about NTARGET points, and
each carries its sector, its detuning and its balanced vorticity so the
profiles can be composited the same way the maps are.

The record loop is written against netCDF4 rather than a chunked xarray graph,
which is the pattern fig6_extract.py already uses on the same files. A chunked
graph materialises a whole block of records over the whole domain before it
indexes the columns out of it, some gigabytes per variable per block, and the
machine spends its time moving that block through memory rather than
decompressing. Holding one record at a time keeps the working set at the size of
a single slab, and the loop prints its rate so the cost is visible while it runs.

The balanced flow experiment joins the three that were extracted first, and the
superposition of Figure 7 is formed column by column as TIDE + WIND - BACK, so
the four caches have to hold the same columns in the same order. The selection
below is deterministic and returns the same set whenever the grid and the
Figure 1 detuning are unchanged, and when a cache of another experiment is
already on disk its point list and its per column metadata are adopted outright,
so a rebuilt fig1_data.nc cannot shift the columns of one experiment against the
others without the run stopping.

Outputs (in OUTDIR): profiles_BACK.nc, profiles_TIDE.nc, profiles_WIND.nc,
profiles_FULL.nc
"""

import os
import numpy as np
import xarray as xr
import pandas as pd
from netCDF4 import Dataset

ROOT = '/data1/roms_dd_waves/ROMS_NEW/projects/2004_paper_2/1km/'
RUNS = {'BACK': ROOT + 'avg_GLORYS_ONLY_HC.nc',
        'TIDE': ROOT + 'avg_TIDES_ONLY_HC.nc',
        'WIND': ROOT + 'avg_1km_NIWS_HC.nc',
        'FULL': ROOT + 'avg_FULL_HC.nc'}
FIG1 = './fig1_out/fig1_data.nc'
OUTDIR = './profiles/'
os.makedirs(OUTDIR, exist_ok=True)

ONLY = ['BACK']             # the other three are already on disk, set to None for all
NTARGET = 600               # columns kept, chosen to sample the slope band evenly
SLOPE_BAND = (200.0, 2000.0)
EDGE_BUFFER = 60
REGION_ETA = {'South': (0, 420), 'Central': (421, 900), 'North': (901, 10**6)}
DC_EPOCH = 'T3'
WITH_RHO = True             # density, for the stratification of the interior
REPORT_EVERY = 25           # records between progress lines
OMEGA_M2 = 2*np.pi/(12.4206012*3600.0)
OMEGA_E = 7.2921159e-5

TODO = [r for r in RUNS if not ONLY or r in ONLY]
print('extracting ' + ', '.join(TODO))

# --------------------------------------------------------------------------
# the records the four experiments share
#
# The four integrations were stopped at different times, so the balanced flow
# run carries 727 hours where the wind run carries 649, all of them written at
# the same hour and from the same start. Every quantity of the manuscript is a
# difference between experiments at the same hour, so the records beyond the
# shortest run can never enter one, and extracting them would cost a tenth of
# the pass to write columns no figure can read. The cache is therefore cut to
# the shared record, which also removes the intersection every compute script
# would otherwise have to make.
#
# The match is made on the stamps rounded to the second, because the model
# writes a sub-second part that differs between integrations, while the stamps
# written to the cache are the ones of the experiment itself, which is what the
# three caches already on disk hold.
# --------------------------------------------------------------------------
TIMES = {r: xr.open_dataset(p).ocean_time.values for r, p in RUNS.items()}
KEY = {r: v.astype('datetime64[s]') for r, v in TIMES.items()}
t_key = KEY[list(RUNS)[0]]
for v in KEY.values():
    t_key = np.intersect1d(t_key, v)
KEEP = {}
for r in RUNS:
    k = np.searchsorted(KEY[r], t_key)
    assert np.array_equal(KEY[r][k], t_key), f'the record times of {r} do not match'
    KEEP[r] = k
print(f'{t_key.size} records shared by the four experiments, '
      f'{str(t_key[0])[:16]} to {str(t_key[-1])[:16]}')
for r in RUNS:
    print(f'   {r} holds {TIMES[r].size}, {TIMES[r].size - t_key.size} beyond the shared record')

# --------------------------------------------------------------------------
# choose the columns once, from the grid and the Figure 1 detuning
# --------------------------------------------------------------------------
ref = xr.open_dataset(RUNS['FULL'])
h, lat, lon = ref.h.values, ref.lat_rho.values, ref.lon_rho.values
mask = ref.mask_rho.values
neta, nxi = h.shape

fig1 = xr.open_dataset(FIG1)
dc = np.full_like(h, np.nan)
dc[1:, 1:] = fig1.dc.sel(epoch=DC_EPOCH).values
strained = np.zeros_like(h, dtype=bool)
strained[1:, 1:] = fig1.strained.sel(epoch=DC_EPOCH).values

inside = np.zeros_like(mask, dtype=bool)
inside[EDGE_BUFFER:-EDGE_BUFFER, EDGE_BUFFER:-EDGE_BUFFER] = True
slope = (h > SLOPE_BAND[0]) & (h < SLOPE_BAND[1]) & (mask == 1) & inside
usable = slope & ~strained & np.isfinite(dc)

# thin the usable band down to about NTARGET columns, evenly in index space
idx = np.argwhere(usable)
step = max(int(np.sqrt(idx.shape[0]/max(NTARGET, 1))), 1)
keep = (idx[:, 0] % step == 0) & (idx[:, 1] % step == 0)
idx = idx[keep]
if idx.shape[0] > 2*NTARGET:                       # a second thinning if needed
    idx = idx[::int(np.ceil(idx.shape[0]/NTARGET))]
eta_i, xi_i = idx[:, 0], idx[:, 1]
npt = eta_i.size
print(f'{npt} columns from {usable.sum()} usable slope points, thinning step {step}')

# --------------------------------------------------------------------------
# a cache already written decides the columns
#
# Every quadratic quantity of Figure 7 is composited over the point index and
# the reference is built as a difference between experiments at the same point,
# so a column that moved between two extractions would put the energy of one
# place against the energy of another. Adopting the point list and the detuning
# of an existing cache makes that impossible, and a selection that no longer
# reproduces it is reported rather than corrected silently.
# --------------------------------------------------------------------------
dc_p, zof_p, sector_p = None, None, None
PREF = ['FULL', 'WIND', 'TIDE', 'BACK']
found = [(r, OUTDIR + f'profiles_{r}.nc') for r in PREF
         if r not in TODO and os.path.exists(OUTDIR + f'profiles_{r}.nc')]
prev = found[0] if found else None
if prev is not None:
    held = {}
    for r, f in found:
        d0 = xr.open_dataset(f)
        held[r] = (d0.eta.values.astype(int), d0.xi.values.astype(int),
                   d0.dc.values, d0.zof.values, d0.sector.values)
        d0.close()
    e0, x0, dc_p, zof_p, sector_p = held[prev[0]]
    print(f'columns adopted from {prev[1]}, {e0.size} points')
    for r, _ in found[1:]:
        agree = (np.array_equal(held[r][0], e0) and np.array_equal(held[r][1], x0))
        print(f'   profiles_{r}.nc {"agrees with it" if agree else "DISAGREES WITH IT"}')
        if not agree:
            print('      that cache sits on different columns and has to be rebuilt,')
            print('      otherwise the superposition of Figure 7 differences two places')
    same = (e0.size == npt and np.array_equal(e0, eta_i) and np.array_equal(x0, xi_i))
    print(f'   the selection made here is '
          f'{"identical to it" if same else "DIFFERENT FROM it"}')
    if not same:
        print('   the grid or the Figure 1 detuning changed since that cache was written,')
        print('   and the cache is what the composites are built on, so it takes precedence')
    eta_i, xi_i = e0, x0
    npt = eta_i.size

if dc_p is None:
    dc_p = dc[eta_i, xi_i]
    f_rho = 2*OMEGA_E*np.sin(np.radians(lat[eta_i, xi_i]))
    f_eff = -(dc_p + 0.5*OMEGA_M2)
    zof_p = 2*(f_eff - f_rho)/f_rho
    sector_p = np.select([(eta_i >= lo) & (eta_i <= hi) for lo, hi in REGION_ETA.values()],
                         [2 if k == 'North' else 1 if k == 'Central' else 0
                          for k in REGION_ETA], default=-1)
for k, code in (('South', 0), ('Central', 1), ('North', 2)):
    print(f'   {k}: {(sector_p == code).sum()} columns')


def extract(run, path):
    print(f'--- {run} ---', flush=True)
    meta = xr.open_dataset(path, decode_times=True)
    kf = KEEP[run]
    t = meta.ocean_time.values[kf]
    nt, nlev = t.size, meta.s_rho.size
    print(f'{nt} records of the {meta.ocean_time.size} in the file, '
          f'{nlev} levels, {npt} columns', flush=True)

    nc = Dataset(path)
    nc.set_auto_mask(False)
    vu, vv = nc.variables['u'], nc.variables['v']
    vr = nc.variables['rho'] if WITH_RHO else None
    # the staggered faces of a column, clipped so the outermost column of the
    # grid cannot index past the end of a face array
    eu = np.minimum(eta_i, vu.shape[-2] - 1)
    xu0 = np.clip(xi_i - 1, 0, vu.shape[-1] - 1)
    xu1 = np.minimum(xi_i, vu.shape[-1] - 1)
    ev0 = np.clip(eta_i - 1, 0, vv.shape[-2] - 1)
    ev1 = np.minimum(eta_i, vv.shape[-2] - 1)
    xv = np.minimum(xi_i, vv.shape[-1] - 1)

    A = dict(u=np.full((nt, nlev, npt), np.nan, np.float32),
             v=np.full((nt, nlev, npt), np.nan, np.float32))
    if WITH_RHO:
        A['rho'] = np.full((nt, nlev, npt), np.nan, np.float32)

    t0 = pd.Timestamp.now()
    for n, k in enumerate(kf):
        s = vu[k]
        A['u'][n] = 0.5*(s[:, eu, xu0] + s[:, eu, xu1])
        s = vv[k]
        A['v'][n] = 0.5*(s[:, ev0, xv] + s[:, ev1, xv])
        if WITH_RHO:
            s = vr[k]
            A['rho'][n] = s[:, eta_i, xi_i]
        del s
        if n == 4 or (n + 1) % REPORT_EVERY == 0:
            el = (pd.Timestamp.now() - t0).total_seconds()
            print(f'{n+1:4d} of {nt} records, {el/60:.1f} min, {el/(n+1):.2f} s per record, '
                  f'{(nt - n - 1)*el/(n+1)/60:.0f} min left', flush=True)
    nc.close()

    out = {v: (('ocean_time', 's_rho', 'point'), A[v]) for v in A}
    res = xr.Dataset(out, coords=dict(ocean_time=t, point=np.arange(npt),
                                      s_rho=meta.s_rho.values, s_w=meta.s_w.values))
    res = res.assign(h=('point', h[eta_i, xi_i]), lat=('point', lat[eta_i, xi_i]),
                     lon=('point', lon[eta_i, xi_i]), eta=('point', eta_i),
                     xi=('point', xi_i), dc=('point', dc_p),
                     zof=('point', zof_p), sector=('point', sector_p),
                     Cs_r=('s_rho', meta.Cs_r.values), Cs_w=('s_w', meta.Cs_w.values))
    res.attrs.update(hc=float(meta.hc.values), Vtransform=int(meta.Vtransform.values),
                     run=run, source=path, dc_epoch=DC_EPOCH,
                     sector_codes='0 South, 1 Central, 2 North',
                     region_eta=str(REGION_ETA), slope_band=str(SLOPE_BAND),
                     columns_from=prev[1] if prev is not None else 'selected here',
                     records='the record shared by the four experiments',
                     t_start=str(t[0])[:19], t_end=str(t[-1])[:19])
    fout = OUTDIR + f'profiles_{run}.nc'
    res.to_netcdf(fout, encoding={'ocean_time': {'units': 'nanoseconds since 2004-01-01',
                                                 'dtype': 'int64'}})
    print('wrote', fout, f'{os.path.getsize(fout)/1e6:.1f} MB in '
          f'{(pd.Timestamp.now() - t0).total_seconds()/60:.1f} min', flush=True)


for run, path in RUNS.items():
    if run not in TODO:
        print(f'skipping {run}')
        continue
    extract(run, path)
