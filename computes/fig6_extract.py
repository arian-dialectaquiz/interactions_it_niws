"""
fig6_extract.py
---------------
One pass over an experiment, caching the columns Figure 6 needs.

The history files are chunked with one chunk per time record over the whole
horizontal domain, so a read of any subset decompresses the full 145 MB slab of
that record. A loop that visits the domain in along shelf tiles therefore pays
that slab once per tile, and the tiled version of fig6_work_compute.py reads
about 4.4 TB to produce a 3 km field. Reading each record once and keeping the
slope columns costs 230 GB, which is the same pattern as extract_stations.py and
extract_profiles.py.

The cache keeps u, v and w over the analysis record for a rectangular block of
each along shelf tile, wide enough in the cross shelf index to cover the slope
band of that tile with a halo of HALO points on every side, so that the
horizontal gradients of the background are formed inside a block and never
across one. Each block is a separate memory mapped file with time as the first
axis, which is the axis written one record at a time.

The script takes the experiment as its argument and writes one cache per
experiment, so the same geometry serves the joint run and the balanced flow run
and the production terms of the two are formed on identical columns. The
balanced flow run supplies the level the mesoscale term holds with neither tide
nor storm in the domain, which is the reference the joint production is measured
against in Figure 6.

  python fig6_extract.py FULL
  python fig6_extract.py BACK

A cache that is already complete for this window is left alone and the script
stops, so an interrupted session costs nothing to restart and the joint run is
never extracted twice. The three run version wrote its single cache to
./fig6_cache/, which holds exactly the joint run over the same window, so that
directory is recognised and fig6_work_compute.py reads it in place.

Outputs (in CACHE = ./fig6_cache_<RUN>/):
  geometry.npz              the grid, the tiles and the record times
  u_t000.npy, v_t000.npy, w_t000.npy, one triple per tile
"""

import os
import sys
import numpy as np
import pandas as pd
import xarray as xr
from netCDF4 import Dataset

ROOT = '/data1/roms_dd_waves/ROMS_NEW/projects/2004_paper_2/1km/'
PATHS = {'BACK': ROOT + 'avg_GLORYS_ONLY_HC.nc',
         'TIDE': ROOT + 'avg_TIDES_ONLY_HC.nc',
         'WIND': ROOT + 'avg_1km_NIWS_HC.nc',
         'FULL': ROOT + 'avg_FULL_HC.nc'}

RUN = (sys.argv[1] if len(sys.argv) > 1 else 'FULL').upper()
if RUN not in PATHS:
    raise SystemExit(f'the experiment must be one of {sorted(PATHS)}')
SRC = PATHS[RUN]
CACHE = f'./fig6_cache_{RUN}/'
LEGACY = './fig6_cache/'       # the single cache the three run version wrote
os.makedirs(CACHE, exist_ok=True)

SUB = 3                        # the same grid as fig3_area_compute.py
ETA_TILE, HALO = 48, 2
WINDOW = ('2004-03-18', '2004-04-09')
SLOPE_BAND = (200.0, 2000.0)
MAX_CACHE_GB = 40.0            # refuse to allocate more than this

print(f'experiment {RUN}')
print(f'source     {SRC}')
print(f'cache      {CACHE}')

# --------------------------------------------------------------------------
# grid and window
#
# The window is cut on the records the four experiments share, so the tiles and
# the record times are identical whichever experiment is being cached and the
# difference between two caches is the physics and not the sampling.
# --------------------------------------------------------------------------
times = {r: xr.open_dataset(p).ocean_time.values for r, p in PATHS.items()}
t_common = times['FULL']
for v in times.values():
    t_common = np.intersect1d(t_common, v)
ref = xr.open_dataset(SRC)
h, mask_rho = ref.h.values, ref.mask_rho.values
neta, nxi = h.shape

eta_s = np.arange(1, neta - 1, SUB)
xi_s = np.arange(0, nxi, SUB)
sub2 = np.ix_(eta_s, xi_s)
h_s, mask_s = h[sub2], mask_rho[sub2]
slope_s = (h_s > SLOPE_BAND[0]) & (h_s < SLOPE_BAND[1]) & (mask_s == 1)

i0 = int(np.argmin(np.abs(t_common - np.datetime64(WINDOW[0]))))
i1 = int(np.argmin(np.abs(t_common - np.datetime64(WINDOW[1]))))
tw = t_common[i0:i1 + 1]
NT = tw.size
kf = np.searchsorted(times[RUN], tw)
assert np.array_equal(times[RUN][kf], tw), 'the record times do not match'

# --------------------------------------------------------------------------
# the tiles
# --------------------------------------------------------------------------
tiles = []
for b0 in range(0, eta_s.size, ETA_TILE):
    b1 = min(b0 + ETA_TILE, eta_s.size)
    cols = np.where(slope_s[b0:b1].any(axis=0))[0]
    if cols.size == 0:
        continue
    c0 = max(int(cols[0]) - HALO, 0)
    c1 = min(int(cols[-1]) + HALO + 1, xi_s.size)
    rows = eta_s[b0:b1]
    hlo = min(HALO, (rows[0] - 1)//SUB)
    hhi = min(HALO, (neta - 2 - rows[-1])//SUB)
    ys = np.arange(rows[0] - hlo*SUB, rows[-1] + hhi*SUB + 1, SUB)
    tiles.append(dict(b0=b0, b1=b1, c0=c0, c1=c1, hlo=hlo,
                      ys=ys, xs=xi_s[c0:c1]))

nlev = ref.s_rho.size
gb = sum(t['ys'].size*t['xs'].size for t in tiles)*nlev*NT*4*3/1e9
print(f'{len(tiles)} tiles, {NT} records, {nlev} levels')
for k, t in enumerate(tiles):
    print(f'  tile {k:02d}  rows {t["b0"]:4d}:{t["b1"]:4d}  '
          f'cols {t["c0"]:4d}:{t["c1"]:4d}  block {t["ys"].size} x {t["xs"].size}')
print(f'cache {gb:.1f} GB for u, v and w')
if gb > MAX_CACHE_GB:
    raise SystemExit(f'the cache exceeds {MAX_CACHE_GB} GB, raise SUB or shorten WINDOW')


def cache_ready(d):
    """True when the directory already holds a complete cache for this window.

    The geometry has to match tile for tile and record for record, and every
    block has to be present at its full shape, so a pass that was interrupted
    partway leaves a cache this returns False for and the extraction is redone.
    """
    g = d + 'geometry.npz'
    if not os.path.exists(g):
        return False
    try:
        z = np.load(g, allow_pickle=True)
        if int(z['ntiles']) != len(tiles) or int(z['SUB']) != SUB:
            return False
        if not np.array_equal(z['time'].astype('datetime64[s]'),
                              tw.astype('datetime64[s]')):
            return False
        for k, t in enumerate(tiles):
            for v in ('u', 'v', 'w'):
                f = d + f'{v}_t{k:03d}.npy'
                if not os.path.exists(f):
                    return False
                if np.lib.format.open_memmap(f, mode='r').shape != \
                        (NT, t['ys'].size, t['xs'].size, nlev):
                    return False
    except Exception:
        return False
    return True


if cache_ready(CACHE):
    raise SystemExit(f'{CACHE} already holds a complete cache for this window, '
                     'nothing to do')
if RUN == 'FULL' and cache_ready(LEGACY):
    raise SystemExit(f'{LEGACY} already holds this experiment over the same window, '
                     'written by the three run version. fig6_work_compute.py reads it '
                     'in place, so the joint run does not need extracting again')

geo = dict(SUB=SUB, ETA_TILE=ETA_TILE, HALO=HALO, ntiles=len(tiles),
           eta_s=eta_s, xi_s=xi_s, i0=i0, i1=i1, time=tw.astype('datetime64[s]'),
           window=np.array(WINDOW), slope_band=np.array(SLOPE_BAND), nlev=nlev,
           run=np.array(RUN), source=np.array(SRC),
           b0=np.array([t['b0'] for t in tiles]), b1=np.array([t['b1'] for t in tiles]),
           c0=np.array([t['c0'] for t in tiles]), c1=np.array([t['c1'] for t in tiles]),
           hlo=np.array([t['hlo'] for t in tiles]))
for k, t in enumerate(tiles):
    geo[f'ys{k:03d}'], geo[f'xs{k:03d}'] = t['ys'], t['xs']
np.savez(CACHE + 'geometry.npz', **geo)

store = []
for k, t in enumerate(tiles):
    shp = (NT, t['ys'].size, t['xs'].size, nlev)
    store.append({v: np.lib.format.open_memmap(CACHE + f'{v}_t{k:03d}.npy', mode='w+',
                                               dtype=np.float32, shape=shp)
                  for v in ('u', 'v', 'w')})

# --------------------------------------------------------------------------
# the single pass
# --------------------------------------------------------------------------
ncf = Dataset(SRC)
ncf.set_auto_mask(False)
vu, vv, vw = ncf.variables['u'], ncf.variables['v'], ncf.variables['w']
idx = []
for t in tiles:
    idx.append(dict(
        u=np.ix_(np.minimum(t['ys'], vu.shape[-2] - 1),
                 np.minimum(t['xs'], vu.shape[-1] - 1)),
        v=np.ix_(np.minimum(t['ys'], vv.shape[-2] - 1),
                 np.minimum(t['xs'], vv.shape[-1] - 1)),
        w=np.ix_(np.minimum(t['ys'], vw.shape[-2] - 1),
                 np.minimum(t['xs'], vw.shape[-1] - 1))))
t0 = pd.Timestamp.now()
for n, k in enumerate(kf):
    su, sv, sw = vu[k], vv[k], vw[k]
    sw = 0.5*(sw[:-1] + sw[1:])
    for j in range(len(tiles)):
        store[j]['u'][n] = np.moveaxis(su[:, idx[j]['u'][0], idx[j]['u'][1]], 0, -1)
        store[j]['v'][n] = np.moveaxis(sv[:, idx[j]['v'][0], idx[j]['v'][1]], 0, -1)
        store[j]['w'][n] = np.moveaxis(sw[:, idx[j]['w'][0], idx[j]['w'][1]], 0, -1)
    if n == 9 or (n + 1) % 24 == 0:
        el = (pd.Timestamp.now() - t0).total_seconds()
        print(f'{n+1:4d} of {NT} records, {el/60:.1f} min, '
              f'{el/(n+1):.2f} s per record, '
              f'{(NT - n - 1)*el/(n+1)/60:.0f} min left', flush=True)
ncf.close()
for s in store:
    for v in s.values():
        v.flush()
print(f'cache for {RUN} written to {CACHE} in '
      f'{(pd.Timestamp.now() - t0).total_seconds()/60:.1f} min')
