"""Independent multi-stencil fold audit, distinct from the central-difference operator
that the model's correction optimizes. Fields: (3,Z,Y,X) displacement in mm, channels
(dz,dy,dx); spacing (sz,sy,sx) in mm. Mapping phi = x + u in physical space, so
J = I + du/dx_phys. Run with no args for synthetic self-tests.
"""
import numpy as np

AXES = (0, 1, 2)


def _central_det(disp, spacing):
    """Reproduce the model's central-difference operator (np.gradient) for cross-check."""
    uz, uy, ux = disp
    sz, sy, sx = [float(s) for s in spacing]
    g = [np.gradient(c, sz, sy, sx) for c in (uz, uy, ux)]
    J = np.empty(disp.shape[1:] + (3, 3))
    for r in range(3):
        for a in range(3):
            J[..., r, a] = g[r][a] + (1.0 if r == a else 0.0)
    return np.linalg.det(J)


def _onesided_partials(disp, spacing):
    """Forward/backward partials of each component, cropped to the common interior
    [1:-1,1:-1,1:-1] so all eight corner stencils are defined on the same voxels."""
    sl_i = (slice(1, -1),) * 3
    out = {}
    for comp in range(3):
        U = disp[comp]
        for a in AXES:
            sp = float(spacing[a])
            up = np.take(U, range(2, U.shape[a]), axis=a)      # U[i+1]
            u0 = np.take(U, range(1, U.shape[a] - 1), axis=a)   # U[i]
            um = np.take(U, range(0, U.shape[a] - 2), axis=a)   # U[i-1]
            # restrict the non-differenced axes to interior
            def crop(arr, keep_axis):
                idx = [slice(1, -1)] * 3
                idx[keep_axis] = slice(None)
                return arr[tuple(idx)]
            fwd = crop((up - u0) / sp, a)
            bwd = crop((u0 - um) / sp, a)
            out[(comp, a, 'f')] = fwd
            out[(comp, a, 'b')] = bwd
    return out, sl_i


def multistencil(disp, spacing):
    """Return per-voxel (interior) min determinant over the 8 one-sided corner stencils
    and the central-difference determinant on the same interior."""
    disp = np.ascontiguousarray(disp, dtype=np.float64)
    part, sl_i = _onesided_partials(disp, spacing)
    shape_i = part[(0, 0, 'f')].shape
    dets = []
    for kz in 'fb':
        for ky in 'fb':
            for kx in 'fb':
                kinds = {0: kz, 1: ky, 2: kx}
                J = np.empty(shape_i + (3, 3))
                for r in range(3):
                    for a in AXES:
                        J[..., r, a] = part[(r, a, kinds[a])] + (1.0 if r == a else 0.0)
                dets.append(np.linalg.det(J))
    dets = np.stack(dets, 0)
    central = _central_det(disp, spacing)[sl_i]
    return dict(min_det=dets.min(0), mean_det=dets.mean(0), central_det=central, interior=sl_i)


def band_from_mask(mask, spacing, mm=10.0):
    """Pleural band: voxels within +/- mm of the lung-mask surface."""
    from scipy.ndimage import distance_transform_edt as edt
    m = mask > 0.5
    inside = edt(m, sampling=spacing)
    outside = edt(~m, sampling=spacing)
    sdf = outside - inside
    return np.abs(sdf) <= mm


def audit(disp, spacing, lung_mask=None, band_mm=10.0):
    r = multistencil(disp, spacing)
    sl = r['interior']
    out = {}
    rois = {'fov': np.ones(r['min_det'].shape, bool)}
    if lung_mask is not None:
        lm = (lung_mask > 0.5)[sl]
        out_full = {}
        rois['lung'] = lm
        rois['pleural_band'] = band_from_mask(lung_mask, spacing, band_mm)[sl] & (lm | ~lm)
    for name, roi in rois.items():
        md = r['min_det'][roi]
        cd = r['central_det'][roi]
        if md.size == 0:
            continue
        out[name] = dict(
            n=int(md.size),
            ndv_multistencil_pct=float(100.0 * np.mean(md <= 0.0)),
            ndv_central_pct=float(100.0 * np.mean(cd <= 0.0)),
            min_det_multistencil=float(md.min()),
            min_det_central=float(cd.min()),
        )
    return out


# --------------------------------------------------------------------------- #
def _grid_phys(shape, spacing):
    zz, yy, xx = np.meshgrid(*[np.arange(n) * float(spacing[a]) for a, n in enumerate(shape)], indexing='ij')
    return np.stack([zz, yy, xx], 0)


def _selftest():
    rng = np.random.default_rng(0)
    shape = (24, 28, 30)
    spacing = (2.5, 1.2, 1.0)  # anisotropic on purpose
    X = _grid_phys(shape, spacing)
    ok = True

    def check(name, cond):
        nonlocal ok
        ok = ok and cond
        print(('PASS' if cond else 'FAIL'), name)

    # 1. identity
    a = audit(np.zeros((3,) + shape), spacing)
    check('identity det==1', np.isclose(a['fov']['min_det_multistencil'], 1.0, atol=1e-9)
          and a['fov']['ndv_multistencil_pct'] == 0.0)

    # 2. uniform translation
    u = np.zeros((3,) + shape); u[0] += 3.3; u[1] -= 1.1
    a = audit(u, spacing)
    check('translation det==1', np.isclose(a['fov']['min_det_multistencil'], 1.0, atol=1e-9))

    # 3. global expansion s per axis: phi=s*x -> det = sz*sy*sx
    s = np.array([1.10, 0.95, 1.05])
    u = (s[:, None, None, None] - 1.0) * X
    a = audit(u, spacing)
    check('anisotropic scale det', np.isclose(a['fov']['min_det_multistencil'], float(np.prod(s)), atol=1e-6)
          and a['fov']['ndv_multistencil_pct'] == 0.0)

    # 4. strong compression that must fold somewhere; multistencil >= central
    u = np.zeros((3,) + shape)
    c = np.array(shape) / 2
    gz, gy, gx = [np.arange(n) - c[a] for a, n in enumerate(shape)]
    bump = np.exp(-((gz[:, None, None] / 3) ** 2 + (gy[None, :, None] / 3) ** 2 + (gx[None, None, :] / 3) ** 2))
    u[0] = -40.0 * bump * gz[:, None, None]
    a = audit(u, spacing)
    check('fold present', a['fov']['ndv_multistencil_pct'] > 0.0 and a['fov']['min_det_multistencil'] < 0.0)
    check('multistencil >= central', a['fov']['ndv_multistencil_pct'] >= a['fov']['ndv_central_pct'] - 1e-9)

    # 5. central-det cross-check vs the model's own operator on a smooth random field
    u = np.zeros((3,) + shape)
    from scipy.ndimage import gaussian_filter
    for k in range(3):
        u[k] = gaussian_filter(rng.standard_normal(shape), 2.0) * 1.5
    r = multistencil(u, spacing)
    ref = _central_det(u, spacing)[r['interior']]
    check('central operator matches metrics_l2r form', np.allclose(r['central_det'], ref, atol=1e-9))

    # 6. mask ROIs populated
    mask = (np.linalg.norm((X - (np.array(shape) * np.array(spacing))[:, None, None, None] / 2), axis=0) < 12).astype(float)
    a = audit(np.zeros((3,) + shape), spacing, lung_mask=mask, band_mm=4.0)
    check('rois present', set(a) >= {'fov', 'lung', 'pleural_band'} and a['lung']['n'] > 0 and a['pleural_band']['n'] > 0)

    print('ALL_PASS' if ok else 'HAS_FAIL')
    return ok


if __name__ == '__main__':
    import sys
    sys.exit(0 if _selftest() else 1)
