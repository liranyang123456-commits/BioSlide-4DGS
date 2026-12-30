"""Bone-driven rigid translation pre-alignment for FBCT(moving) -> CBCT(fixed) pairs.

Works in array-axis physical coordinates (identity direction, zero origin), so the translation is
returned as (tz, ty, tx) in mm along the (Z, Y, X) array axes. With m'(x) = m(x + t), any
fixed->moving pull field d' estimated on (f, m') gives the exact total field d(x) = d'(x) + t.
"""
import numpy as np
import SimpleITK as sitk
from scipy.ndimage import binary_dilation, map_coordinates


def _img(a, sp_zyx):
    im = sitk.GetImageFromArray(np.ascontiguousarray(a, np.float32))  # numpy zyx -> sitk xyz
    im.SetSpacing((float(sp_zyx[2]), float(sp_zyx[1]), float(sp_zyx[0])))
    return im


def estimate_translation(f_v, m_v, sp_zyx, bone_hu=250.0, seed=42):
    fov = f_v > -1150.0
    bone = binary_dilation(m_v > bone_hu, iterations=3)
    F_, M_ = _img(np.where(fov, f_v, np.median(f_v[fov])), sp_zyx), _img(m_v, sp_zyx)
    R = sitk.ImageRegistrationMethod()
    R.SetMetricAsMattesMutualInformation(32)
    R.SetMetricSamplingStrategy(R.RANDOM); R.SetMetricSamplingPercentage(0.15, seed)
    R.SetMetricFixedMask(sitk.Cast(_img(fov.astype(np.float32), sp_zyx) > 0.5, sitk.sitkUInt8))
    R.SetMetricMovingMask(sitk.Cast(_img(bone.astype(np.float32), sp_zyx) > 0.5, sitk.sitkUInt8))
    R.SetOptimizerAsRegularStepGradientDescent(learningRate=2.0, minStep=0.02, numberOfIterations=200, relaxationFactor=0.6)
    R.SetOptimizerScalesFromPhysicalShift()
    R.SetShrinkFactorsPerLevel([4, 2, 1]); R.SetSmoothingSigmasPerLevel([2, 1, 0]); R.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    R.SetInterpolator(sitk.sitkLinear); R.SetInitialTransform(sitk.TranslationTransform(3), inPlace=False)
    T = R.Execute(F_, M_)
    p = T.GetParameters()
    if len(p) != 3:
        p = sitk.CompositeTransform(T).GetNthTransform(0).GetParameters()
    tx, ty, tz = p
    return np.array([tz, ty, tx], np.float64), float(R.GetMetricValue())


def shift_moving(m_v, t_zyx_mm, sp_zyx):
    """m'(x) = m(x + t), linear, padded with m_v.min() to keep the moving image's own padding convention."""
    Z, Y, X = m_v.shape
    tv = np.asarray(t_zyx_mm) / np.asarray(sp_zyx, np.float64)
    out = np.empty_like(m_v, dtype=np.float32)
    yy, xx = np.meshgrid(np.arange(Y, dtype=np.float64) + tv[1], np.arange(X, dtype=np.float64) + tv[2], indexing="ij")
    for z in range(Z):
        c = np.stack([np.full_like(yy, z + tv[0]), yy, xx])
        out[z] = map_coordinates(m_v, c, order=1, mode="constant", cval=float(m_v.min()))
    return out


def add_translation(d_zyx_mm, t_zyx_mm):
    return (d_zyx_mm + np.asarray(t_zyx_mm, np.float32).reshape(3, 1, 1, 1)).astype(np.float32)
