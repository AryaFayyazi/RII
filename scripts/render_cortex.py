"""Cortical surface for the teaser figure, panel (a): right hemisphere of the fsaverage5 template (pial mesh, 10,242 vertices), seen
from the side and below, rendered with smooth shading by a z-buffer rasteriser (no 3-D package needed). Coloured regions come
from Wimber et al. (2015), not from us, and mark locations, not activation values:
  control   vertices within RAD mm of the right prefrontal peak at MNI (48, 11, 31) (their Fig. 5a: mid-ventrolateral prefrontal
            cortex / inferior frontal junction, more active early than late in selective retrieval)
  trace     their ventral visual cortex ROI (inferior occipital, parahippocampal, fusiform, lingual gyri), where the competitor's
            pattern was suppressed below baseline; drawn with the Desikan-Killiany labels of the same gyri (they used AAL; lateral
            occipital vertices are kept only below z = 0 for "inferior occipital")
MNI152 -> fsaverage (MNI305) uses the FreeSurfer matrix. Inputs are plain data files: pial_right / sulc_right .gii.gz (nilearn's
fsaverage5) and aparc_fsa5.csv (ENIGMA toolbox). Writes docs/figs/cortex_rh.npz (RGBA image + pixel positions of the two regions).
Usage: python -I scripts/render_cortex.py MESH_DIR APARC_CSV OUT.npz"""
import base64, gzip, sys, zlib
import xml.etree.ElementTree as ET
import numpy as np
from scipy.ndimage import gaussian_filter
MESH, APARC, OUT = sys.argv[1:4]
CTRL, TRACE = np.array([0x5B, 0x2A, 0x86]) / 255, np.array([0xC2, 0x18, 0x5B]) / 255       # overwritten by argv if given
if len(sys.argv) > 4: CTRL, TRACE = [np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)]) / 255 for h in sys.argv[4:6]]
RAD, AZ, EL, N, SS = 13.0, 12.0, -24.0, 900, 2


def gii(f):
    out = []
    for d in ET.fromstring(gzip.open(f).read()).iter("DataArray"):
        a = d.attrib; b = base64.b64decode(d.find("Data").text)
        if "GZip" in a["Encoding"]: b = zlib.decompress(b)
        dt = {"NIFTI_TYPE_FLOAT32": "f4", "NIFTI_TYPE_INT32": "i4"}[a["DataType"]]
        n = [int(a[f"Dim{i}"]) for i in range(int(a["Dimensionality"]))]
        out.append(np.frombuffer(b, ("<" if a["Endian"].startswith("Little") else ">") + dt).reshape(n))
    return out


V, F = gii(f"{MESH}/pial_right.gii.gz"); sulc = gii(f"{MESH}/sulc_right.gii.gz")[0].ravel(); V = V.astype(float)
lab = np.loadtxt(APARC, dtype=int)[10242:] - 35                              # right hemisphere; 1.. = Desikan-Killiany order
DK = dict(fusiform=7, lateraloccipital=11, lingual=13, parahippocampal=16)
M = np.array([[0.9975, -0.0073, 0.0176, -0.0429], [0.0146, 1.0009, -0.0024, 1.5496], [-0.0130, -0.0093, 0.9971, 1.1840]])  # 305 -> 152
R3 = np.linalg.inv(M[:, :3]); peak = R3 @ (np.array([48., 11., 31.]) - M[:, 3])
d = np.linalg.norm(V - peak, axis=1); ctrl = 1 / (1 + np.exp((d - RAD) / 0.9))
trace = (np.isin(lab, [DK["fusiform"], DK["lingual"], DK["parahippocampal"]]) | ((lab == DK["lateraloccipital"]) & (V[:, 2] < 0))).astype(float)
print("peak (fsaverage)", peak.round(1), "nearest vertex", d.min().round(1), "mm; control vertices", int((d < RAD).sum()), "trace vertices", int(trace.sum()))
# one level of midpoint subdivision with smooth normals -> cleaner silhouettes
fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); nrm = np.zeros_like(V)
for k in range(3): np.add.at(nrm, F[:, k], fn)
nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
if (nrm * (V - V.mean(0))).sum() < 0: nrm = -nrm
az, el = np.radians(AZ), np.radians(EL)                                       # camera on the +x side, turned to the front by AZ, below by EL
fwd = -np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
right = np.cross(fwd, [0, 0, 1.0]); right /= np.linalg.norm(right); up = np.cross(right, fwd)
P = np.stack([V @ right, V @ up, V @ -fwd], 1)                                # x right, y up, z towards the camera
lo, hi = P[:, :2].min(0), P[:, :2].max(0); S = N * SS; sc = (S - 8) / (hi - lo).max(); wh = np.ceil((hi - lo) * sc + 8).astype(int)
xy = (P[:, :2] - lo) * sc + 4; z = P[:, 2]
Z = np.full((wh[1], wh[0]), -1e9); B = np.zeros((wh[1], wh[0], 3)); T = np.full((wh[1], wh[0]), -1)
for t, (i, j, k) in enumerate(F):
    a, b, c = xy[i], xy[j], xy[k]; den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
    if abs(den) < 1e-9: continue
    x0, y0 = np.floor(np.minimum(np.minimum(a, b), c)).astype(int); x1, y1 = np.ceil(np.maximum(np.maximum(a, b), c)).astype(int) + 1
    X, Y = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
    u = ((b[1] - c[1]) * (X - c[0]) + (c[0] - b[0]) * (Y - c[1])) / den; v = ((c[1] - a[1]) * (X - c[0]) + (a[0] - c[0]) * (Y - c[1])) / den
    w = 1 - u - v; ok = (u >= -1e-6) & (v >= -1e-6) & (w >= -1e-6); zz = u * z[i] + v * z[j] + w * z[k]
    sub = Z[y0:y1, x0:x1]; ok &= zz > sub
    sub[ok] = zz[ok]; T[y0:y1, x0:x1][ok] = t; B[y0:y1, x0:x1][ok] = np.stack([u, v, w], -1)[ok]
hit = T >= 0; f = F[T[hit]]; bc = B[hit]
interp = lambda q: (q[f] * (bc if q.ndim == 1 else bc[..., None])).sum(1)
n = interp(nrm); n /= np.linalg.norm(n, axis=1, keepdims=True); view = -fwd
key = view * 0.75 + up * 0.75 - right * 0.35; key /= np.linalg.norm(key)
diff = np.clip(n @ key, 0, 1); rim = np.clip(n @ view, 0, 1); hv = key + view; hv /= np.linalg.norm(hv); spec = np.clip(n @ hv, 0, 1) ** 30
ao = np.zeros_like(Z); ao[hit] = Z[hit]; m = gaussian_filter(hit.astype(float), 9 * SS); bl = gaussian_filter(ao, 9 * SS) / np.maximum(m, 1e-6)
occ = np.clip((bl - Z)[hit] / 7.0, 0, 1)                                      # screen-space occlusion: deeper than the surround -> darker
sh = (0.42 + 0.62 * diff) * (0.55 + 0.45 * rim ** 0.6) * (1 - 0.42 * occ)
base = np.array([0.93, 0.90, 0.87]); col = np.repeat(base[None], len(n), 0)
for wgt, c in ((interp(trace), TRACE), (interp(ctrl), CTRL)):
    wgt = np.clip((wgt - 0.35) / 0.3, 0, 1)[:, None] * 0.88; col = col * (1 - wgt) + c * 1.12 * wgt
rgb = np.clip(col * sh[:, None] * 1.12 + 0.10 * spec[:, None], 0, 1)
img = np.zeros(Z.shape + (4,)); img[hit, :3] = rgb; img[hit, 3] = 1
pre = img.copy(); pre[..., :3] *= pre[..., 3:]; h2, w2 = (np.array(Z.shape) // SS) * SS
pre = pre[:h2, :w2].reshape(h2 // SS, SS, w2 // SS, SS, 4).mean((1, 3)); pre[..., :3] /= np.maximum(pre[..., 3:], 1e-6)
pos = {}
vis = np.zeros(len(V), bool); vis[np.unique(F[T[hit]])] = True
for nm, q in (("ctrl", ctrl > 0.5), ("trace", trace > 0.5)): pos[nm] = xy[q & vis].mean(0) / SS
np.savez_compressed(OUT, img=(pre[::-1] * 255).round().astype(np.uint8), **pos)     # row 0 = top; positions: x right, y up from the bottom
print(pre.shape, {k: v.round(0) for k, v in pos.items()})
