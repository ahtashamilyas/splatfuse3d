import os, tempfile, torch, torch.nn.functional as F
# Run from the repository root, in the PGSR/SAGA environment: python test_segment_text.py
import segment_text as S, extract_masks as E
from torchvision.ops import masks_to_boxes, nms
torch.manual_seed(0)
H = W = 64; FX = 64.; C = 32.
def wv(c):  # world->camera, row-vector convention (camera at c, looking along +z)
    m = torch.eye(4); m[3, :3] = -torch.tensor(c); return m
def sphere(center, r, n):
    p = F.normalize(torch.randn(n, 3), dim=1) * r; return p + torch.tensor(center)
A = sphere((-0.5, 0, 3.), .3, 6000); B = sphere((0.5, 0, 3.), .3, 6000)
bg = torch.cat([torch.rand(4000, 1) * 4 - 2, torch.rand(4000, 1) * 2 - 1, torch.full((4000, 1), 5.)], 1)
xyz = torch.cat([A, B, bg]); n = len(xyz); owner = torch.cat([torch.zeros(6000), torch.ones(6000), torch.full((4000,), 2)]).long()
cams = [wv((x, 0, 0)) for x in (-0.4, 0.0, 0.4)]
def render(m):
    u, v, z, ins = S.project(xyz, m, FX, FX, C, C, (H, W))
    depth = torch.full((H * W,), float("inf")); idmap = torch.full((H * W,), -1)
    flat = v * W + u
    depth = depth.scatter_reduce(0, flat[ins], z[ins], "amin")
    hit = ins & (z == depth[flat])
    idmap[flat[hit]] = owner[hit]
    depth = torch.where(torch.isinf(depth), torch.zeros(()), depth).reshape(H, W)
    return depth, idmap.reshape(H, W)
# 1. projection convention = Camera.get_rays: pixel (u,v) <-> ((u-C)/F, (v-C)/F, 1) * depth
u, v, z, ins = S.project(torch.tensor([[0., 0, 2], [0.5, -0.25, 2]]), wv((0, 0, 0)), FX, FX, C, C, (H, W))
assert (u.tolist(), v.tolist(), z.tolist()) == ([32, 48], [32, 24], [2., 2.]) and ins.all()
# 2. visibility: far side of a sphere is hidden, near side is seen
depth, idmap = render(cams[1]); u, v, z, ins = S.project(xyz, cams[1], FX, FX, C, C, (H, W))
vis = S.visibility(u, v, z, ins, depth, 0.05)
near = A[:, 2] < 3 - 0.1; far = A[:, 2] > 3 + 0.1
print("A near visible %.2f, A far visible %.2f" % (vis[:6000][near].float().mean(), vis[:6000][far].float().mean()))
assert vis[:6000][near].float().mean() > .8 and vis[:6000][far].float().mean() < .02
# 3. association across 3 views: two objects -> two instances, 3 masks each
masks, sets, view_ids, kinds = [], [], [], []
for i, m in enumerate(cams):
    depth, idmap = render(m); u, v, z, ins = S.project(xyz, m, FX, FX, C, C, (H, W)); vis = S.visibility(u, v, z, ins, depth, 0.05)
    for obj in (0, 1):
        mk = F.max_pool2d((idmap == obj).float()[None, None], 3, 1, 1)[0, 0] > 0   # SAM-like filled mask
        members = torch.nonzero(vis & mk[v, u]).squeeze(1)
        sets.append(members); view_ids.append(i); kinds.append(obj); masks.append(mk)
groups = S.associate(S.overlaps(sets, n), view_ids, 0.25)
print("groups", groups, "kinds", kinds)
assert sorted(map(sorted, groups)) == [[0, 2, 4], [1, 3, 5]] or sorted(map(sorted, groups)) == sorted([[0,2,4],[1,3,5]])
# 3b. a mask that covers both neighbours in view 2 must not fuse them
both = masks[4] | masks[5]; depth, idmap = render(cams[2]); u, v, z, ins = S.project(xyz, cams[2], FX, FX, C, C, (H, W)); vis = S.visibility(u, v, z, ins, depth, 0.05)
sets2 = sets[:4] + [torch.nonzero(vis & both[v, u]).squeeze(1)]
g2 = S.associate(S.overlaps(sets2, n), [0, 0, 1, 1, 2], 0.25)
print("merged-mask groups", g2)
assert all(len({[0, 0, 1, 1, 2][i] for i in g}) == len(g) for g in g2) and not any({0, 1} <= set(g) for g in g2) and not any({2, 3} <= set(g) for g in g2)
# 4. verification removes leaked candidates, keeps real ones and unverifiable ones
inside_cnt = torch.zeros(n, dtype=torch.int16); vis_cnt = torch.zeros(n, dtype=torch.int16)
for i, m in enumerate(cams):
    depth, idmap = render(m); u, v, z, ins = S.project(xyz, m, FX, FX, C, C, (H, W)); vis = S.visibility(u, v, z, ins, depth, 0.05)
    vis_cnt += vis; inside_cnt += vis & masks[2 * i][v, u]          # masks of object A only
ok = S.verified(inside_cnt, vis_cnt, 0.5)
seenA = (vis_cnt > 0)[:6000]
print("A kept %.2f, B kept %.3f, background kept %.3f, unseen kept" % (ok[:6000][seenA].float().mean(), ok[6000:12000][(vis_cnt > 0)[6000:12000]].float().mean(), ok[12000:][(vis_cnt > 0)[12000:]].float().mean()), bool(ok[vis_cnt == 0].all()))
assert ok[:6000][seenA].float().mean() > .9 and not ok[6000:12000][(vis_cnt > 0)[6000:12000]].any() and ok[vis_cnt == 0].all()
# 5. sparse overlap == dense IoU
sets3 = [torch.randperm(50)[:k] for k in (10, 20, 5)]
d = torch.zeros(3, 50, dtype=torch.bool)
for i, s in enumerate(sets3): d[i, s] = True
dense = (d[:, None] & d[None]).sum(-1).float() / (d[:, None] | d[None]).sum(-1).float()
assert torch.allclose(S.overlaps(sets3, 50), dense)
# 6. mask NMS keeps disjoint thin diagonals that box NMS throws away; keeps nested parts; drops duplicates
def diag(off):
    m = torch.zeros(100, 100, dtype=torch.bool)
    for i in range(100):
        for dj in range(-1, 2):
            if 0 <= i + off + dj < 100: m[i, i + off + dj] = True
    return m
t1, t2 = diag(-10), diag(10)
whole = torch.zeros(100, 100, dtype=torch.bool); whole[10:90, 10:90] = True
part = torch.zeros(100, 100, dtype=torch.bool); part[10:40, 10:40] = True
dup = whole.clone(); dup[10:12] = False
ms = torch.stack([t1, t2, whole, part, dup]); sc = torch.tensor([.9, .8, .99, .95, .97])
old = nms(masks_to_boxes(ms).float(), sc, 0.7).tolist(); new = E.mask_nms(ms, sc, 0.7).tolist()
print("box NMS keeps", sorted(old), "mask NMS keeps", sorted(new))
assert 1 not in old and sorted(new) == [0, 1, 2, 3]   # thin pair kept, whole+nested part kept, near-duplicate dropped

# 7. image listing: non-images ignored, name clashes refused
with tempfile.TemporaryDirectory() as d:
    for f in ("a.jpg", "b.PNG", ".DS_Store", "notes.txt"): open(os.path.join(d, f), "w").close()
    os.mkdir(os.path.join(d, "sub.jpg"))
    assert E.list_images(d) == [("a.jpg", "a"), ("b.PNG", "b")]
    open(os.path.join(d, "a.1.jpg"), "w").close(); open(os.path.join(d, "a.2.png"), "w").close()
    try: E.list_images(d); raise AssertionError
    except SystemExit as e: print("clash:", str(e)[:70])
with tempfile.TemporaryDirectory() as d:
    try: E.list_images(d); raise AssertionError
    except SystemExit as e: print("empty:", e)
# 8. get_scale.mask_scales takes masks from the CPU (they are loaded from disk) next to any depth device
import get_scale as G
depth, _ = render(cams[1]); pts = torch.stack(torch.meshgrid(torch.arange(W), torch.arange(H), indexing="xy"), -1).float()
pts = torch.cat([(pts - C) / FX, torch.ones(H, W, 1)], -1) * depth[..., None]
scales = G.mask_scales(pts, depth, torch.stack(masks[:2]))
assert scales.shape == (2,) and (scales > 0).all()
print("ALL GEOMETRY TESTS OK")
