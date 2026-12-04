
import glob, json, os, random
import pandas as pd


def find_file(name, root="/kaggle/input"):
    p = glob.glob(f"{root}/**/{name}", recursive=True)
    assert p, f"Khong thay {name}"
    return p[0]


def build_image_map(root="/kaggle/input"):
    """image_id -> duong dan anh (quet VG_100K va VG_100K_2)."""
    m = {}
    for p in glob.glob(f"{root}/**/VG_100K*/*.jpg", recursive=True):
        m[int(os.path.splitext(os.path.basename(p))[0])] = p
    return m


def load_image_data():
    with open(find_file("image_data.json")) as f:
        return pd.DataFrame(json.load(f))


def _name(d):
    # ban VG khac nhau: 'name' hoac 'names'
    if "name" in d and d["name"]:
        return d["name"]
    n = d.get("names") or [""]
    return n[0]


def load_objects():
    with open(find_file("objects.json")) as f:
        data = json.load(f)
    rows = []
    for im in data:
        for o in im["objects"]:
            rows.append((im["image_id"], o["object_id"], _name(o),
                         o["x"], o["y"], o["x"] + o["w"], o["y"] + o["h"]))
    del data
    return pd.DataFrame(rows, columns=["image_id", "obj_id", "name",
                                       "x1", "y1", "x2", "y2"])


def load_relationships():
    with open(find_file("relationships.json")) as f:
        data = json.load(f)
    rows = []
    for im in data:
        for r in im["relationships"]:
            s, o = r["subject"], r["object"]
            rows.append((im["image_id"], r["relationship_id"], r["predicate"],
                         s["object_id"], _name(s), o["object_id"], _name(o),
                         s["x"], s["y"], s["x"] + s["w"], s["y"] + s["h"],
                         o["x"], o["y"], o["x"] + o["w"], o["y"] + o["h"]))
    del data
    cols = ["image_id", "rel_id", "predicate", "subj_id", "subj_name",
            "obj_id", "obj_name", "sx1", "sy1", "sx2", "sy2",
            "ox1", "oy1", "ox2", "oy2"]
    return pd.DataFrame(rows, columns=cols)


def check_id_match(objs, rels):
    """Ti le quan he co subj_id/obj_id nam trong objects.json cua cung anh."""
    keys = set(zip(objs.image_id, objs.obj_id))
    s_ok = pd.Series([(i, j) in keys for i, j in zip(rels.image_id, rels.subj_id)])
    o_ok = pd.Series([(i, j) in keys for i, j in zip(rels.image_id, rels.obj_id)])
    return {"subj_match": float(s_ok.mean()), "obj_match": float(o_ok.mean()),
            "both_match": float((s_ok & o_ok).mean())}


def basic_stats(imgs, objs, rels):
    w = imgs.set_index("image_id")
    o = objs.join(w[["width", "height"]], on="image_id")
    bad = (o.x2 <= o.x1) | (o.y2 <= o.y1)
    out = (o.x1 < 0) | (o.y1 < 0) | (o.x2 > o.width) | (o.y2 > o.height)
    n_img = imgs.image_id.nunique()
    return {
        "so_anh": int(n_img),
        "so_object": int(len(objs)),
        "so_quan_he": int(len(rels)),
        "object_moi_anh": round(len(objs) / n_img, 2),
        "quan_he_moi_anh": round(len(rels) / n_img, 2),
        "box_w_h_khong_duong": int(bad.sum()),
        "box_ngoai_anh": int(out.sum()),
    }


def draw_samples(rels, img_map, n=20, seed=0, out_dir="/kaggle/working/samples"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    os.makedirs(out_dir, exist_ok=True)
    ids = [i for i in rels.image_id.unique() if i in img_map]
    random.Random(seed).shuffle(ids)
    for k, iid in enumerate(ids[:n]):
        g = rels[rels.image_id == iid].head(6)
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.imshow(Image.open(img_map[iid]).convert("RGB"))
        txt = []
        for _, r in g.iterrows():
            for (x1, y1, x2, y2, c) in [(r.sx1, r.sy1, r.sx2, r.sy2, "lime"),
                                        (r.ox1, r.oy1, r.ox2, r.oy2, "red")]:
                ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1,
                                           fill=False, ec=c, lw=2))
            txt.append(f"{r.subj_name} -- {r.predicate} --> {r.obj_name}")
        ax.set_title(f"image_id={iid}\n" + "\n".join(txt), fontsize=8, loc="left")
        ax.axis("off")
        fig.savefig(f"{out_dir}/{k:02d}_{iid}.png", dpi=80, bbox_inches="tight")
        plt.close(fig)
    return out_dir