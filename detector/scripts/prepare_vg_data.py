import argparse
import json
import sys
from pathlib import Path

DETECTOR_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = DETECTOR_ROOT.parent
if str(DETECTOR_ROOT) not in sys.path:
    sys.path.insert(0, str(DETECTOR_ROOT))

from faster_rcnn.data import prepare_visual_genome
from faster_rcnn.utils import load_config, resolve_existing_file, resolve_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Visual Genome dataset for Faster R-CNN")
    parser.add_argument("--config", default="detector/configs/vg_pretrain_kaggle.yaml")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--image-dir", action="append", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--max-objects", type=int, default=None)
    parser.add_argument("--max-attributes", type=int, default=None)
    parser.add_argument("--no-require-image", action="store_true")
    args = parser.parse_args()

    cfg_path = resolve_existing_file(args.config, [REPO_ROOT, DETECTOR_ROOT])
    cfg = load_config(cfg_path)
    data_cfg = cfg.get("data", {})

    data_root = resolve_path(args.data_root or data_cfg["data_root"], REPO_ROOT)
    raw_image_dirs = args.image_dir or data_cfg.get("image_dirs") or [data_root]
    image_dirs = [resolve_path(d, REPO_ROOT) for d in raw_image_dirs]
    out_dir = resolve_path(args.out or data_cfg["processed_dir"], REPO_ROOT)
    max_objects = args.max_objects if args.max_objects is not None else int(data_cfg.get("max_objects", 1600))
    max_attributes = (
        args.max_attributes
        if args.max_attributes is not None
        else int(data_cfg.get("max_attributes", 400))
    )
    require_image = (
        False if args.no_require_image else bool(data_cfg.get("require_existing_image", True))
    )

    stats = prepare_visual_genome(
        data_root=data_root,
        out_dir=out_dir,
        image_dirs=image_dirs,
        objects_file=data_cfg.get("objects_file", "objects.json"),
        attributes_file=data_cfg.get("attributes_file", "attributes.json"),
        image_data_file=data_cfg.get("image_data_file", "image_data.json"),
        object_alias_file=data_cfg.get("object_alias_file"),
        attribute_alias_file=data_cfg.get("attribute_alias_file"),
        max_objects=max_objects,
        max_attributes=max_attributes,
        min_object_freq=int(data_cfg.get("min_object_freq", 1)),
        min_attribute_freq=int(data_cfg.get("min_attribute_freq", 1)),
        min_box_size=float(data_cfg.get("min_box_size", 1.0)),
        train_ratio=float(data_cfg.get("train_ratio", 0.90)),
        val_ratio=float(data_cfg.get("val_ratio", 0.05)),
        require_existing_image=require_image,
        seed=int(cfg.get("seed", 42)),
    )
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
