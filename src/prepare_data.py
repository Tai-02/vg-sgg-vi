
import argparse
import json
import random
from collections import Counter
from pathlib import Path

from tqdm import tqdm

from .utils import (
    read_json_or_zip,
    find_file,
    save_json,
    normalize_label,
    seed_everything,
)


def get_label(obj):
    names = obj.get("names", [])

    if isinstance(names, str):
        names = [names]

    if isinstance(names, list):
        for name in names:
            label = normalize_label(name)

            if label:
                return label

    name = obj.get("name")

    if isinstance(name, list):
        name = name[0] if name else None

    return normalize_label(name)


def get_bbox(obj):
    try:
        x = float(obj["x"])
        y = float(obj["y"])
        w = float(obj["w"])
        h = float(obj["h"])
    except (KeyError, TypeError, ValueError):
        return None

    if x < 0 or y < 0 or w <= 0 or h <= 0:
        return None

    return [x, y, w, h]


def build_object_map(objects):
    object_map = {}

    for image in objects:
        image_id = int(image["image_id"])
        image_objects = {}

        for obj in image.get("objects", []):
            object_id = obj.get("object_id")

            if object_id is None:
                continue

            object_map_entry = dict(obj)
            image_objects[int(object_id)] = object_map_entry

        object_map[image_id] = image_objects

    return object_map


def resolve_object(annotation, object_lookup):
    object_id = annotation.get("object_id")

    if object_id is None:
        return None

    object_id = int(object_id)
    obj = object_lookup.get(object_id, annotation)

    label = get_label(obj)
    bbox = get_bbox(obj)

    if not label or bbox is None:
        return None

    return {
        "object_id": object_id,
        "name": label,
        "bbox": bbox,
    }


def parse_relationships(relationships, object_map):
    rows = []

    for image in tqdm(
        relationships,
        desc="Parse relationships",
    ):
        image_id = int(image["image_id"])
        object_lookup = object_map.get(image_id, {})

        for relation in image.get("relationships", []):
            subject_annotation = relation.get("subject", {})
            object_annotation = relation.get("object", {})

            subject = resolve_object(
                subject_annotation,
                object_lookup,
            )

            obj = resolve_object(
                object_annotation,
                object_lookup,
            )

            if subject is None or obj is None:
                continue

            if subject["object_id"] == obj["object_id"]:
                continue

            predicate = normalize_label(
                relation.get("predicate")
            )

            if not predicate:
                continue

            rows.append({
                "image_id": image_id,
                "subject_id": subject["object_id"],
                "object_id": obj["object_id"],
                "subject": subject["name"],
                "object": obj["name"],
                "predicate": predicate,
                "sb": subject["bbox"],
                "ob": obj["bbox"],
            })

    return rows


def create_splits(image_ids, seed):
    image_ids = list(image_ids)

    rng = random.Random(seed)
    rng.shuffle(image_ids)

    total = len(image_ids)
    train_end = int(total * 0.8)
    val_end = train_end + int(total * 0.1)

    return {
        "train": set(image_ids[:train_end]),
        "val": set(image_ids[train_end:val_end]),
        "test": set(image_ids[val_end:]),
    }


def build_vocabulary(
    train_rows,
    min_object_freq,
    min_predicate_freq,
    max_objects,
    max_predicates,
):
    object_counts = Counter()
    predicate_counts = Counter()

    for row in train_rows:
        object_counts[row["subject"]] += 1
        object_counts[row["object"]] += 1
        predicate_counts[row["predicate"]] += 1

    object_labels = [
        label
        for label, count in object_counts.most_common()
        if count >= min_object_freq
    ]

    predicate_labels = [
        label
        for label, count in predicate_counts.most_common()
        if count >= min_predicate_freq
    ]

    if max_objects > 0:
        object_labels = object_labels[:max_objects]

    if max_predicates > 0:
        predicate_labels = predicate_labels[:max_predicates]

    object_to_id = {
        label: index
        for index, label in enumerate(object_labels, start=1)
    }

    predicate_to_id = {
        label: index
        for index, label in enumerate(predicate_labels, start=1)
    }

    return (
        object_to_id,
        predicate_to_id,
        object_counts,
        predicate_counts,
    )


def encode_relationships(
    rows,
    object_to_id,
    predicate_to_id,
):
    encoded = []

    for row in rows:
        subject_class_id = object_to_id.get(
            row["subject"],
            0,
        )

        object_class_id = object_to_id.get(
            row["object"],
            0,
        )

        predicate_id = predicate_to_id.get(
            row["predicate"],
            0,
        )

        if (
            subject_class_id == 0
            or object_class_id == 0
            or predicate_id == 0
        ):
            continue

        encoded_row = dict(row)

        encoded_row["subject_class_id"] = subject_class_id
        encoded_row["object_class_id"] = object_class_id
        encoded_row["predicate_id"] = predicate_id

        encoded.append(encoded_row)

    return encoded


def write_relationship_files(rows, splits, output_dir):
    rows_by_image = {}

    for row in rows:
        image_id = row["image_id"]
        rows_by_image.setdefault(image_id, []).append(row)

    for split_name, image_ids in splits.items():
        output_path = output_dir / f"{split_name}.jsonl"

        with output_path.open("w", encoding="utf-8") as file:
            for image_id in sorted(image_ids):
                for row in rows_by_image.get(image_id, []):
                    file.write(
                        json.dumps(
                            row,
                            ensure_ascii=False,
                        ) + "\n"
                    )


def write_object_files(
    object_map,
    splits,
    object_to_id,
    output_dir,
):
    for split_name, image_ids in splits.items():
        output_path = output_dir / f"objects_{split_name}.jsonl"

        with output_path.open("w", encoding="utf-8") as file:
            for image_id in sorted(image_ids):
                clean_objects = []

                for object_id, obj in object_map.get(
                    image_id,
                    {},
                ).items():
                    label = get_label(obj)
                    bbox = get_bbox(obj)

                    if not label or bbox is None:
                        continue

                    clean_objects.append({
                        "object_id": object_id,
                        "class_id": object_to_id.get(label, 0),
                        "name": label,
                        "bbox": bbox,
                    })

                file.write(
                    json.dumps(
                        {
                            "image_id": image_id,
                            "objects": clean_objects,
                        },
                        ensure_ascii=False,
                    ) + "\n"
                )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data-root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--objects-file", default="objects.json")
    parser.add_argument(
        "--relationships-file",
        default="relationships.json",
    )
    parser.add_argument("--max-objects", type=int, default=0)
    parser.add_argument("--max-predicates", type=int, default=0)
    parser.add_argument("--min-object-freq", type=int, default=1)
    parser.add_argument("--min-predicate-freq", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    seed_everything(args.seed)

    root = Path(args.data_root)
    output_dir = Path(args.out)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    objects = read_json_or_zip(
        find_file(root, args.objects_file)
    )

    relationships = read_json_or_zip(
        find_file(root, args.relationships_file)
    )

    object_map = build_object_map(objects)

    rows = parse_relationships(
        relationships,
        object_map,
    )

    image_ids = set(object_map.keys())

    image_ids.update(
        int(image["image_id"])
        for image in relationships
    )

    splits = create_splits(
        image_ids,
        args.seed,
    )

    train_rows = [
        row
        for row in rows
        if row["image_id"] in splits["train"]
    ]

    (
        object_to_id,
        predicate_to_id,
        object_counts,
        predicate_counts,
    ) = build_vocabulary(
        train_rows,
        args.min_object_freq,
        args.min_predicate_freq,
        args.max_objects,
        args.max_predicates,
    )

    encoded_rows = encode_relationships(
        rows,
        object_to_id,
        predicate_to_id,
    )

    save_json(
        {
            "objects": {
                "<unk>": 0,
                **object_to_id,
            },
            "predicates": {
                "<unk>": 0,
                **predicate_to_id,
            },
            "object_counts": dict(object_counts),
            "predicate_counts": dict(predicate_counts),
        },
        output_dir / "vocab.json",
    )

    write_relationship_files(
        encoded_rows,
        splits,
        output_dir,
    )

    write_object_files(
        object_map,
        splits,
        object_to_id,
        output_dir,
    )

    stats = {
        "images": {
            name: len(image_ids)
            for name, image_ids in splits.items()
        },
        "relation_rows": len(encoded_rows),
        "object_classes": len(object_to_id),
        "predicate_classes": len(predicate_to_id),
    }

    save_json(
        stats,
        output_dir / "stats.json",
    )

    for split_name, image_ids in splits.items():
        relation_count = sum(
            1
            for row in encoded_rows
            if row["image_id"] in image_ids
        )

        object_count = sum(
            len(object_map.get(image_id, {}))
            for image_id in image_ids
        )

        print(
            f"{split_name}: "
            f"{len(image_ids)} images, "
            f"{relation_count} relations, "
            f"{object_count} annotated objects"
        )

    print(f"Total images: {sum(len(v) for v in splits.values())}")
    print(f"Total relations: {len(encoded_rows)}")
    print(f"Object classes: {len(object_to_id)}")
    print(f"Predicate classes: {len(predicate_to_id)}")


if __name__ == "__main__":
    main()
