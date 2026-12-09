import csv
import random
import shutil
from pathlib import Path

ROOT = Path("results/dev_per_arm_validation")
OUT = Path("results/dev_second_annotator")

SEED = 42
rng = random.Random(SEED)

quotas = {
    "baseline": {
        "short_to_short": 3,
        "short_to_long": 3,
        "long_to_short": 2,
        "long_to_long": 2
    },
    "b_m30_b014": {
        "short_to_short": 2,
        "short_to_long": 3,
        "long_to_short": 3,
        "long_to_long": 2
    },
    "dev_b_v1_hands": {
        "short_to_short": 3,
        "short_to_long": 2,
        "long_to_short": 3,
        "long_to_long": 2
    }
}

if OUT.exists():
    raise FileExistsError(f"Already exists: {OUT}")

with (ROOT / "private/answer_key.csv").open() as f:
    rows = list(csv.DictReader(f))

selected = []

for method, categories in quotas.items():
    for category, n in categories.items():
        candidates = [
            r for r in rows
            if r["method"] == method
            and r["category"] == category
        ]

        if len(candidates) < n:
            raise ValueError(
                f"Insufficient cases: {method}, {category}"
            )

        selected.extend(rng.sample(candidates, n))

rng.shuffle(selected)

assert len(selected) == 30

packet = OUT / "packet"
images = packet / "images"
private = OUT / "private"

images.mkdir(parents=True)
private.mkdir(mode=0o700)

ratings = []
key = []

for i, row in enumerate(selected, start=1):
    old_id = row["anonymous_id"]
    new_id = f"image_{i:03d}"

    shutil.copyfile(
        ROOT / "packet/images" / f"{old_id}.png",
        images / f"{new_id}.png"
    )

    ratings.append({
        "anonymous_id": new_id,
        "human_left": "",
        "human_right": "",
        "notes": ""
    })

    key.append({
        "anonymous_id": new_id,
        "original_anonymous_id": old_id,
        "case_id": row["case_id"],
        "method": row["method"],
        "person_id": row["person_id"],
        "category": row["category"],
        "target_sleeve": row["target_sleeve"]
    })


def write_csv(path, data):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(data[0])
        )
        writer.writeheader()
        writer.writerows(data)


write_csv(packet / "ratings.csv", ratings)
write_csv(private / "answer_key.csv", key)

(private / "answer_key.csv").chmod(0o600)

html = (ROOT / "packet/annotate.html").read_text()

assert "const total = 120;" in html

html = html.replace(
    "const total = 120;",
    "const total = 30;"
)

html = html.replace(
    "catvton-per-arm-dev-v1",
    "catvton-per-arm-second-annotator"
)

html = html.replace(
    "human_per_arm_ratings.csv",
    "second_annotator_ratings.csv"
)

(packet / "annotate.html").write_text(html)

print("Selected images:", len(selected))
print("Annotation packet:", packet)
print("Private answer key:", private)

print("\nSampling distribution:")

for method, categories in quotas.items():
    for category, n in categories.items():
        print(method, category, n)
