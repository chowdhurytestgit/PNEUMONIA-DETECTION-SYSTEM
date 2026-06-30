import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ROOT = os.path.join(BASE_DIR, "dataset")

print("=" * 50)

for split in ["train", "valid", "test"]:

    print(f"\n{split.upper()}")

    total = 0

    split_path = os.path.join(ROOT, split)

    for cls in sorted(os.listdir(split_path)):

        count = len(

            os.listdir(

                os.path.join(split_path, cls)

            )

        )

        total += count

        print(f"{cls:<12} : {count}")

    print(f"Total Images : {total}")

print("\n" + "=" * 50)