"""Image data with an explicit split column."""
import csv

from torchvision import transforms


def preprocess(size, train=False):
    ops = [transforms.Resize((size, size))]
    if train:
        ops.append(transforms.RandomHorizontalFlip())
    return transforms.Compose([*ops, transforms.ToTensor(), transforms.Normalize([0.5]*3, [0.5]*3)])


class LabelledImages:
    """Read both file_name and filename CSV variants used by the preprocessing scripts."""
    def __init__(self, root, transform, splits=("test", "validation", "val")):
        with (root / "labels.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.classes = sorted({int(row["label"]) for row in rows})
        if self.classes != list(range(len(self.classes))):
            raise ValueError("Expected zero-based contiguous labels")
        available = {row["split"] for row in rows}
        split = next((name for name in splits if name in available), None)
        if split is None:
            raise ValueError(f"Expected one of {splits} in labels.csv")
        self.items = [(root / "images" / (r.get("file_name") or r["filename"]), int(r["label"]))
                      for r in rows if r["split"] == split]
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        from PIL import Image
        path, label = self.items[index]
        with Image.open(path) as image:
            return self.transform(image.convert("RGB")), label
