import os
import torch
import datasets
from torch.utils.data import DataLoader
from torchvision import transforms
from PIL import Image

def load_ffhq_arrow(data_path, img_size, batch_size, num_workers):
    # Charge un seul fichier .arrow directement
    arrow_file = os.path.join(data_path, "data-00000-of-00016.arrow")
    ds = datasets.Dataset.from_file(arrow_file)

    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])

    def preprocess(example):
        img = example["image"]
        if isinstance(img, dict):          # format HuggingFace image encodé
            img = Image.open(img["path"]).convert("RGB")
        elif not isinstance(img, Image.Image):
            img = Image.fromarray(img).convert("RGB")
        else:
            img = img.convert("RGB")
        return {"pixel_values": transform(img)}

    ds = ds.map(preprocess, remove_columns=ds.column_names)
    ds.set_format(type="torch", columns=["pixel_values"])

    loader = DataLoader(ds, batch_size=batch_size,
                        shuffle=True, num_workers=num_workers,
                        drop_last=True)
    return loader, len(ds)