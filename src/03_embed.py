"""Image embeddings with three pretrained models (no training). Runs on Kaggle with a GPU.

  siglip  google/siglip-base-patch16-224   768-d
  clip    openai/clip-vit-base-patch16     512-d
  dinov2  facebook/dinov2-base             768-d (CLS token)

Input : /kaggle/working/artemis2 (output of 01_download.py)
Output: /kaggle/working/embeddings/emb_<model>.npy (L2-normalized, float32), ids.csv
        (row i of every array = row i of ids.csv), then zips for download.
Locally these live in data/processed/embeddings/.
"""
import numpy as np, pandas as pd, torch
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModel, AutoImageProcessor

OUT_DIR = Path("/kaggle/working/artemis2")
EMB_DIR = Path("/kaggle/working/embeddings")
EMB_DIR.mkdir(exist_ok=True)
MODELS = {
    "siglip": "google/siglip-base-patch16-224",
    "clip":   "openai/clip-vit-base-patch16",
    "dinov2": "facebook/dinov2-base",
}
BATCH = 64
dev = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", dev)

man = pd.read_csv(OUT_DIR / "manifest.csv")
man = man[man["thumb"].map(lambda p: isinstance(p, str) and (OUT_DIR / p).exists())].reset_index(drop=True)
man.to_csv(EMB_DIR / "ids.csv", index=False)
paths = [OUT_DIR / p for p in man["thumb"]]
print(len(paths), "images")

class Thumbs(Dataset):
    def __len__(self): return len(paths)
    def __getitem__(self, i): return Image.open(paths[i]).convert("RGB")

loader = DataLoader(Thumbs(), batch_size=BATCH, num_workers=2, collate_fn=lambda b: b)

def image_features(model, name, px):
    if name == "dinov2":
        return model(pixel_values=px).pooler_output
    out = model.get_image_features(pixel_values=px)
    return out if torch.is_tensor(out) else out.pooler_output

for name, hf_id in MODELS.items():
    proc = AutoImageProcessor.from_pretrained(hf_id)
    model = AutoModel.from_pretrained(hf_id, torch_dtype=torch.float16).to(dev).eval()
    feats = []
    with torch.inference_mode():
        for batch in loader:
            px = proc(images=batch, return_tensors="pt")["pixel_values"].to(dev, torch.float16)
            f = image_features(model, name, px).float()
            feats.append(torch.nn.functional.normalize(f, dim=-1).cpu().numpy())
    emb = np.concatenate(feats).astype(np.float32)
    np.save(EMB_DIR / f"emb_{name}.npy", emb)
    print(name, emb.shape, "saved")
    del model; torch.cuda.empty_cache()
print("All embeddings done.")

# zips for download (unzip: thumbs/labels -> data/raw, embeddings -> data/processed/embeddings)
import shutil
shutil.make_archive("/kaggle/working/artemis2_embeddings", "zip", EMB_DIR)
shutil.make_archive("/kaggle/working/artemis2_thumbs_labels", "zip", OUT_DIR)
