from datasets import load_dataset               
from PIL import Image
from io import BytesIO                          
import os       

os.makedirs("images/train/chartqa",
exist_ok=True)

ds = load_dataset("ahmed-masry/ChartQA",
split="train")

for i, sample in enumerate(ds):
    if i >= 100:
        break
    img_data = sample["image"]
    if isinstance(img_data, bytes):
        img = Image.open(BytesIO(img_data)).convert("RGB")
    else:
        img = img_data.convert("RGB")

    img.save(f"images/train/chartqa/{i:04d}.png")
    print(f"Saved {i+1}/100", end="\r")

print("\nDone!")