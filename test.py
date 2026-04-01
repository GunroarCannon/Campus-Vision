import huggingface_hub
print(huggingface_hub   )

from imgbeddings import imgbeddings
print("pt 2")

from PIL import Image
import numpy as np

# 1. Initialize the "Bicycle" (The tiny model)
ibed = imgbeddings()

def get_fingerprint(path):
    img = Image.open(path)
    return ibed.to_embeddings(img)

# 2. Get fingerprints for your 5 White House pics
paths = ["wh1.jpg", "wh2.jpg", "wh3.jpg", "wh4.jpg", "wh5.jpg"]
embeddings = [get_fingerprint(p) for p in paths]

# 3. Average them into one "Master Fingerprint"
master_fingerprint = np.mean(embeddings, axis=0)

# 4. Check the test image
test_fingerprint = get_fingerprint("wh_test.jpg")

# 5. Calculate Similarity (The Math)
# We flatten them to make sure they are 1D arrays for the math
dist = np.linalg.norm(master_fingerprint - test_fingerprint)
print(f"Distance Score: {dist:.4f} (Lower is better!)")