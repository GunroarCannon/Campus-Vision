import torch
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
from PIL.ExifTags import TAGS, GPSTAGS
import numpy as np
import json
import os
from pathlib import Path

from math import radians, cos, sin, asin, sqrt

def is_user_near(user_coords, building_center, tolerance_meters=50):
    """
    Returns True if user is within X meters of the building center.
    """
    if not building_center: return True # Fallback if no GPS data exists

    # Earth radius in kilometers
    R = 6371.0

    lat1, lon1 = map(radians, user_coords)
    lat2, lon2 = map(radians, building_center)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    # Haversine formula
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    c = 2 * asin(sqrt(a))
    distance_meters = (R * c) * 1000

    return distance_meters <= tolerance_meters

def get_gps_details(image_path):
    image = Image.open(image_path)
    exif_data = image._getexif()

    if not exif_data:
        return None

    gps_info = {}
    for tag, value in exif_data.items():
        decoded = TAGS.get(tag, tag)
        if decoded == "GPSInfo":
            for t in value:
                sub_tag = GPSTAGS.get(t, t)
                gps_info[sub_tag] = value[t]

    if not gps_info:
        return None

    # Helper to convert DMS (Degrees, Minutes, Seconds) to Decimal
    def convert_to_degrees(value):
        d = float(value[0])
        m = float(value[1]) / 60.0
        s = float(value[2]) / 3600.0
        return d + m + s

    print (gps_info)
    if 'GPSLatitude' not in gps_info or 'GPSLongitude' not in gps_info:
        print(f"Skipping {image_path}: No GPS data found.")
        return None  # Or handle as needed???

    lat = convert_to_degrees(gps_info['GPSLatitude'])
    if gps_info['GPSLatitudeRef'] != 'N': lat = -lat

    lon = convert_to_degrees(gps_info['GPSLongitude'])
    if gps_info['GPSLongitudeRef'] != 'E': lon = -lon

    return lat, lon

# Example Usage:
coords = get_gps_details("photos/sict_test (3).jpg")
print("GPS Test.")
if coords:
    print(f"Latitude: {coords[0]}, Longitude: {coords[1]}")
    print(f"Google Maps Link: https://www.google.com/maps?q={coords[0]},{coords[1]}")
else:
    print("No GPS data found in this photo.")

class CampusVision:
    def __init__(self, model_name: str = "openai/clip-vit-base-patch32", confidence_threshold: float = 0.25, gallery_path = None):
        self.model_name = model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.confidence_threshold = confidence_threshold

        print(f"Loading model on {self.device}...")
        self.model = CLIPModel.from_pretrained(model_name).to(self.device)
        self.model.eval()  # Disables dropout — more consistent embeddings
        self.processor = CLIPProcessor.from_pretrained(model_name)

        # Now stores multiple reference vectors per building, not just one master
        # Format: {"Building Name": [[vec1], [vec2], ...]}
        self.gallery: dict[str, list] = {}

        # Automatic Loading Logic
        if gallery_path:
            if os.path.exists(gallery_path):
                self.load_gallery(gallery_path)
            else:
                print(f"Notice: Gallery path '{gallery_path}' provided but file not found. Starting fresh.")


    def get_multi_scale_embeddings(self, image):
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")

        w, h = image.size

        crops = [
            image,  # full
            image.crop((int(w*0.25), int(h*0.25), int(w*0.75), int(h*0.75))),
            image.crop((0, 0, w//2, h//2)),  # TL
            image.crop((w//2, 0, w, h//2)),  # TR
            image.crop((0, h//2, w//2, h)),  # BL
            image.crop((w//2, h//2, w, h)),  # BR
        ]

        embs = [self.get_embedding(c) for c in crops]



        print(f"Generated {len(embs)} multi-scale embeddings for {image.size}")


        return [self.get_embedding(c) for c in crops]

    def get_embedding(self, image: str | Image.Image) -> np.ndarray:
        """Accept either a file path or a PIL image directly."""
        if isinstance(image, (str, Path)):
            if not os.path.exists(image):
                raise FileNotFoundError(f"Image not found: {image}")
            image = Image.open(image).convert("RGB")
        elif isinstance(image, Image.Image):
            image = image.convert("RGB")
        else:
            raise TypeError(f"Expected path or PIL Image, got {type(image)}")

        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            features = self.model.get_image_features(**inputs)

        # Handle the case where get_image_features returns a model output object
        if hasattr(features, "pooler_output"):
            features = features.pooler_output
        elif hasattr(features, "last_hidden_state"):
            features = features.last_hidden_state[:, 0, :]

        # L2-normalise so cosine similarity = dot product (faster identify loop)
        vec = features.cpu().numpy().flatten()
        return vec / (np.linalg.norm(vec) + 1e-10)

    def enroll_building(self, name: str, image_paths: list[str], keep_all: bool = True):
        """
        Enroll a building from multiple photos.

        keep_all=False (default): stores one averaged master vector (fast identify).
        keep_all=True: stores every individual vector (slower but more robust identify).
        """
        if not image_paths:
            raise ValueError("Must provide at least one image path.")

        vectors = []
        coords_list = []
        for path in image_paths:
            try:
                vectors.append(self.get_embedding(path))
                print("Got embeddings now trying ti get GPS Data")
                gps = get_gps_details(path) # Using the function from our previous chat
                if gps:
                  coords_list.append(gps)
            except (FileNotFoundError, OSError) as e:
                print(f"  Warning: skipping {path} — {e}")


        if not vectors:
            raise RuntimeError(f"No valid images found for '{name}'.")

        # Calculate the "Building Center" (Simple Arithmetic Mean)
        # Note: Apparently for small campus areas like FUTO, a simple mean is perfectly accurate.
        if coords_list:
            avg_lat = np.mean([c[0] for c in coords_list])
            avg_lon = np.mean([c[1] for c in coords_list])
            center = [float(avg_lat), float(avg_lon)]
        else:
            center = None

        if keep_all:
            # This helps for photo's in different angles.
            # Slower and larger but more robust.
            vectors_to_use = [v.tolist() for v in vectors]
        else:
            master = np.mean(vectors, axis=0)
            master = master / (np.linalg.norm(master) + 1e-10)  # re-normalise after averaging
            vectors_to_use = [master.tolist()]

        self.gallery[name] = {
            "vectors": vectors_to_use,
            "locations": coords_list,
            "center": center,
            "name": name
        }

        print(f"Enrolled '{name}' using {len(vectors)} image(s).")
        return self  # allows chaining: cv.enroll(...).enroll(...)
    
    def smart_identify(self, image):
        results = self.identify(image)
        all_scores = results['all_scores']
        
        # Get top two contenders
        top_names = list(all_scores.keys())
        score1 = all_scores[top_names[0]]
        score2 = all_scores[top_names[1]]
        
        # Check for "Ambiguity"
        margin = score1 - score2
        if margin < 0.09:  # They are too close!
            return {
                "status": "ambiguous",
                "choices": [top_names[0], top_names[1]],
                "message": "It looks like both of these. Can you get a clearer angle?"
            }
        
        return results

    def identify_with_gps(self, image_path):
        test_coords = get_gps_details(image_path)
        results = self.identify(image_path) # Get CLIP scores
        
        if test_coords:
            filtered_ranked = []
            for name, score in results['all_scores'].items():
                building_center = self.gallery[name]['center']
                # Only keep/boost buildings within 100 meters
                if building_center and is_user_near(test_coords, building_center, tolerance_meters=100):
                    filtered_ranked.append((name, score))
            
            if filtered_ranked:
                # Sort by score again within the filtered list
                filtered_ranked.sort(key=lambda x: x[1], reverse=True)
                print(f"GPS-Filtered Best Match: {filtered_ranked[0][0]}")
                return filtered_ranked[0]
                
        return results['match']

    def identify(self, image: str | Image.Image) -> dict:
        """
        Compare a query image against the gallery.

        Returns a dict with full ranked results, not just the top match.
        """
        if not self.gallery:
            raise RuntimeError("Gallery is empty — enroll some buildings first.")

        test_vec = self.get_embedding(image)
        scores = {}
        embs = self.get_multi_scale_embeddings(image)

        for i in range(len(embs)):
            for j in range(i+1, len(embs)):
                sim = np.dot(embs[i], embs[j])
                print(f"Crop {i} vs {j}: {sim:.4f}")

        for name, data in self.gallery.items():
            vectors = data["vectors"]
            #test_vec
            # Average similarity across all stored vectors for this building
            sims = [np.dot(embs, np.array(v)) for v in vectors]
            scores[name] = float(np.max(sims))

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        best_name, best_score = ranked[0]

        print(f"        Ranked Results: scores = {', '.join([f'{n}: {s:.4f}' for n, s in ranked])}  ")
        # from best_name location stuff can be gotten later.
        print(f"Best Match: {best_name} ({best_score:.4f})")

        return {
            "match": best_name if best_score >= self.confidence_threshold else None,
            "score": round(best_score, 4),
            "confident": best_score >= self.confidence_threshold,
            "all_scores": {name: round(score, 4) for name, score in ranked},
        }

    def save_gallery(self, path: str = "campus_gallery.json"):
        """Save gallery to disk."""
        with open(path, "w") as f:
            json.dump(self.gallery, f, indent=2)
        print(f"Gallery saved to {path} ({len(self.gallery)} buildings).")

    def load_gallery(self, path: str = "campus_gallery.json"):
        """Load a previously saved gallery — no need to re-enroll."""
        if not os.path.exists(path):
            raise FileNotFoundError(f"No gallery found at {path}")
        with open(path) as f:
            self.gallery = json.load(f)
        print(f"Loaded gallery from {path} ({len(self.gallery)} buildings).")
        return self

    def remove_building(self, name: str):
        """Remove a building from the gallery."""
        if name not in self.gallery:
            raise KeyError(f"'{name}' not found in gallery.")
        del self.gallery[name]
        print(f"Removed '{name}' from gallery.")

    def __repr__(self):
        return f"CampusVision(model={self.model_name}, device={self.device}, buildings={list(self.gallery.keys())})"

