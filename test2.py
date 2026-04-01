import os
from campus_vision import CampusVision

# 1. Initialize with your existing gallery if it exists
# This ensures you ADD to your FUTO database instead of overwriting it
gallery_file = "campus_gallery.json"
cv = CampusVision(gallery_path=gallery_file)

# 2. Define your target folder and building name

training_folders = [
    'Architecture_auditorium',
    'Architecture_classrooms',
    'CSC_department',
    'ENS_building',
    'IFT_department',
    'SICT_Faculty_building',
    'Software_department_lab'
]

folder_path = "photos/SICT_Faculty_building"  # Change this to your folder name
building_label = "SICT_Faculty_building"

for building_label in []:#training_folders:
    folder_path = f"photos/{building_label}"
    # 3. Filter for image files only (jpg, jpeg, png)
    valid_extensions = ('.jpg', '.jpeg', '.png')
    image_files = [
        os.path.join(folder_path, f)
        for f in os.listdir(folder_path)
        if f.lower().endswith(valid_extensions)
    ]

    # 4. Run the Enrollment
    if image_files:
        print(f"Found {len(image_files)} images in '{folder_path}'. Starting enrollment...")

        # Using keep_all=False to keep the JSON small,
        # but you can toggle to True if the building looks very different from different sides.
        cv.enroll_building(name=building_label, image_paths=image_files, keep_all=False)

        # 5. Save the updated gallery back to disk
        cv.save_gallery(gallery_file)
        print(f"Update complete! {building_label} is now in your database.")
    else:
        print(f"No valid images found in {folder_path}. Please check the path.")


# --- STEP: DATABASE AUDIT ---
print("--- Current Registered FUTO Buildings ---")
for building_name in cv.gallery.keys():
    num_vectors = len(cv.gallery[building_name])
    print(f"📍 {building_name} ({num_vectors} vector(s) stored)")

# This confirms your JSON file is actually on the disk
if os.path.exists("campus_gallery.json"):
    size = os.path.getsize("campus_gallery.json") / 1024
    print(f"\n📂 Database File: campus_gallery.json ({size:.2f} KB)")


for x in range(1, 5):
    cv.smart_identify(f"photos/new.jpeg")