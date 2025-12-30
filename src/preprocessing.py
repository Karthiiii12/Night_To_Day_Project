import cv2
import os
import numpy as np

# --- CONFIGURATION ---
# We use ".." to go up one level from 'src' to the main folder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_PATH = os.path.join(BASE_DIR, '..', 'data', 'raw')
OUTPUT_PATH = os.path.join(BASE_DIR, '..', 'data', 'processed')

# Ensure output directory exists
if not os.path.exists(OUTPUT_PATH):
    os.makedirs(OUTPUT_PATH)
    print(f"[INFO] Created output directory: {OUTPUT_PATH}")

def preprocess_images():
    print(f"--- STARTING DATA PRE-PROCESSING ---")
    print(f"Reading images from: {INPUT_PATH}")
    
    # Get list of files
    files = [f for f in os.listdir(INPUT_PATH) if f.endswith(('.jpg', '.png', '.jpeg'))]
    
    if not files:
        print("[WARNING] No images found in data/raw! Please add some images.")
        return

    count = 0
    for file_name in files:
        # 1. Read Image
        img_path = os.path.join(INPUT_PATH, file_name)
        img = cv2.imread(img_path)
        
        if img is None:
            continue

        # 2. Resize to YOLO standard (640x640)
        # Resizing ensures all inputs to the AI model are uniform
        img_resized = cv2.resize(img, (640, 640))

        # 3. Denoise (Gaussian Blur)
        # Removes grain from low-light images
        img_denoised = cv2.GaussianBlur(img_resized, (5, 5), 0)

        # 4. Save
        save_name = "proc_" + file_name
        save_path = os.path.join(OUTPUT_PATH, save_name)
        cv2.imwrite(save_path, img_denoised)
        
        print(f"[SUCCESS] Processed {file_name} -> Saved as {save_name}")
        count += 1

    print(f"--- COMPLETE ---")
    print(f"Successfully processed {count} images.")
    print(f"Ready for Model Training phase.")

if __name__ == "__main__":
    preprocess_images()