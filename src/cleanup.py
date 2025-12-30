import cv2
import os

# CONFIG
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_DIR = os.path.join(BASE_DIR, '..', 'data', 'results')
OUTPUT_DIR = os.path.join(BASE_DIR, '..', 'data', 'results', 'clean')

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

print("--- STARTING POST-PROCESSING CLEANUP ---")

files = [f for f in os.listdir(INPUT_DIR) if f.startswith("final_") and f.endswith(".jpg")]

for f in files:
    # Read the "Bad" AI result
    img_path = os.path.join(INPUT_DIR, f)
    img = cv2.imread(img_path)
    
    if img is None: continue

    print(f"Cleaning {f}...")

    # 1. Denoise (Removes the grainy 'sand' look)
    # The '10, 10, 7, 21' are strength parameters.
    clean = cv2.fastNlMeansDenoisingColored(img, None, 10, 10, 7, 21)

    # 2. Slight Blur (Smoothes the neon edges)
    clean = cv2.GaussianBlur(clean, (3, 3), 0)

    # Save
    save_path = os.path.join(OUTPUT_DIR, "clean_" + f)
    cv2.imwrite(save_path, clean)
    print(f"[SAVED] {save_path}")

print("--- CLEANUP DONE ---")
print("Check data/results/clean for the PPT images.")