import torch
import torch.nn as nn
import cv2
import os
import numpy as np
from model.zero_dce import CNET

# --- CONFIGURATION ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_PATH = os.path.join(BASE_DIR, '..', 'data', 'processed')
OUTPUT_PATH = os.path.join(BASE_DIR, '..', 'data', 'results')
WEIGHTS_PATH = os.path.join(BASE_DIR, '..', 'weights', 'best.pth')

def apply_enhancement(img, params):
    res = img
    for i in range(0, params.shape[1], 3):
        r = params[:, i:i+3, :, :]
        res = res + r * (torch.pow(res, 2) - res)
    return res

def run_inference():
    print("--- STARTING ENHANCEMENT WITH TRAINED WEIGHTS ---")
    
    # 1. Initialize Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[INFO] Using Device: {device}")
    
    # 2. Load the Model & Weights
    print(f"[INFO] Loading weights from: {WEIGHTS_PATH}")
    model = CNET().to(device)
    
    try:
        # Load the trained knowledge
        model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=device))
        print("[SUCCESS] Trained weights loaded!")
    except Exception as e:
        print(f"[ERROR] Could not load weights: {e}")
        return

    model.eval() # Set to evaluation mode (no training)
    
    # 3. Get Images
    files = [f for f in os.listdir(INPUT_PATH) if f.endswith(('.jpg', '.png'))]
    if not files:
        print("[ERROR] No images found to process.")
        return

    # 4. Process Loop
    with torch.no_grad():
        for file_name in files:
            img_path = os.path.join(INPUT_PATH, file_name)
            data_lowlight = cv2.imread(img_path)
            
            # Preprocess
            data_lowlight = (np.asarray(data_lowlight) / 255.0)
            data_lowlight = torch.from_numpy(data_lowlight).float()
            data_lowlight = data_lowlight.permute(2, 0, 1)
            data_lowlight = data_lowlight.unsqueeze(0).to(device)

            # AI Inference
            curve_params = model(data_lowlight)
            enhanced_image = apply_enhancement(data_lowlight, curve_params)
            
            # Save Result
            enhanced_image = enhanced_image.squeeze(0).permute(1, 2, 0).cpu().numpy()
            enhanced_image = np.clip(enhanced_image * 255.0, 0, 255.0).astype('uint8')
            
            save_path = os.path.join(OUTPUT_PATH, "final_" + file_name)
            cv2.imwrite(save_path, enhanced_image)
            print(f"[SUCCESS] Enhanced: {file_name}")

    print("--- COMPLETED ---")
    print(f"Check {OUTPUT_PATH} for the final images.")

if __name__ == "__main__":
    run_inference()