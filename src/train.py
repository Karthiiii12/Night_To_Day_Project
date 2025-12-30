import torch
import torch.optim as optim
import os
import cv2
import numpy as np
from model.zero_dce import CNET
from loss import L_color, L_spa, L_exp, L_TV

# --- CONFIG ---
EPOCHS = 50           # Only 50 times (fast)
LEARNING_RATE = 0.001 
BATCH_SIZE = 4
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_PATH = os.path.join(BASE_DIR, '..', 'data', 'processed')
WEIGHTS_FOLDER = os.path.join(BASE_DIR, '..', 'weights')

if not os.path.exists(WEIGHTS_FOLDER):
    os.makedirs(WEIGHTS_FOLDER)

def train():
    # 1. Setup Device & Model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"--- STARTING TRAINING ON {device} ---")
    
    model = CNET().to(device)
    model.train() # Set to training mode
    
    # 2. Setup Losses
    L_color_loss = L_color()
    L_spa_loss = L_spa()
    L_exp_loss = L_exp(16, 0.6) # Target exposure 0.6
    L_TV_loss = L_TV()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # 3. Load Images
    files = [f for f in os.listdir(TRAIN_PATH) if f.endswith(('.jpg', '.png'))]
    print(f"Training on {len(files)} images...")
    
    # Pre-load data into RAM
    train_data = []
    for f in files:
        img = cv2.imread(os.path.join(TRAIN_PATH, f))
        img = cv2.resize(img, (512, 512)) # Resize for faster training
        img = (np.asarray(img)/255.0) 
        img = torch.from_numpy(img).float().permute(2,0,1).unsqueeze(0)
        train_data.append(img.to(device))

    # 4. Training Loop
    for epoch in range(EPOCHS):
        epoch_loss = 0
        for img_tensor in train_data:
            optimizer.zero_grad()
            
            # Forward pass
            curve_params = model(img_tensor)
            
            # Apply Curve (Math)
            enhanced_image = img_tensor
            for i in range(0, curve_params.shape[1], 3):
                r = curve_params[:, i:i+3, :, :]
                enhanced_image = enhanced_image + r * (torch.pow(enhanced_image, 2) - enhanced_image)

            # Calculate Loss
            loss_tv = 200 * L_TV_loss(curve_params)
            loss_spa = torch.mean(L_spa_loss(enhanced_image, img_tensor))
            loss_col = 5 * torch.mean(L_color_loss(enhanced_image))
            loss_exp = 10 * torch.mean(L_exp_loss(enhanced_image))
            
            total_loss = loss_tv + loss_spa + loss_col + loss_exp
            
            # Backward pass (Learn)
            total_loss.backward()
            optimizer.step()
            epoch_loss += total_loss.item()

        if epoch % 10 == 0:
            print(f"Epoch {epoch}/{EPOCHS} | Loss: {epoch_loss:.4f}")

    # 5. Save Weights
    save_path = os.path.join(WEIGHTS_FOLDER, "best.pth")
    torch.save(model.state_dict(), save_path)
    print(f"--- TRAINING COMPLETE ---")
    print(f"Weights saved to: {save_path}")

if __name__ == "__main__":
    train()