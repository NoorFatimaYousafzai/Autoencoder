# 22i-2610 Noor Fatima GenAI Assignment 02 Question 01
import copy
import csv
import glob
import math
import os
import random

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
from skimage.metrics import structural_similarity as ssim
from torch.utils.data import DataLoader, Dataset, random_split
from torchmetrics.image import StructuralSimilarityIndexMeasure

SHOW_OUTPUT = False
SEED = 42 # For reproducibility of results across runs.
IMAGE_SIZE = 128 # Resize all images to 128x128.
BATCH_SIZE = 16 # Number of images to be processed at once.
NUM_EPOCHS = 150 # Number of training iterations over the entire dataset.


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Task 01: Dataset Preparation
transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)), # Resize all images to 128x128.
    transforms.ToTensor() # Converts pixel values from [0, 255] to [0.0, 1.0] and rearranges dimensions to (C, H, W).
])

# Loads images from the folder and applies preporcessing transforms.
class ImageDataset(Dataset):
    def __init__(self, folder, transform=None):
        self.image_paths = glob.glob(os.path.join(folder, "*"))
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img


dataset = ImageDataset("images/train", transform=transform)

# Split dataset in 80% train and 20% validation. The random seed ensures the same split across runs for consistent results.
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
split_generator = torch.Generator().manual_seed(SEED)
train_dataset, val_dataset = random_split(
    dataset,
    [train_size, val_size],
    generator=split_generator
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    pin_memory=torch.cuda.is_available()
)
val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    pin_memory=torch.cuda.is_available()
)

test_dataset = ImageDataset("images/test", transform=transform)
test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    pin_memory=torch.cuda.is_available()
)


# Task 02: Noise Injection
# Gaussian Noise: Adds random values drawn from a normal distribution to each pixel, controlled by mean and standard deviation parameters.
def add_gaussian_noise(img, mean=0.0, std=0.07):
    # Scales the noise by std and shifts it my mean.
    noise = torch.randn_like(img) * std + mean
    # Add gaussian noise to the original image and clamp the values to [0.0, 1.0] to maintain valid pixel range.
    noisy_img = img + noise
    return torch.clamp(noisy_img, 0.0, 1.0)

# Salt and Pepper Noise: Randomly sets some pixels to 0 (pepper) and some to 1 (salt) based on a specified probability.
def add_salt_pepper_noise(img, prob=0.03):
    img_np = img.detach().cpu().numpy()
    noisy = img_np.copy()
    # Creates a mask. The height and the width of the mask are the same as the input image, but it has only 1 channel. 
    # This allows us to apply the same noise pattern across all color channels for each pixel.
    mask_shape = (1, img_np.shape[1], img_np.shape[2])

    # Salt Noise: Generates a boolean mask where some pixels will be salt.
    salt = np.random.rand(*mask_shape) < prob / 2
    # Duplicates mask acorss all image channels.
    salt = np.repeat(salt, img_np.shape[0], axis=0)
    noisy[salt] = 1.0

    # Pepper Noise: Generates a boolean mask where some pixels will be pepper.
    pepper = np.random.rand(*mask_shape) < prob / 2
    # Duplicates mask acorss all image channels.    
    pepper = np.repeat(pepper, img_np.shape[0], axis=0)
    noisy[pepper] = 0.0

    return torch.tensor(noisy, dtype=torch.float32, device=img.device)

# Goes through each image in the batch and randomly applies either Gaussian noise or Salt and Pepper noise based on a 60% probability for Gaussian and 40% for Salt and Pepper.
# After the noise is applied to each image, the resulting noisy batch is returned.
def add_random_noise_batch(batch_imgs):
    noisy_batch = torch.zeros_like(batch_imgs)
    for i in range(batch_imgs.size(0)):
        if random.random() < 0.6:
            #std = random.uniform(0.03, 0.08)
            std = 0.08
            noisy_batch[i] = add_gaussian_noise(batch_imgs[i], std=std)
        else:
            #prob = random.uniform(0.015, 0.04)
            prob = 0.04
            noisy_batch[i] = add_salt_pepper_noise(batch_imgs[i], prob=prob)
    return noisy_batch


# Task 03: Denoising Autoencoder Model Design
# ResidualBlock: Convolutional block with skip connection to help deep networks train better.
class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        # Main convolutional block: two conv layers + batch norm + ReLU in between
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1), # 3x3 convolution, same number of channels
            nn.BatchNorm2d(channels), # Normalize activations for stable training
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels)
        )
        # Final activation applied after adding the residual connection
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x):
        # Forward pass: add input to block output (residual connection) and apply ReLU
        return self.activation(x + self.block(x))

# Encodes noisy images into a latent representation and decodes back to denoised images
class DenoisingAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()

        # Encoder

        # First Encoding Block: Input: 128x128x3, Convlution 3x3x32, Output: 128x128x32.
        self.enc1 = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            ResidualBlock(32)
        )
        self.pool1 = nn.MaxPool2d(2) # Downsample by a factor of 2. 64x64x32

        # Second Encoding Block: Input: 64x64x32, Convolution 3x3x64, Output: 64x64x64.
        self.enc2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            ResidualBlock(64)
        )
        self.pool2 = nn.MaxPool2d(2) # Downsample by a factor of 2. 32x32x64

        # Third Encoding Block: Input: 32x32x64, Convolution 3x3x128, Output: 32x32x128.
        self.enc3 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            ResidualBlock(128)
        )
        self.pool3 = nn.MaxPool2d(2)# Downsample by a factor of 2. 16x16x128

        # Bottleneck: Input: 16x16x128, Convolution 3x3x256, Output: 16x16x256.
        self.bottleneck = nn.Sequential(
            nn.Conv2d(128, 256, 3, padding=1),
            nn.ReLU(inplace=True),
            ResidualBlock(256)
        )


        # Decoder

        self.up3 = nn.ConvTranspose2d(256, 128, 2, stride=2) # 16x16x256 → 32x32x128
         # Decode after concatenating skip connection: 32x32x256 → Conv 3x3x128 → 32x32x128
        self.dec3 = nn.Sequential(
            nn.Conv2d(256, 128, 3, padding=1), # 32x32x256 → 32x32x128
            nn.ReLU(inplace=True),
            ResidualBlock(128)  # 32x32x128 → 32x32x128
        )


        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)   # 32x32x128 → 64x64x64
        # Decode: 64x64x128 → Conv 3x3x64 → 64x64x64
        self.dec2 = nn.Sequential(
            nn.Conv2d(128, 64, 3, padding=1), # 64x64x128 → 64x64x64
            nn.ReLU(inplace=True),
            ResidualBlock(64)  # 64x64x64 → 64x64x64
        )

        self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2) # 64x64x64 → 128x128x32
        # Decode: 128x128x64 → Conv 3x3x32 → 128x128x32
        self.dec1 = nn.Sequential(
            nn.Conv2d(64, 32, 3, padding=1), # 128x128x64 → 128x128x32
            nn.ReLU(inplace=True),
            ResidualBlock(32) # 128x128x32 → 128x128x32
        )

        self.output_layer = nn.Conv2d(32, 3, 1)  # 128x128x32 → 128x128x3

    def forward(self, x):
        noisy_input = x

        # Encoder
        skip1 = self.enc1(x)
        skip2 = self.enc2(self.pool1(skip1))
        skip3 = self.enc3(self.pool2(skip2))

        # Bottleneck
        x = self.bottleneck(self.pool3(skip3))

        # Decoder
        x = self.up3(x)
        x = torch.cat([x, skip3], dim=1)
        x = self.dec3(x)

        x = self.up2(x)
        x = torch.cat([x, skip2], dim=1)
        x = self.dec2(x)

        x = self.up1(x)
        x = torch.cat([x, skip1], dim=1)
        x = self.dec1(x)

        residual = self.output_layer(x)
        return torch.clamp(noisy_input + residual, 0.0, 1.0)


# class ResidualBlock(nn.Module):
#     def __init__(self, channels):
#         super().__init__()
#         self.block = nn.Sequential(
#             nn.Conv2d(channels, channels, 3, padding=1),
#             nn.BatchNorm2d(channels),
#             nn.ReLU(inplace=True),
#             nn.Conv2d(channels, channels, 3, padding=1),
#             nn.BatchNorm2d(channels)
#         )
#         self.activation = nn.ReLU(inplace=True)

#     def forward(self, x):
#         return self.activation(x + self.block(x))

# BOTTLEKECY 16X16X128
# class DenoisingAutoencoder(nn.Module):
#     def __init__(self):
#         super().__init__()
#         # Encoder
#         self.enc1 = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(inplace=True), ResidualBlock(32))
#         self.pool1 = nn.MaxPool2d(2)
#         self.enc2 = nn.Sequential(nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(inplace=True), ResidualBlock(64))
#         self.pool2 = nn.MaxPool2d(2)
#         self.enc3 = nn.Sequential(nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(inplace=True), ResidualBlock(128))
#         self.pool3 = nn.MaxPool2d(2)

#         # Bottleneck
#         self.bottleneck = nn.Sequential(nn.Conv2d(128, 128, 3, padding=1),
#                                         nn.ReLU(inplace=True),
#                                         ResidualBlock(128))

#         # Decoder
#         self.up3 = nn.ConvTranspose2d(128, 128, 2, stride=2)
#         self.dec3 = nn.Sequential(nn.Conv2d(256, 128, 3, padding=1), nn.ReLU(inplace=True), ResidualBlock(128))

#         self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
#         self.dec2 = nn.Sequential(nn.Conv2d(128, 64, 3, padding=1), nn.ReLU(inplace=True), ResidualBlock(64))

#         self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
#         self.dec1 = nn.Sequential(nn.Conv2d(64, 32, 3, padding=1), nn.ReLU(inplace=True), ResidualBlock(32))

#         self.output_layer = nn.Conv2d(32, 3, 1)

#     def forward(self, x):
#         noisy_input = x 

#         skip1 = self.enc1(x)
#         skip2 = self.enc2(self.pool1(skip1))
#         skip3 = self.enc3(self.pool2(skip2))

#         x = self.bottleneck(self.pool3(skip3))

#         x = self.up3(x)
#         x = torch.cat([x, skip3], dim=1)
#         x = self.dec3(x)

#         x = self.up2(x)
#         x = torch.cat([x, skip2], dim=1)
#         x = self.dec2(x)

#         x = self.up1(x)
#         x = torch.cat([x, skip1], dim=1)
#         x = self.dec1(x)

#         residual = self.output_layer(x)
#        return torch.clamp(noisy_input + residual, 0.0, 1.0)


# BOTTLEKECY 16X16X64
# class DenoisingAutoencoder(nn.Module):
#     def __init__(self):
#         super().__init__()
#         # Encoder
#         self.enc1 = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(inplace=True), ResidualBlock(32))
#         self.pool1 = nn.MaxPool2d(2)
#         self.enc2 = nn.Sequential(nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(inplace=True), ResidualBlock(64))
#         self.pool2 = nn.MaxPool2d(2)
#         self.enc3 = nn.Sequential(nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(inplace=True), ResidualBlock(128))
#         self.pool3 = nn.MaxPool2d(2)

#         # Bottleneck
#         self.bottleneck = nn.Sequential(nn.Conv2d(128, 64, 3, padding=1),
#                                         nn.ReLU(inplace=True),
#                                         ResidualBlock(64))

#         # Decoder
#         self.up3 = nn.ConvTranspose2d(64, 128, 2, stride=2)
#         self.dec3 = nn.Sequential(nn.Conv2d(256, 128, 3, padding=1), nn.ReLU(inplace=True), ResidualBlock(128))

#         self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
#         self.dec2 = nn.Sequential(nn.Conv2d(128, 64, 3, padding=1), nn.ReLU(inplace=True), ResidualBlock(64))

#         self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
#         self.dec1 = nn.Sequential(nn.Conv2d(64, 32, 3, padding=1), nn.ReLU(inplace=True), ResidualBlock(32))

#         self.output_layer = nn.Conv2d(32, 3, 1)

#     def forward(self, x):
#         noisy_input = x 

#         skip1 = self.enc1(x)
#         skip2 = self.enc2(self.pool1(skip1))
#         skip3 = self.enc3(self.pool2(skip2))

#         x = self.bottleneck(self.pool3(skip3))

#         x = self.up3(x)
#         x = torch.cat([x, skip3], dim=1)
#         x = self.dec3(x)

#         x = self.up2(x)
#         x = torch.cat([x, skip2], dim=1)
#         x = self.dec2(x)

#         x = self.up1(x)
#         x = torch.cat([x, skip1], dim=1)
#         x = self.dec1(x)

#         residual = self.output_layer(x) 
#         return torch.clamp(noisy_input + residual, 0.0, 1.0) 
    

# Task 04: Model Training
model = DenoisingAutoencoder().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-5)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=10
)
ssim_loss_fn = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)

# Combined Loss Function.
def combined_loss(output, target):
    mse = nn.MSELoss()(output, target)
    l1 = nn.L1Loss()(output, target)
    ssim_val = ssim_loss_fn(output, target)
    return 0.2 * mse + 0.3 * l1 + 0.5 * (1 - ssim_val)


train_mse_list = []
train_psnr_list = []
train_ssim_list = []

val_mse_list = []
val_psnr_list = []
val_ssim_list = []

epochs_list = []

# Training Function: For each batch of images, it adds noise, passes them through the model, computes the loss, and updates the model weights. It also computes average loss and metrics for the epoch.
def train_epoch(loader):
    model.train() # Set model to training mode
    total_loss = 0.0

    total_mse, total_psnr, total_ssim = 0.0, 0.0, 0.0

    for imgs in loader:
        imgs = imgs.to(device, non_blocking=True) # Move batch to device
        noisy_imgs = add_random_noise_batch(imgs) # Add random noise to inputs

        outputs = model(noisy_imgs)  # Forward pass
        loss = combined_loss(outputs, imgs)  # Compute combined loss

        optimizer.zero_grad()  # Clear gradients
        loss.backward() # Backpropagate the loss
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0) # Gradient clipping to prevent exploding gradients
        optimizer.step() # Update model weights

        total_loss += loss.item() # Accumulate batch loss

        # metrics
        mse, psnr_val, ssim_val = compute_metrics(outputs, imgs)
        total_mse += mse
        total_psnr += psnr_val
        total_ssim += ssim_val

    avg_loss = total_loss / len(loader)
    avg_mse = total_mse / len(loader)
    avg_psnr = total_psnr / len(loader)
    avg_ssim = total_ssim / len(loader)

    return avg_loss, avg_mse, avg_psnr, avg_ssim

# Validation Function: Similar to training but without backpropagation. It computes the average loss and metrics on the validation set.
def validate(loader):
    model.eval()
    total_loss = 0.0

    total_mse, total_psnr, total_ssim = 0.0, 0.0, 0.0

    with torch.no_grad():
        for imgs in loader:
            imgs = imgs.to(device, non_blocking=True)
            noisy_imgs = add_random_noise_batch(imgs)
            outputs = model(noisy_imgs)

            loss = combined_loss(outputs, imgs)
            total_loss += loss.item()

            mse, psnr_val, ssim_val = compute_metrics(outputs, imgs)
            total_mse += mse
            total_psnr += psnr_val
            total_ssim += ssim_val

    avg_loss = total_loss / len(loader)
    avg_mse = total_mse / len(loader)
    avg_psnr = total_psnr / len(loader)
    avg_ssim = total_ssim / len(loader)

    return avg_loss, avg_mse, avg_psnr, avg_ssim


# Task 05: Evaluation and Visualization
def compute_metrics(output, target):
    batch_size = output.size(0)
    total_mse, total_psnr, total_ssim = 0.0, 0.0, 0.0

    for i in range(batch_size):
        out_img = output[i]
        tgt_img = target[i]

        # MSE for this image
        mse_val = nn.MSELoss()(out_img, tgt_img).item()
        # PSNR: higher is better
        psnr_val = 10 * math.log10(1.0 / (mse_val + 1e-8))

        out_np = out_img.detach().cpu().numpy().transpose(1, 2, 0)
        tgt_np = tgt_img.detach().cpu().numpy().transpose(1, 2, 0)
        ssim_val = ssim(out_np, tgt_np, channel_axis=-1, data_range=1.0)

        # Accumulate metrics over the batch
        total_mse += mse_val
        total_psnr += psnr_val
        total_ssim += ssim_val

    # Return average metrics over the batch
    return total_mse / batch_size, total_psnr / batch_size, total_ssim / batch_size


def show_images(clean, noisy, reconstructed):
    if not SHOW_OUTPUT:
        return

    clean = clean.detach().cpu()
    noisy = noisy.detach().cpu()
    reconstructed = reconstructed.detach().cpu()

    plt.figure(figsize=(10, 4))

    plt.subplot(1, 3, 1)
    plt.title("Clean")
    plt.imshow(clean.permute(1, 2, 0))
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.title("Noisy")
    plt.imshow(noisy.permute(1, 2, 0))
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.title("Denoised")
    plt.imshow(reconstructed.permute(1, 2, 0))
    plt.axis("off")

    plt.show()


def show_images_batch(clean_imgs, noisy_imgs, reconstructed_imgs, num_images=10):
    if not SHOW_OUTPUT:
        return

    batch_size = min(num_images, clean_imgs.size(0))
    plt.figure(figsize=(batch_size * 3, 9))

    for i in range(batch_size):
        plt.subplot(3, batch_size, i + 1)
        plt.imshow(clean_imgs[i].detach().cpu().permute(1, 2, 0))
        if i == 0:
            plt.ylabel("Clean")
        plt.axis("off")

        plt.subplot(3, batch_size, i + 1 + batch_size)
        plt.imshow(noisy_imgs[i].detach().cpu().permute(1, 2, 0))
        if i == 0:
            plt.ylabel("Noisy")
        plt.axis("off")

        plt.subplot(3, batch_size, i + 1 + 2 * batch_size)
        plt.imshow(reconstructed_imgs[i].detach().cpu().permute(1, 2, 0))
        if i == 0:
            plt.ylabel("Denoised")
        plt.axis("off")

    plt.tight_layout()
    plt.show()

# Run Number
def get_next_run_number(prefix, folder="."):
    existing = [f for f in os.listdir(folder) if f.startswith(prefix)]
    nums = []

    for file_name in existing:
        parts = file_name.split("_")
        if len(parts) < 2:
            continue
        num_part = parts[-1].split(".")[0]
        if num_part.isdigit():
            nums.append(int(num_part))

    if not nums:
        return 1
    return max(nums) + 1


run_num = get_next_run_number("training_log")
best_model_path = f"best_denoising_model_{run_num}.pt"
best_val_loss = float("inf")
best_model_state = copy.deepcopy(model.state_dict())

with open(f"training_log_{run_num}.csv", "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["Epoch", "Train Loss", "Validation Loss"])


for epoch in range(NUM_EPOCHS):
    train_loss, train_mse, train_psnr, train_ssim = train_epoch(train_loader)
    val_loss, val_mse, val_psnr, val_ssim = validate(val_loader)

    scheduler.step(val_loss)


    train_mse_list.append(train_mse)
    train_psnr_list.append(train_psnr)
    train_ssim_list.append(train_ssim)

    val_mse_list.append(val_mse)
    val_psnr_list.append(val_psnr)
    val_ssim_list.append(val_ssim)

    epochs_list.append(epoch + 1)

    # model saving
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_model_state = copy.deepcopy(model.state_dict())
        torch.save(best_model_state, best_model_path)

    if SHOW_OUTPUT:
        print(f"Epoch {epoch + 1}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")

    with open(f"training_log_{run_num}.csv", "a", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([epoch + 1, train_loss, val_loss])

# Load Best Model for Testing 
model.load_state_dict(best_model_state)
model.eval()

total_mse = 0.0
total_psnr = 0.0
total_ssim = 0.0

# Evaluate on test dataset
with torch.no_grad():
    for imgs in test_loader:
        imgs = imgs.to(device, non_blocking=True)
        noisy_imgs = add_random_noise_batch(imgs)
        outputs = model(noisy_imgs)

        mse, psnr_val, ssim_val = compute_metrics(outputs, imgs)
        total_mse += mse
        total_psnr += psnr_val
        total_ssim += ssim_val

# Average metrics over all test batches
avg_mse = total_mse / len(test_loader)
avg_psnr = total_psnr / len(test_loader)
avg_ssim = total_ssim / len(test_loader)

if SHOW_OUTPUT:
    print("Average Test MSE:", avg_mse)
    print("Average Test PSNR:", avg_psnr)
    print("Average Test SSIM:", avg_ssim)

# Save test results to CSV
with open(f"test_results_{run_num}.csv", "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["Metric", "Value"])
    writer.writerow(["MSE", avg_mse])
    writer.writerow(["PSNR", avg_psnr])
    writer.writerow(["SSIM", avg_ssim])

# Visualize Test Batch 
imgs = next(iter(test_loader))
imgs = imgs.to(device, non_blocking=True)
noisy_imgs = add_random_noise_batch(imgs)
outputs = model(noisy_imgs)

show_images_batch(imgs, noisy_imgs, outputs, num_images=10)

# Save Visual Compariso
def save_visualization(clean_imgs, noisy_imgs, reconstructed_imgs, filename="visualization.png", num_images=10):
    clean_imgs = clean_imgs.detach().cpu()
    noisy_imgs = noisy_imgs.detach().cpu()
    reconstructed_imgs = reconstructed_imgs.detach().cpu()

    batch_size = min(num_images, clean_imgs.size(0))
    plt.figure(figsize=(batch_size * 3, 9))

    for i in range(batch_size):
        plt.subplot(3, batch_size, i + 1)
        plt.imshow(clean_imgs[i].permute(1, 2, 0))
        if i == 0:
            plt.ylabel("Clean")
        plt.axis("off")

        plt.subplot(3, batch_size, i + 1 + batch_size)
        plt.imshow(noisy_imgs[i].permute(1, 2, 0))
        if i == 0:
            plt.ylabel("Noisy")
        plt.axis("off")

        plt.subplot(3, batch_size, i + 1 + 2 * batch_size)
        plt.imshow(reconstructed_imgs[i].permute(1, 2, 0))
        if i == 0:
            plt.ylabel("Denoised")
        plt.axis("off")

    plt.tight_layout()
    plt.savefig(filename)
    plt.close()


save_visualization(imgs, noisy_imgs, outputs, f"visual_comparison_{run_num}.png", num_images=10)

# Plot Metrics 
def plot_metrics(epochs,
                 train_mse, val_mse,
                 train_psnr, val_psnr,
                 train_ssim, val_ssim,
                 test_mse, test_psnr, test_ssim,
                 filename="metrics_plot.png"):

    plt.figure(figsize=(15, 5))

    # MSE 
    plt.subplot(1, 3, 1)
    plt.plot(epochs, train_mse, label="Train MSE")
    plt.plot(epochs, val_mse, label="Validation MSE")
    plt.axhline(y=test_mse, linestyle='--', label="Test MSE")
    plt.title("MSE")
    plt.xlabel("Epoch")
    plt.ylabel("Value")
    plt.legend()

    # PSNR
    plt.subplot(1, 3, 2)
    plt.plot(epochs, train_psnr, label="Train PSNR")
    plt.plot(epochs, val_psnr, label="Validation PSNR")
    plt.axhline(y=test_psnr, linestyle='--', label="Test PSNR")
    plt.title("PSNR")
    plt.xlabel("Epoch")
    plt.ylabel("Value")
    plt.legend()

    # SSIM
    plt.subplot(1, 3, 3)
    plt.plot(epochs, train_ssim, label="Train SSIM")
    plt.plot(epochs, val_ssim, label="Validation SSIM")
    plt.axhline(y=test_ssim, linestyle='--', label="Test SSIM")
    plt.title("SSIM")
    plt.xlabel("Epoch")
    plt.ylabel("Value")
    plt.legend()

    plt.tight_layout()
    plt.savefig(filename)   
    plt.show()

# Plot metrics for this run
plot_metrics(
    epochs_list,
    train_mse_list, val_mse_list,
    train_psnr_list, val_psnr_list,
    train_ssim_list, val_ssim_list,
    avg_mse, avg_psnr, avg_ssim,
    filename=f"metrics_plot_{run_num}.png"
)
