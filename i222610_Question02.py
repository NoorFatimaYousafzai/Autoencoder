# 22i-2610 Noor Fatima GenAI Assignment 02 Question 02
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import os
from pathlib import Path
from datetime import datetime

torch.manual_seed(42) # Set the random seed for PyTorch to ensure reproducible results

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
batch_size = 64  # Number of samples per batch for training
epochs = 100  # Number of training epochs
latent_dim = 128  # Dimensionality of the latent space
image_size = 28*28  # Total number of pixels in the input image
max_grad_norm = 1.0  # Maximum norm for gradient clipping
script_dir = Path(__file__).resolve().parent
data_dir = script_dir / "data"
visualizations_dir = script_dir / "saved_visualizations"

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

logs_dir = script_dir.parent / "training_logs"
run_num = get_next_run_number("training_log", folder=str(logs_dir))
best_model_path = script_dir / f"best_vae_model_{run_num}.pth"


# Step 01: Dataset Preparation.
transform = transforms.ToTensor() # Convert images to pytorch tensors with values in [0,1]
# Loading full dataset.
full_train = datasets.FashionMNIST(root=str(data_dir), train=True, download=True, transform=transform)
# Splitting into training and validation sets.
train_size = int(0.8 * len(full_train)) # 80% for training
val_size = len(full_train) - train_size # 20% for validation
split_generator = torch.Generator().manual_seed(42)
train_dataset, val_dataset = random_split(full_train, [train_size, val_size], generator=split_generator)

test_dataset = datasets.FashionMNIST(root=str(data_dir), train=False, download=True, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# Step 02:  Variational Autoencoder Architecture
class VAE(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()

        # Encoder: Convolutional layers with batch normalization and LeakyReLU activations.
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 4, 2, 1), # 28x28 -> 14x14
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2),
            nn.Conv2d(32, 64, 4, 2, 1), # 14x14 -> 7x7
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, 3, 1, 1), # 7x7 -> 7x7 (same padding)
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),
            nn.Conv2d(128, 256, 3, 1, 1),  # Maintain 7x7, deeper features
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2),
        )

        self.flatten = nn.Flatten()  # Faltten 2D Feature Maps to 1D.
        # Linear Layers to get mean and log variance for the latent space representation.
        self.fc_mu = nn.Linear(256*7*7, latent_dim)
        self.fc_logvar = nn.Linear(256*7*7, latent_dim)
        
        # Decoder: Reshape latent vector back to feature maps.
        self.decoder_fc = nn.Linear(latent_dim, 128 * 7 * 7)
        # Convolutional Transpose layers to recontruct the image, with batch normalization and ReLU activations.
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

    # Encode image into latent space parameters (mean and log variance).
    def encode(self, x):
        h = self.encoder(x)
        h = self.flatten(h)
        return self.fc_mu(h), self.fc_logvar(h)

    # Reparameterization trick to sample from the latent space during training.
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    # Decode latent vector into reconstructed image
    def decode(self, z):
        h = self.decoder_fc(z)
        h = h.view(-1, 128, 7, 7)
        return self.decoder(h)

    # Forward pass: encode to sample to decode
    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar



# Step 03: Loss Function Implementation
def loss_function(recon_x, x, mu, logvar):
    # VAE loss = Reconstruction Loss (BCE) + KL Divergence
    # Reconstruction loss: Binary Cross-Entropy (pixel-wise similarity)
    # BCE = nn.functional.binary_cross_entropy(recon_x, x, reduction='sum')
    # # KL Divergence: regularizes latent space to N(0,1)
    BCE = nn.functional.binary_cross_entropy(recon_x, x, reduction='sum')
    #BCE = nn.functional.mse_loss(recon_x, x, reduction='sum')
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    beta = 1
    total_loss = BCE + beta * KLD
    return total_loss, BCE, KLD


# Evaluation function
def evaluate(model, loader):
    model.eval()
    total_loss = 0
    total_bce = 0
    total_kld = 0

    with torch.no_grad():
        for x_batch, _ in loader:
            x_batch = x_batch.to(device)
            recon_batch, mu_batch, logvar_batch = model(x_batch)
            loss_batch, bce_batch, kld_batch = loss_function(recon_batch, x_batch, mu_batch, logvar_batch)

            total_loss += loss_batch.item()
            total_bce += bce_batch.item()
            total_kld += kld_batch.item()

    dataset_size = len(loader.dataset)
    return (
        total_loss / dataset_size,
        total_bce / dataset_size,
        total_kld / dataset_size,
    )


# Function to plot training curves.
def plot_metric(epochs_axis, train_values, validation_values, ylabel, title, output_path):
    plt.figure(figsize=(10, 5))
    plt.plot(epochs_axis, train_values, label=f"Training {ylabel}", linewidth=2)
    plt.plot(epochs_axis, validation_values, label=f"Validation {ylabel}", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.show()

# Step 04: Model Training (Improved)
model = VAE(latent_dim).to(device)  # Initialize the VAE model
optimizer = optim.Adam(model.parameters(), lr=1e-3)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="min", factor=0.5, patience=4
)

best_val_loss = float('inf')  # Track best validation loss for model saving

# Lists to store loss values per epoch
train_losses = []
val_losses = []
train_bce_losses = []
train_kld_losses = []
val_bce_losses = []
val_kld_losses = []

# Loop over all epochs.
for epoch in range(1, epochs + 1):
    model.train() # Set model to training mode
    train_loss = 0
    train_bce = 0
    train_kld = 0

    # Loop over each batch in the training set.
    for x, _ in train_loader:
        x = x.to(device)
        recon, mu, logvar = model(x) # Forward pass through the model to get reconstructions and latent parameters.
        loss, bce, kld = loss_function(recon, x, mu, logvar) # Compute the total loss and its components.

        optimizer.zero_grad() # Clear previous gradients before backpropagation.
        loss.backward() # Backpropagate the loss to compute gradients.
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm) # Clip gradients to prevent exploding gradients.
        optimizer.step()

        train_loss += loss.item()
        train_bce += bce.item()
        train_kld += kld.item()

    # Compute average losses for the epoch.
    avg_train_loss = train_loss / len(train_loader.dataset)
    avg_train_bce = train_bce / len(train_loader.dataset)
    avg_train_kld = train_kld / len(train_loader.dataset)

    # Evaluate model on the validation set.
    avg_val_loss, avg_val_bce, avg_val_kld = evaluate(model, val_loader)
    scheduler.step(avg_val_loss)

    # Save model if it has the best validation loss so far.
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        torch.save(model.state_dict(), best_model_path)

    train_losses.append(avg_train_loss)
    val_losses.append(avg_val_loss)
    train_bce_losses.append(avg_train_bce)
    train_kld_losses.append(avg_train_kld)
    val_bce_losses.append(avg_val_bce)
    val_kld_losses.append(avg_val_kld)

    print(
        f"Epoch {epoch}: "
        f"Train Loss = {avg_train_loss:.4f} (BCE={avg_train_bce:.4f}, KLD={avg_train_kld:.4f}) | "
        f"Val Loss = {avg_val_loss:.4f} (BCE={avg_val_bce:.4f}, KLD={avg_val_kld:.4f})"
    )

    

# Step 05: Evaluation, Visualization & Saving
os.makedirs(visualizations_dir, exist_ok=True)
os.makedirs(logs_dir, exist_ok=True)

# Save training logs in CSV format
timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
training_log_csv = logs_dir / f"training_log_{run_num}.csv"
with open(training_log_csv, "w") as f:
    f.write("Epoch,Train Loss,Train BCE,Train KLD,Val Loss,Val BCE,Val KLD\n")
    for i in range(epochs):
        f.write(
            f"{i+1},{train_losses[i]:.4f},{train_bce_losses[i]:.4f},{train_kld_losses[i]:.4f},"
            f"{val_losses[i]:.4f},{val_bce_losses[i]:.4f},{val_kld_losses[i]:.4f}\n"
        )

epochs_axis = range(1, epochs + 1)

# Plot training vs validation curves
plot_metric(
    epochs_axis,
    train_losses,
    val_losses,
    "Total Loss",
    "Training vs Validation Total Loss",
   logs_dir / f"vae_train_val_total_loss_{run_num}.png",
)
plot_metric(
    epochs_axis,
    train_bce_losses,
    val_bce_losses,
    "BCE",
    "Training vs Validation BCE",
    logs_dir / f"vae_train_val_bce_{run_num}.png",
)
plot_metric(
    epochs_axis,
    train_kld_losses,
    val_kld_losses,
    "KLD",
    "Training vs Validation KLD",
    logs_dir / f"vae_train_val_kld_{run_num}.png",
)

# Load best model and evaluate on test set
model.load_state_dict(torch.load(best_model_path, map_location=device, weights_only=True))

test_loss, test_bce, test_kld = evaluate(model, test_loader)
print(
    f"Final Test Loss = {test_loss:.4f} "
    f"(BCE={test_bce:.4f}, KLD={test_kld:.4f})"
)

# Save test results to CSV
test_results_csv = logs_dir / f"test_results_{run_num}.csv"
write_header = not test_results_csv.exists()
with open(test_results_csv, "a") as f:
    if write_header:
        f.write("Timestamp,Test Loss,Test BCE,Test KLD\n")
    f.write(f"{timestamp},{test_loss:.4f},{test_bce:.4f},{test_kld:.4f}\n")

# Generate random samples from latent space
with torch.no_grad():
    z = torch.randn(10, latent_dim).to(device)
    generated = model.decode(z).cpu().squeeze(1)

    generated_grid_path = visualizations_dir / f"generated_grid_{run_num}.png"
    generated_fig = plt.figure(figsize=(10, 2))
    for i in range(10):
        plt.subplot(1, 10, i + 1)
        plt.imshow(generated[i], cmap='gray')
        plt.axis('off')
    plt.suptitle("Generated Images")
    plt.tight_layout()
    generated_fig.savefig(generated_grid_path)
    plt.show()


# Also, visualize original vs reconstructed images as before
with torch.no_grad():
    x, _ = next(iter(test_loader))
    x = x.to(device)
    recon, _, _ = model(x)
    x = x.detach().cpu().squeeze(1)
    recon = recon.detach().cpu().squeeze(1)

reconstruction_grid_path = visualizations_dir / f"original_vs_reconstructed_{run_num}.png"
reconstruction_fig = plt.figure(figsize=(8,4))
for i in range(5):
    plt.subplot(2,5,i+1)
    plt.imshow(x[i], cmap='gray')
    plt.axis('off')
    plt.subplot(2,5,i+6)
    plt.imshow(recon[i], cmap='gray')
    plt.axis('off')
plt.suptitle("Original (top) vs Reconstructed (bottom)")
plt.tight_layout()
reconstruction_fig.savefig(reconstruction_grid_path)
plt.show()