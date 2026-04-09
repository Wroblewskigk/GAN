import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset
import matplotlib.pyplot as plt

# --- 1. PRZYGOTOWANIE DANYCH ---
LATENT_DIM = 100
NUM_CLASSES = 10
FAKE_CLASS_IDX = 10

transform_mnist = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

transform_cifar = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

# Pobieranie i ograniczanie danych (dla szybkości testu)
mnist_train_full = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform_mnist)
mnist_test_full = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=transform_mnist)
cifar_train_full = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_cifar)
cifar_test_full = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_cifar)

# Podzbiory
mnist_train = Subset(mnist_train_full, range(1000))
mnist_test = Subset(mnist_test_full, range(200))
cifar_train = Subset(cifar_train_full, range(1000))
cifar_test = Subset(cifar_test_full, range(200))

mnist_train_loader = DataLoader(mnist_train, batch_size=32, shuffle=True, drop_last=True)
mnist_test_loader = DataLoader(mnist_test, batch_size=32, shuffle=False)
cifar_train_loader = DataLoader(cifar_train, batch_size=32, shuffle=True, drop_last=True)
cifar_test_loader = DataLoader(cifar_test, batch_size=32, shuffle=False)

# --- 2. ARCHITEKTURY ---

## ARCHITEKTURA A: Simple SGAN (Klasyczny model warstwowy)
# Źródło: Standardowa implementacja SGAN oparta na prostych blokach splotowych.
class GeneratorA(nn.Module):
    def __init__(self, channels):
        super(GeneratorA, self).__init__()
        self.main = nn.Sequential(
            nn.Linear(LATENT_DIM, 128 * 8 * 8),
            nn.ReLU(),
            nn.Unflatten(1, (128, 8, 8)),
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, channels, 4, 2, 1),
            nn.Tanh()
        )
    def forward(self, z): return self.main(z)

class DiscriminatorA(nn.Module):
    def __init__(self, channels):
        super(DiscriminatorA, self).__init__()
        self.main = nn.Sequential(
            nn.Conv2d(channels, 32, 3, 2, 1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(32, 64, 3, 2, 1),
            nn.LeakyReLU(0.2),
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, NUM_CLASSES + 1)
        )
    def forward(self, x): return self.main(x)

## ARCHITEKTURA B: DCGAN (Deep Convolutional GAN)
# Źródło: Radford et al. (2015) - Standard w stabilnym trenowaniu sieci GAN.
class GeneratorB(nn.Module):
    def __init__(self, channels):
        super(GeneratorB, self).__init__()
        self.main = nn.Sequential(
            nn.ConvTranspose2d(LATENT_DIM, 256, 4, 1, 0, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(True),
            nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.ConvTranspose2d(64, channels, 4, 2, 1, bias=False),
            nn.Tanh()
        )
    def forward(self, z):
        z = z.view(-1, LATENT_DIM, 1, 1)
        return self.main(z)

class DiscriminatorB(nn.Module):
    def __init__(self, channels):
        super(DiscriminatorB, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(channels, 64, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, 4, 2, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, NUM_CLASSES + 1)
        )
    def forward(self, x):
        return self.classifier(self.features(x))

# --- 3. TRENING I EWALUACJA ---

def train_sgan(name, gen, disc, loader, epochs=2):
    print(f"\n>>> Start: {name}")
    criterion = nn.CrossEntropyLoss()
    opt_D = optim.Adam(disc.parameters(), lr=0.0002, betas=(0.5, 0.999))
    opt_G = optim.Adam(gen.parameters(), lr=0.0002, betas=(0.5, 0.999))

    for epoch in range(epochs):
        for real_imgs, real_labels in loader:
            batch_size = real_imgs.size(0)
            
            # --- Trening D (bez zmian, logika była poprawna) ---
            opt_D.zero_grad()
            
            # 1. Prawdziwe obrazy
            d_real_loss = criterion(disc(real_imgs), real_labels)
            
            # 2. Fałszywe obrazy
            z = torch.randn(batch_size, LATENT_DIM)
            f_imgs = gen(z).detach() # Odpinamy graf, żeby nie liczyć gradientów dla G
            d_fake_loss = criterion(disc(f_imgs), torch.full((batch_size,), FAKE_CLASS_IDX, dtype=torch.long))
            
            # 3. Aktualizacja wag D
            (d_real_loss + d_fake_loss).backward()
            opt_D.step()

            # --- Trening G (POPRAWIONY) ---
            opt_G.zero_grad()
            
            # 1. Generujemy nowe obrazy
            z = torch.randn(batch_size, LATENT_DIM)
            f_imgs = gen(z)
            outputs = disc(f_imgs)
            
            # 2. Obliczamy stratę (chcemy oszukać D, by myślał, że to PRAWDZIWY obraz z dowolnej klasy)
            probs = torch.softmax(outputs, dim=1)
            # Prawdopodobieństwo, że obraz jest klasyfikowany jako "prawdziwy" (czyli nie jest klasą Fake)
            prob_real = 1.0 - probs[:, FAKE_CLASS_IDX]
            # Ujemny logarytm z prawdopodobieństwa (z małą stałą 1e-8 dla stabilności)
            g_loss = -torch.mean(torch.log(prob_real + 1e-8))
            
            # 3. Aktualizacja wag G
            g_loss.backward()
            opt_G.step()
            
        print(f"[{name}] Epoka {epoch+1} zakończona.")
        
    return disc

def evaluate(disc, loader, name):
    disc.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for imgs, labels in loader:
            outputs = disc(imgs)[:, :10]
            _, pred = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (pred == labels).sum().item()
    print(f"Wynik {name}: {100 * correct / total:.2f}%")

# --- 4. URUCHOMIENIE ---

# Definicja 4 modeli
training_configs = {
    "ArchA_MNIST": (GeneratorA(1), DiscriminatorA(1), mnist_train_loader),
    "ArchA_CIFAR": (GeneratorA(3), DiscriminatorA(3), cifar_train_loader),
    "ArchB_MNIST": (GeneratorB(1), DiscriminatorB(1), mnist_train_loader),
    "ArchB_CIFAR": (GeneratorB(3), DiscriminatorB(3), cifar_train_loader),
}

trained_models = {}
for name, (g, d, loader) in training_configs.items():
    trained_models[name] = train_sgan(name, g, d, loader)

print("\n--- PODSUMOWANIE ---")
for name, disc in trained_models.items():
    test_l = mnist_test_loader if "MNIST" in name else cifar_test_loader
    evaluate(disc, test_l, name)