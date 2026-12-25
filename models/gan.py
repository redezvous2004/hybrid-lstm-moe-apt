import torch
import torch.nn as nn

class Generator(nn.Module):
    def __init__(self, latent_dim, feature_dim):
        super(Generator, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(latent_dim, 256), nn.BatchNorm1d(256), nn.LeakyReLU(0.2),
            nn.Linear(256, 512), nn.BatchNorm1d(512), nn.LeakyReLU(0.2),
            nn.Linear(512, 1024), nn.BatchNorm1d(1024), nn.LeakyReLU(0.2),
            nn.Linear(1024, feature_dim)  # no Tanh: standardised features go well beyond [-1, 1]
        )

    def forward(self, noise): return self.model(noise)

class Discriminator(nn.Module):
    def __init__(self, feature_dim):
        super(Discriminator, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(feature_dim, 128), nn.LeakyReLU(0.2), nn.Dropout(0.3),
            nn.Linear(128, 64), nn.LeakyReLU(0.2), nn.Dropout(0.3),
            nn.Linear(64, 1), nn.Sigmoid()
        )

    def forward(self, features): return self.model(features)

def train_gan(train_dataset, device, epochs=100, batch_size=32, latent_dim=100, lr=1e-4):
    """Fit a GAN on the APT sequences of the *training* set and return its generator."""
    real = train_dataset.sequences[train_dataset.labels == 1].flatten(1)
    if len(real) < 2:
        raise ValueError('the GAN needs at least 2 APT sequences')
    generator = Generator(latent_dim, real.size(1)).to(device)
    discriminator = Discriminator(real.size(1)).to(device)
    optimizer_g = torch.optim.Adam(generator.parameters(), lr=lr, betas=(0.5, 0.999))
    optimizer_d = torch.optim.Adam(discriminator.parameters(), lr=lr, betas=(0.5, 0.999))
    adversarial_loss = nn.BCELoss()

    for epoch in range(epochs):
        for index in torch.randperm(len(real)).split(batch_size):
            if len(index) < 2:  # BatchNorm cannot normalise a single sample
                continue
            batch = real[index].to(device)
            valid = torch.ones(len(batch), 1, device=device)
            fake = torch.zeros(len(batch), 1, device=device)
            generated = generator(torch.randn(len(batch), latent_dim, device=device))

            optimizer_d.zero_grad()
            d_loss = (adversarial_loss(discriminator(batch), valid) + adversarial_loss(discriminator(generated.detach()), fake)) / 2
            d_loss.backward()
            optimizer_d.step()

            optimizer_g.zero_grad()
            g_loss = adversarial_loss(discriminator(generated), valid)
            g_loss.backward()
            optimizer_g.step()

        if (epoch + 1) % 25 == 0:
            print(f'GAN [{epoch + 1}/{epochs}] D_loss={d_loss.item():.4f}, G_loss={g_loss.item():.4f}')
    return generator


@torch.no_grad()
def balance_with_gan(train_dataset, device, epochs=100, latent_dim=100):
    """Add synthetic APT sequences until both classes have the same size. Returns how many were added.

    Synthetic sequences take their lengths from real APT ones and are zero after that length. Giving all of them the full length would
    teach the classifier that "long and unpadded" means APT.
    """
    missing = int((train_dataset.labels == 0).sum() - (train_dataset.labels == 1).sum())
    if missing <= 0:
        return 0
    with torch.enable_grad():
        generator = train_gan(train_dataset, device, epochs, latent_dim=latent_dim)
    generator.eval()
    sequences = generator(torch.randn(missing, latent_dim, device=device)).cpu().view(missing, *train_dataset.sequences.shape[1:])
    real_lengths = train_dataset.lengths[train_dataset.labels == 1]
    lengths = real_lengths[torch.randint(len(real_lengths), (missing,))]
    padding = torch.arange(sequences.size(1)).unsqueeze(0) >= lengths.unsqueeze(1)
    train_dataset.append(sequences.masked_fill(padding.unsqueeze(-1), 0.0), torch.ones(missing), lengths)
    return missing
