import torch
import torch.nn as nn
import torch.nn.functional as F
from config import config

class Encoder(nn.Module):
    def __init__(self, input_dim, hidden_dims, latent_dim):
        super().__init__()
        layers = []
        curr_dim = input_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(curr_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.LeakyReLU(0.2),
            ])
            curr_dim = h_dim
        self.feature_extractor = nn.Sequential(*layers)
        self.fc_mu = nn.Linear(curr_dim, latent_dim)
        self.fc_logvar = nn.Linear(curr_dim, latent_dim)

    def forward(self, x):
        h = self.feature_extractor(x)
        return self.fc_mu(h), self.fc_logvar(h)

class Decoder(nn.Module):
    def __init__(self, latent_dim, hidden_dims, output_dim):
        super().__init__()
        layers = []
        curr_dim = latent_dim
        for h_dim in reversed(hidden_dims):
            layers.extend([
                nn.Linear(curr_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.LeakyReLU(0.2),
            ])
            curr_dim = h_dim
        self.decoder = nn.Sequential(*layers)
        self.fc_out = nn.Linear(curr_dim, output_dim)

    def forward(self, z):
        h = self.decoder(z)
        return self.fc_out(h)

class ConvEncoder(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),
        )
        self.flatten_dim = 128 * 16 * 16
        self.fc_mu = nn.Linear(self.flatten_dim, latent_dim)
        self.fc_logvar = nn.Linear(self.flatten_dim, latent_dim)

    def forward(self, x):
        h = self.conv_layers(x)
        h = h.view(h.size(0), -1)
        return self.fc_mu(h), self.fc_logvar(h)

class ConvDecoder(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()
        self.fc = nn.Linear(latent_dim, 128 * 16 * 16)
        self.deconv_layers = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2),
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2),
            nn.ConvTranspose2d(32, 1, kernel_size=3, stride=2, padding=1, output_padding=1),
        )

    def forward(self, z):
        h = self.fc(z)
        h = h.view(h.size(0), 128, 16, 16)
        return self.deconv_layers(h)

class MultiModalVAE(nn.Module):
    def __init__(self, input_dim, beta=config.beta):
        super().__init__()
        self.beta = beta
        self.encoder = Encoder(input_dim, config.hidden_dims, config.latent_dim)
        self.decoder = Decoder(config.latent_dim, config.hidden_dims, input_dim)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decoder(z)
        return recon, mu, logvar

    def loss_function(self, recon, x, mu, logvar):
        recon_loss = F.mse_loss(recon, x)
        kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        return recon_loss + self.beta * kl_loss, recon_loss, kl_loss

    def get_latent(self, x):
        mu, _ = self.encoder(x)
        return mu

class ConvMultiModalVAE(nn.Module):
    def __init__(self, lyrics_dim, beta=config.beta):
        super().__init__()
        self.beta = beta
        self.audio_encoder = ConvEncoder(config.latent_dim // 2)
        self.lyrics_encoder = Encoder(lyrics_dim, [256, 128], config.latent_dim // 2)
        self.audio_decoder = ConvDecoder(config.latent_dim // 2)
        self.lyrics_decoder = Decoder(config.latent_dim // 2, [128, 256], lyrics_dim)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, audio_2d, lyrics):
        mu_a, logvar_a = self.audio_encoder(audio_2d)
        mu_l, logvar_l = self.lyrics_encoder(lyrics)
        
        z_a = self.reparameterize(mu_a, logvar_a)
        z_l = self.reparameterize(mu_l, logvar_l)
        
        recon_a = self.audio_decoder(z_a)
        recon_l = self.lyrics_decoder(z_l)
        
        mu = torch.cat([mu_a, mu_l], dim=1)
        logvar = torch.cat([logvar_a, logvar_l], dim=1)
        
        return recon_a, recon_l, mu, logvar

    def loss_function(self, recon_a, recon_l, audio_2d, lyrics, mu, logvar):
        recon_loss_a = F.mse_loss(recon_a, audio_2d)
        recon_loss_l = F.mse_loss(recon_l, lyrics)
        recon_loss = recon_loss_a + recon_loss_l
        kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        return recon_loss + self.beta * kl_loss, recon_loss, kl_loss

    def get_latent(self, audio_2d, lyrics):
        mu_a, _ = self.audio_encoder(audio_2d)
        mu_l, _ = self.lyrics_encoder(lyrics)
        return torch.cat([mu_a, mu_l], dim=1)
