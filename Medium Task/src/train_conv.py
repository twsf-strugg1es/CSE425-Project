import torch
from tqdm import tqdm
import numpy as np
from config import config
from dataset import get_dataloader
from vae import ConvMultiModalVAE
from sklearn.cluster import KMeans, AgglomerativeClustering
from evaluation import evaluate_clustering, save_metrics
from visualize import plot_latent_space, plot_training_history

def train_conv_vae(model, loader, epochs=config.epochs):
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    losses = {'total': [], 'recon': [], 'kl': []}
    
    model.train()
    for epoch in range(epochs):
        epoch_losses = []
        for batch, _ in tqdm(loader, desc=f"Epoch {epoch+1}/{epochs}"):
            audio_2d = batch['audio_2d'].to(config.device)
            lyrics = torch.FloatTensor(batch['lyrics']).to(config.device)
            
            optimizer.zero_grad()
            recon_a, recon_l, mu, logvar = model(audio_2d, lyrics)
            loss, r_loss, kl_loss = model.loss_function(recon_a, recon_l, audio_2d, lyrics, mu, logvar)
            
            loss.backward()
            optimizer.step()
            epoch_losses.append([loss.item(), r_loss.item(), kl_loss.item()])
            
        avg_losses = np.mean(epoch_losses, axis=0)
        losses['total'].append(avg_losses[0])
        losses['recon'].append(avg_losses[1])
        losses['kl'].append(avg_losses[2])
        
    return losses

def run_conv_pipeline():
    print("Initializing Conv-VAE components...")
    loader = get_dataloader(use_2d=True)
    
    sample_batch, _ = next(iter(loader))
    lyrics_dim = sample_batch['lyrics'].shape[1]
    
    model = ConvMultiModalVAE(lyrics_dim=lyrics_dim).to(config.device)
    
    print(f"Starting Conv-VAE training on {config.device}...")
    history = train_conv_vae(model, loader)
    plot_training_history(history, config.results_dir / "training_history_conv.png")
    
    print("Extracting latent representations...")
    model.eval()
    latents, true_labels = [], []
    with torch.no_grad():
        for batch, label in loader:
            audio_2d = batch['audio_2d'].to(config.device)
            lyrics = torch.FloatTensor(batch['lyrics']).to(config.device)
            z = model.get_latent(audio_2d, lyrics)
            latents.append(z.cpu().numpy())
            true_labels.append(label.numpy())
            
    latents = np.concatenate(latents)
    true_labels = np.concatenate(true_labels)
    
    print("Running clustering (K-Means and Agglomerative only for speed)...")
    kmeans = KMeans(n_clusters=config.n_clusters, random_state=42)
    agglomerative = AgglomerativeClustering(n_clusters=config.n_clusters)
    
    results = {
        'kmeans': kmeans.fit_predict(latents),
        'agglomerative': agglomerative.fit_predict(latents)
    }
    
    print("Evaluating results...")
    all_metrics = {}
    for name, preds in results.items():
        all_metrics[name] = evaluate_clustering(latents, preds, true_labels)
        plot_latent_space(latents, preds, config.viz_dir / f"latent_{name}_conv.png")
        
    save_metrics(all_metrics, config.results_dir / "clustering_metrics_conv.csv")
    torch.save(model.state_dict(), config.model_dir / "conv_vae_model.pth")
    print("Conv-VAE pipeline complete!")

if __name__ == "__main__":
    run_conv_pipeline()
