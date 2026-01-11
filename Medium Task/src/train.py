import torch
from tqdm import tqdm
import numpy as np
from config import config
from dataset import get_dataloader
from vae import MultiModalVAE
from clustering import ClusteringPipeline
from evaluation import evaluate_clustering, save_metrics
from visualize import plot_latent_space, plot_training_history

def train_vae(model, loader, epochs=config.epochs):
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    losses = {'total': [], 'recon': [], 'kl': []}
    
    model.train()
    for epoch in range(epochs):
        epoch_losses = []
        for feat, _ in tqdm(loader, desc=f"Epoch {epoch+1}/{epochs}"):
            feat = feat.to(config.device)
            optimizer.zero_grad()
            
            recon, mu, logvar = model(feat)
            loss, r_loss, kl_loss = model.loss_function(recon, feat, mu, logvar)
            
            loss.backward()
            optimizer.step()
            epoch_losses.append([loss.item(), r_loss.item(), kl_loss.item()])
            
        avg_losses = np.mean(epoch_losses, axis=0)
        losses['total'].append(avg_losses[0])
        losses['recon'].append(avg_losses[1])
        losses['kl'].append(avg_losses[2])
        
    return losses

def run_pipeline():
    print("Initializing components...")
    loader = get_dataloader()
    input_dim = next(iter(loader))[0].shape[1]
    model = MultiModalVAE(input_dim).to(config.device)
    
    print(f"Starting training on {config.device}...")
    history = train_vae(model, loader)
    plot_training_history(history, config.results_dir / "training_history.png")
    
    print("Extracting latent representations...")
    model.eval()
    latents, true_labels = [], []
    with torch.no_grad():
        for feat, label in loader:
            z = model.get_latent(feat.to(config.device))
            latents.append(z.cpu().numpy())
            true_labels.append(label.numpy())
            
    latents = np.concatenate(latents)
    true_labels = np.concatenate(true_labels)
    
    print("Running clustering...")
    clustering = ClusteringPipeline(n_clusters=config.n_clusters)
    results = clustering.run_all(latents)
    
    print("Evaluating results...")
    all_metrics = {}
    for name, preds in results.items():
        all_metrics[name] = evaluate_clustering(latents, preds, true_labels)
        plot_latent_space(latents, preds, config.viz_dir / f"latent_{name}.png")
        
    save_metrics(all_metrics, config.results_dir / "clustering_metrics.csv")
    torch.save(model.state_dict(), config.model_dir / "vae_model.pth")
    print("Pipeline complete! Check results/ directory.")

if __name__ == "__main__":
    run_pipeline()
