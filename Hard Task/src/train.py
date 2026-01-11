"""
Training script for CVAE model.
"""

import torch
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from pathlib import Path
import json
from tqdm import tqdm
from typing import Dict, Optional

from config import Config, get_default_config
from dataset import create_dataloaders
from vae import create_cvae


class Trainer:
    """Trainer class for CVAE."""
    
    def __init__(self, config: Config):
        """
        Initialize trainer.
        
        Args:
            config: Configuration object
        """
        self.config = config
        self.device = torch.device(config.training.device)
        
        # Set random seed
        torch.manual_seed(config.seed)
        np.random.seed(config.seed)
        
        # Create directories
        self._create_directories()
        
        # Create dataloaders
        print("Creating dataloaders...")
        self.train_loader, self.val_loader, self.test_loader = create_dataloaders(
            config.paths.data_dir,
            config.training.batch_size,
            config.training.num_workers,
            config.audio.__dict__,
            config.lyrics.__dict__
        )
        
        # Get number of genres
        num_genres = self.train_loader.dataset.num_genres
        
        # Create model
        print("Creating model...")
        self.model = create_cvae(
            config.audio.__dict__,
            config.lyrics.__dict__,
            config.model.__dict__,
            num_genres
        ).to(self.device)
        
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        
        # Create optimizer
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=config.training.learning_rate,
            weight_decay=config.training.weight_decay
        )
        
        # Create learning rate scheduler
        if config.training.use_scheduler:
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='min',
                patience=config.training.scheduler_patience,
                factor=config.training.scheduler_factor
            )
        else:
            self.scheduler = None
            
        # TensorBoard writer
        self.writer = SummaryWriter(config.paths.tensorboard_dir)
        
        # Training state
        self.current_epoch = 0
        self.best_val_loss = float('inf')
        self.epochs_without_improvement = 0
        
    def _create_directories(self):
        """Create necessary directories."""
        Path(self.config.paths.checkpoint_dir).mkdir(parents=True, exist_ok=True)
        Path(self.config.paths.tensorboard_dir).mkdir(parents=True, exist_ok=True)
        Path(self.config.paths.results_dir).mkdir(parents=True, exist_ok=True)
        
    def _get_kl_weight(self, epoch: int) -> float:
        """
        Get KL divergence weight with annealing.
        
        Args:
            epoch: Current epoch
            
        Returns:
            KL weight
        """
        if not self.config.training.kl_annealing:
            return self.config.training.kl_weight
            
        # Linear annealing
        if epoch < self.config.training.kl_annealing_epochs:
            return self.config.training.kl_weight * (epoch / self.config.training.kl_annealing_epochs)
        else:
            return self.config.training.kl_weight
            
    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """
        Train for one epoch.
        
        Args:
            epoch: Current epoch number
            
        Returns:
            Dictionary of average losses
        """
        self.model.train()
        
        total_loss = 0.0
        total_recon_loss = 0.0
        total_kl_loss = 0.0
        
        kl_weight = self._get_kl_weight(epoch)
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch}')
        
        for batch_idx, batch in enumerate(pbar):
            # Move to device
            audio = batch['audio'].to(self.device)
            lyrics = batch['lyrics'].to(self.device)
            genre = batch['genre'].to(self.device)
            valence = batch['valence'].to(self.device)
            arousal = batch['arousal'].to(self.device)
            
            # Forward pass
            outputs = self.model(audio, lyrics, genre, valence, arousal)
            
            # Compute loss
            losses = self.model.loss_function(
                audio, lyrics,
                outputs['audio_recon'], outputs['lyrics_recon'],
                outputs['mu'], outputs['logvar'],
                kl_weight
            )
            
            # Backward pass
            self.optimizer.zero_grad()
            losses['loss'].backward()
            self.optimizer.step()
            
            # Accumulate losses
            total_loss += losses['loss'].item()
            total_recon_loss += losses['recon_loss'].item()
            total_kl_loss += losses['kl_loss'].item()
            
            # Update progress bar
            pbar.set_postfix({
                'loss': losses['loss'].item(),
                'recon': losses['recon_loss'].item(),
                'kl': losses['kl_loss'].item()
            })
            
            # Log to TensorBoard
            if batch_idx % self.config.training.log_every == 0:
                global_step = epoch * len(self.train_loader) + batch_idx
                self.writer.add_scalar('train/loss', losses['loss'].item(), global_step)
                self.writer.add_scalar('train/recon_loss', losses['recon_loss'].item(), global_step)
                self.writer.add_scalar('train/kl_loss', losses['kl_loss'].item(), global_step)
                
        # Average losses
        avg_loss = total_loss / len(self.train_loader)
        avg_recon_loss = total_recon_loss / len(self.train_loader)
        avg_kl_loss = total_kl_loss / len(self.train_loader)
        
        return {
            'loss': avg_loss,
            'recon_loss': avg_recon_loss,
            'kl_loss': avg_kl_loss
        }
        
    def validate(self, epoch: int) -> Dict[str, float]:
        """
        Validate the model.
        
        Args:
            epoch: Current epoch number
            
        Returns:
            Dictionary of average validation losses
        """
        self.model.eval()
        
        total_loss = 0.0
        total_recon_loss = 0.0
        total_kl_loss = 0.0
        
        kl_weight = self._get_kl_weight(epoch)
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc='Validation'):
                # Move to device
                audio = batch['audio'].to(self.device)
                lyrics = batch['lyrics'].to(self.device)
                genre = batch['genre'].to(self.device)
                valence = batch['valence'].to(self.device)
                arousal = batch['arousal'].to(self.device)
                
                # Forward pass
                outputs = self.model(audio, lyrics, genre, valence, arousal)
                
                # Compute loss
                losses = self.model.loss_function(
                    audio, lyrics,
                    outputs['audio_recon'], outputs['lyrics_recon'],
                    outputs['mu'], outputs['logvar'],
                    kl_weight
                )
                
                # Accumulate losses
                total_loss += losses['loss'].item()
                total_recon_loss += losses['recon_loss'].item()
                total_kl_loss += losses['kl_loss'].item()
                
        # Average losses
        avg_loss = total_loss / len(self.val_loader)
        avg_recon_loss = total_recon_loss / len(self.val_loader)
        avg_kl_loss = total_kl_loss / len(self.val_loader)
        
        # Log to TensorBoard
        self.writer.add_scalar('val/loss', avg_loss, epoch)
        self.writer.add_scalar('val/recon_loss', avg_recon_loss, epoch)
        self.writer.add_scalar('val/kl_loss', avg_kl_loss, epoch)
        
        return {
            'loss': avg_loss,
            'recon_loss': avg_recon_loss,
            'kl_loss': avg_kl_loss
        }
        
    def save_checkpoint(self, epoch: int, is_best: bool = False):
        """
        Save model checkpoint.
        
        Args:
            epoch: Current epoch
            is_best: Whether this is the best model so far
        """
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_loss': self.best_val_loss,
            'config': self.config.__dict__
        }
        
        # Save regular checkpoint
        checkpoint_path = Path(self.config.paths.checkpoint_dir) / f'checkpoint_epoch_{epoch}.pt'
        torch.save(checkpoint, checkpoint_path)
        
        # Save best model
        if is_best:
            best_path = Path(self.config.paths.checkpoint_dir) / 'best_model.pt'
            torch.save(checkpoint, best_path)
            print(f"Saved best model with validation loss: {self.best_val_loss:.4f}")
            
    def train(self):
        """Main training loop."""
        print("Starting training...")
        print(f"Training for {self.config.training.num_epochs} epochs")
        
        for epoch in range(1, self.config.training.num_epochs + 1):
            self.current_epoch = epoch
            
            # Train
            train_losses = self.train_epoch(epoch)
            
            # Validate
            val_losses = self.validate(epoch)
            
            # Print epoch summary
            print(f"\nEpoch {epoch}/{self.config.training.num_epochs}")
            print(f"Train Loss: {train_losses['loss']:.4f} | Val Loss: {val_losses['loss']:.4f}")
            print(f"Train Recon: {train_losses['recon_loss']:.4f} | Val Recon: {val_losses['recon_loss']:.4f}")
            print(f"Train KL: {train_losses['kl_loss']:.4f} | Val KL: {val_losses['kl_loss']:.4f}")
            
            # Learning rate scheduling
            if self.scheduler is not None:
                self.scheduler.step(val_losses['loss'])
                current_lr = self.optimizer.param_groups[0]['lr']
                self.writer.add_scalar('train/learning_rate', current_lr, epoch)
                
            # Check for improvement
            if val_losses['loss'] < self.best_val_loss:
                self.best_val_loss = val_losses['loss']
                self.epochs_without_improvement = 0
                self.save_checkpoint(epoch, is_best=True)
            else:
                self.epochs_without_improvement += 1
                
            # Save periodic checkpoint
            if epoch % self.config.training.save_every == 0:
                self.save_checkpoint(epoch, is_best=False)
                
            # Early stopping
            if self.epochs_without_improvement >= self.config.training.early_stopping_patience:
                print(f"\nEarly stopping triggered after {epoch} epochs")
                break
                
        print("\nTraining complete!")
        self.writer.close()


def main():
    """Main function."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Train CVAE model')
    parser.add_argument('--config', type=str, default=None,
                       help='Path to config file (JSON)')
    parser.add_argument('--data_dir', type=str, default='data',
                       help='Data directory')
    parser.add_argument('--epochs', type=int, default=None,
                       help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=None,
                       help='Batch size')
    parser.add_argument('--latent_dim', type=int, default=None,
                       help='Latent dimension')
    parser.add_argument('--beta', type=float, default=None,
                       help='Beta parameter for Beta-VAE')
    
    args = parser.parse_args()
    
    # Load config
    if args.config:
        from config import load_config_from_file
        config = load_config_from_file(args.config)
    else:
        config = get_default_config()
        
    # Override with command line arguments
    if args.data_dir:
        config.paths.data_dir = args.data_dir
    if args.epochs:
        config.training.num_epochs = args.epochs
    if args.batch_size:
        config.training.batch_size = args.batch_size
    if args.latent_dim:
        config.model.latent_dim = args.latent_dim
    if args.beta:
        config.model.beta = args.beta
        
    # Create trainer and train
    trainer = Trainer(config)
    trainer.train()


if __name__ == '__main__':
    main()
