
import torch
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

try:
    from config import config
    from vae import create_model, vae_loss
    print("Imports successful (torch, config, vae)")
except ImportError as e:
    print(f"Import failed: {e}")
    sys.exit(1)

def test_vae():
    print("Testing VAE logic...")
    device = torch.device('cpu') # Use CPU for simple test to avoid CUDA unexpected issues
    input_dim = 100
    batch_size = 5
    
    model = create_model('vae', input_dim, latent_dim=10).to(device)
    data = torch.randn(batch_size, input_dim).to(device)
    
    output = model(data)
    
    # Check shapes
    assert output['recon'].shape == data.shape
    assert output['z'].shape == (batch_size, 10)
    
    # Check loss
    loss = vae_loss(data, output['recon'], output['mu'], output['logvar'])
    print(f"VAE forward pass successful. Loss: {loss['loss'].item():.4f}")

if __name__ == "__main__":
    try:
        test_vae()
        print("Minimal verification passed!")
    except Exception as e:
        print(f"Verification failed: {e}")
        import traceback
        traceback.print_exc()
