import torch
from diffusers import DDPMPipeline
from PIL import Image

def generate_unconditional_face():
    """
    Uses Hugging Face's native pipeline to generate a face from random noise.
    (Note: Uses DDPM, Hugging Face's modern successor to standard GANs).
    """
    print("Loading Hugging Face DDPM model...")
    model_id = "google/ddpm-celebahq-256"
    
    # Load the pipeline
    pipeline = DDPMPipeline.from_pretrained(model_id)
    
    # Move to GPU if available for significantly faster generation
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    pipeline.to(device)
    
    print("Generating image from noise... (This may take a moment)")
    # Generate the image
    image = pipeline().images[0]
    
    # Save the result
    output_name = "hf_generated_face.png"
    image.save(output_name)
    print(f"Success! Image saved as '{output_name}'.")


def run_anime_gan_style_transfer(input_image_path):
    """
    Runs a true GAN (AnimeGANv2) to stylize an existing image.
    Weights are pulled via PyTorch Hub.
    """
    print("Loading AnimeGANv2...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    try:
        # Load the official model and the image translation helper
        model = torch.hub.load("bryandlee/animegan2-pytorch:main", "generator", device=device).to(device)
        face2paint = torch.hub.load("bryandlee/animegan2-pytorch:main", "face2paint", device=device)
        
        # Open your input image
        print(f"Processing '{input_image_path}'...")
        img = Image.open(input_image_path).convert("RGB")
        
        # Pass the image through the GAN
        out = face2paint(model, img)
        
        # Save the result
        output_name = "anime_style_output.png"
        out.save(output_name)
        print(f"Success! Image saved as '{output_name}'.")
        
    except FileNotFoundError:
         print(f"Error: Could not find the image '{input_image_path}'. Please provide a valid path.")


if __name__ == "__main__":
    print("--- Hugging Face Image Generation ---")
    print("1. Generate a random face from noise (DDPM)")
    print("2. Stylize a photo into Anime (AnimeGANv2)")
    
    choice = input("Enter 1 or 2: ")
    
    if choice == '1':
        generate_unconditional_face()
    elif choice == '2':
        image_path = input("Enter the path to your input image (e.g., photo.jpg): ")
        run_anime_gan_style_transfer(image_path)
    else:
        print("Invalid choice.")