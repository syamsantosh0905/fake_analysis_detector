import os
from pathlib import Path

def find_model_files(root_dir="."):
    """Find all model files in the project"""
    print("🔍 Searching for model files...\n")
    
    model_extensions = ['.pt', '.pth', '.pkl', '.h5', '.joblib']
    found_models = []
    
    for root, dirs, files in os.walk(root_dir):
        # Skip common directories to ignore
        if any(skip in root for skip in ['venv', 'env', '__pycache__', '.git', 'node_modules']):
            continue
            
        for file in files:
            if any(file.endswith(ext) for ext in model_extensions):
                full_path = os.path.join(root, file)
                size_mb = os.path.getsize(full_path) / (1024 * 1024)
                found_models.append({
                    'file': file,
                    'path': full_path,
                    'size': f"{size_mb:.2f} MB"
                })
    
    if not found_models:
        print("❌ No model files found!")
        return
    
    print("✅ Found the following model files:\n")
    for i, model in enumerate(found_models, 1):
        print(f"{i}. {model['file']}")
        print(f"   Path: {model['path']}")
        print(f"   Size: {model['size']}\n")
    
    print("\n📋 Copy these paths to config.py:\n")
    print("# Suggested configuration based on found files:")
    
    for model in found_models:
        file_name = model['file']
        path = model['path'].replace('\\', '/')
        
        if 'resnet' in file_name.lower() or 'face' in file_name.lower():
            print(f"IMAGE_MODEL_PATH = '{path}'  # For image & video detection")
        elif 'distilbert' in file_name.lower() or 'news' in file_name.lower():
            print(f"TEXT_MODEL_PATH = '{path}'  # For fake news detection")
        elif 'review' in file_name.lower():
            print(f"REVIEW_MODEL_PATH = '{path}'  # For fake review detection")
        else:
            print(f"# {file_name}: '{path}'")

if __name__ == "__main__":
    print("=" * 60)
    print("Model Path Finder for Deepfake Detection Suite")
    print("=" * 60 + "\n")
    find_model_files()
    print("\n" + "=" * 60)
    print("Run this command to update paths:")
    print("1. Copy the suggested paths above")
    print("2. Update the paths in config.py (lines 2-10)")
    print("3. Restart the Streamlit app")
    print("=" * 60)
