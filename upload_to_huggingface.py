"""
Upload Fraud Detection Model to Hugging Face
Customized for your project structure
"""

from huggingface_hub import HfApi, create_repo
import os

# ============================================================================
# CONFIGURATION - UPDATE THESE
# ============================================================================

USERNAME = "developerPratik"  # Replace with your Hugging Face username
MODEL_NAME = "credit-card-fraud-detector"
SPACE_NAME = "fraud-detector-demo"

# ============================================================================
# Setup
# ============================================================================

MODEL_REPO = f"{USERNAME}/{MODEL_NAME}"
SPACE_REPO = f"{USERNAME}/{SPACE_NAME}"

print("="*80)
print("🤗 UPLOADING TO HUGGING FACE")
print("="*80)
print(f"\nModel Repository: {MODEL_REPO}")
print(f"Space Repository: {SPACE_REPO}")
print()

# Initialize API
api = HfApi()

# ============================================================================
# STEP 1: Upload Model to Hub
# ============================================================================

print("📦 STEP 1: Uploading Model to Hugging Face Hub")
print("-"*80)

try:
    # Create model repository
    print(f"Creating repository: {MODEL_REPO}...")
    create_repo(MODEL_REPO, repo_type="model", exist_ok=True)
    print("✓ Repository created")
    
    # Files to upload for model
    model_files = [
        "fraud_model.pkl",
        "fraud_detection_realtime.py",
        "fraud_api.py",
        "requirements.txt",
        "feature_importance.png"
    ]
    
    # Upload README (Model Card)
    print("\nUploading README.md...")
    api.upload_file(
        path_or_fileobj="Readme.md",  # Your file
        path_in_repo="README.md",     # HF expects README.md
        repo_id=MODEL_REPO,
        repo_type="model"
    )
    print("✓ README.md uploaded")
    
    # Upload other files
    print("\nUploading model files...")
    for file in model_files:
        if os.path.exists(file):
            print(f"  Uploading {file}...", end=" ")
            api.upload_file(
                path_or_fileobj=file,
                path_in_repo=file,
                repo_id=MODEL_REPO,
                repo_type="model"
            )
            print("✓")
        else:
            print(f"  ⚠️  {file} not found, skipping...")
    
    print(f"\n✅ Model uploaded successfully!")
    print(f"🔗 https://huggingface.co/{MODEL_REPO}")
    
except Exception as e:
    print(f"\n❌ Error uploading model: {e}")
    print("Please check your authentication: huggingface-cli login")

# ============================================================================
# STEP 2: Create Gradio Space
# ============================================================================

print("\n" + "="*80)
print("🚀 STEP 2: Creating Gradio Space (Interactive Demo)")
print("-"*80)

try:
    # Create space
    print(f"Creating Space: {SPACE_REPO}...")
    create_repo(
        SPACE_REPO,
        repo_type="space",
        space_sdk="gradio",
        exist_ok=True
    )
    print("✓ Space created")
    
    # Upload Space files
    space_files = [
        ("app.py", "app.py"),
        ("fraud_model.pkl", "fraud_model.pkl"),
        ("requirements.txt", "requirements.txt")  # Will use the gradio one
    ]
    
    print("\nUploading Space files...")
    for local_file, remote_file in space_files:
        if os.path.exists(local_file):
            print(f"  Uploading {local_file}...", end=" ")
            api.upload_file(
                path_or_fileobj=local_file,
                path_in_repo=remote_file,
                repo_id=SPACE_REPO,
                repo_type="space"
            )
            print("✓")
        else:
            print(f"  ⚠️  {local_file} not found, skipping...")
    
    print(f"\n✅ Space created successfully!")
    print(f"🔗 https://huggingface.co/spaces/{SPACE_REPO}")
    print("\n⏳ Building... (this takes 1-2 minutes)")
    
except Exception as e:
    print(f"\n❌ Error creating Space: {e}")

# ============================================================================
# Summary
# ============================================================================

print("\n" + "="*80)
print("🎉 UPLOAD COMPLETE!")
print("="*80)

print("\n📦 Your Resources:")
print(f"  • Model Hub: https://huggingface.co/{MODEL_REPO}")
print(f"  • Live Demo: https://huggingface.co/spaces/{SPACE_REPO}")

print("\n📝 Next Steps:")
print("  1. Visit the model page and verify files uploaded correctly")
print("  2. Wait for Space to build (check build logs if needed)")
print("  3. Test the live demo with sample transactions")
print("  4. Edit README.md on HF to update YOUR_USERNAME placeholders")

print("\n🔧 Update README placeholders:")
print(f"  Find: YOUR_USERNAME")
print(f"  Replace: {USERNAME}")

print("\n💡 Pro Tips:")
print("  • Star your own repo to boost visibility")
print("  • Share on Twitter/LinkedIn with #HuggingFace")
print("  • Add tags: fraud-detection, finance, machine-learning")
print("  • Upload example images/screenshots")

print("\n✨ Happy sharing!")
print("="*80 + "\n")