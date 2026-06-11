# -*- coding: utf-8 -*-
"""
Download all required models for the project
"""

import os
import sys

# Models to download
MODELS = {
    "ChatGLM3-6b (LLM)": {
        "model_id": "THUDM/chatglm3-6b",
        "local_path": "./model/model_weight",
        "size": "~12GB"
    },
    "RoBERTa-base (RAG)": {
        "model_id": "FacebookAI/roberta-base",
        "local_path": "./roberta",
        "size": "~500MB"
    },
    "BLIP (Multimodal)": {
        "model_id": "Salesforce/blip-image-captioning-large",
        "local_path": "./blip_file",
        "size": "~1.5GB"
    },
    "mT5-small (Summary)": {
        "model_id": "google/mt5-small",
        "local_path": "./mt5_small",
        "size": "~1.2GB"
    }
}


def download_model(model_id, local_path, use_auth_token=None):
    """Download model from HuggingFace"""
    from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM, AutoModelForSeq2SeqLM, BlipProcessor, BlipForConditionalGeneration

    print(f"\n{'='*60}")
    print(f"Downloading: {model_id}")
    print(f"Saving to: {local_path}")
    print(f"{'='*60}")

    # Create directory
    os.makedirs(local_path, exist_ok=True)

    # Determine model type and download
    model_id_lower = model_id.lower()

    try:
        if "chatglm" in model_id_lower:
            # ChatGLM model
            print("Downloading tokenizer...")
            tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
            tokenizer.save_pretrained(local_path)

            print("Downloading model (this may take a while)...")
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                trust_remote_code=True,
                torch_dtype="auto"
            )
            model.save_pretrained(local_path)

        elif "blip" in model_id_lower:
            # BLIP model
            print("Downloading processor...")
            processor = BlipProcessor.from_pretrained(model_id)
            processor.save_pretrained(local_path)

            print("Downloading model...")
            model = BlipForConditionalGeneration.from_pretrained(model_id)
            model.save_pretrained(local_path)

        elif "mt5" in model_id_lower:
            # mT5 model
            print("Downloading tokenizer...")
            tokenizer = AutoTokenizer.from_pretrained(model_id)
            tokenizer.save_pretrained(local_path)

            print("Downloading model...")
            model = AutoModelForSeq2SeqLM.from_pretrained(model_id)
            model.save_pretrained(local_path)

        elif "roberta" in model_id_lower:
            # RoBERTa model
            print("Downloading tokenizer...")
            tokenizer = AutoTokenizer.from_pretrained(model_id)
            tokenizer.save_pretrained(local_path)

            print("Downloading model...")
            model = AutoModel.from_pretrained(model_id)
            model.save_pretrained(local_path)
        else:
            # Generic model
            print("Downloading tokenizer...")
            tokenizer = AutoTokenizer.from_pretrained(model_id)
            tokenizer.save_pretrained(local_path)

            print("Downloading model...")
            model = AutoModel.from_pretrained(model_id)
            model.save_pretrained(local_path)

        print(f"\n[SUCCESS] Model saved to {local_path}")
        return True

    except Exception as e:
        print(f"\n[ERROR] Failed to download: {e}")
        return False


def main():
    print("="*60)
    print("       Model Download Script")
    print("="*60)

    print("\nModels to download:")
    total_size = 0
    for name, info in MODELS.items():
        print(f"  - {name}: {info['size']}")

    print("\nTotal download size: ~15GB")
    print("This may take 30-60 minutes depending on your network.\n")

    # Check if transformers is installed
    try:
        import transformers
        print(f"Transformers version: {transformers.__version__}")
    except ImportError:
        print("[ERROR] transformers not installed. Run: pip install transformers")
        return

    # Check if torch is installed
    try:
        import torch
        print(f"PyTorch version: {torch.__version__}")
    except ImportError:
        print("[ERROR] torch not installed. Run: pip install torch")
        return

    print("\n" + "="*60)
    print("Starting downloads...")
    print("="*60)

    results = {}
    for name, info in MODELS.items():
        success = download_model(info["model_id"], info["local_path"])
        results[name] = "OK" if success else "FAILED"

    # Summary
    print("\n" + "="*60)
    print("Download Summary")
    print("="*60)
    for name, status in results.items():
        icon = "[OK]" if status == "OK" else "[FAILED]"
        print(f"  {icon} {name}")

    print("\nDone!")


if __name__ == "__main__":
    main()
