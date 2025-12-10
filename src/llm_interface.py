"""
LLM client setup for future LLM-based text generation.

Currently unused in v1 (which uses templates).
v2 will replace templates with LLM generation conditioned on action labels.

Reads from .env file: AZURE_OPENAI_API_KEY and AZURE_OPENAI_ENDPOINT.
"""

import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


# ============================================================
# LLM Client Setup
# ============================================================

def get_azure_api_version(deployment_name: str) -> str:
    """
    Get the correct API version for a given Azure deployment.
    
    Azure deployments require specific API versions. This maps
    deployment names to their required API versions.
    """
    # Deployment-specific API versions
    DEPLOYMENT_API_VERSIONS = {
        "o4-mini": "2025-03-01-preview",
        "gpt-4.1-mini": "2025-03-01-preview",
        "gpt-4o-mini": "2024-12-01-preview",
        "gpt-4o": "2024-12-01-preview",
        "gpt-4": "2024-12-01-preview",
    }
    
    # Check if deployment has a specific version
    if deployment_name in DEPLOYMENT_API_VERSIONS:
        return DEPLOYMENT_API_VERSIONS[deployment_name]
    
    # Check environment variable override
    env_version = os.getenv("AZURE_OPENAI_API_VERSION")
    if env_version:
        return env_version
    
    # Default fallback
    return "2024-12-01-preview"


def get_llm_client():
    """
    Initialize LLM client with proper error handling.
    Raises clear errors if API is not configured.
    """
    backend = os.getenv("LLM_BACKEND", "").lower()
    
    if not backend:
        raise ValueError(
            "❌ LLM_BACKEND not set!\n\n"
            "Please configure your .env file:\n"
            "  1. Copy template: cp env.template .env\n"
            "  2. Set LLM_BACKEND=openai (or azure)\n"
            "  3. Add your API key\n\n"
            "See ENV_SETUP_GUIDE.md for details."
        )
    
    try:
        if backend == "azure":
            from openai import AzureOpenAI
            
            api_key = os.environ.get("AZURE_OPENAI_API_KEY")
            endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT")
            deployment = os.environ.get("AZURE_OPENAI_DEPLOYMENT", "gpt-4o-mini")
            
            if not api_key:
                raise ValueError("AZURE_OPENAI_API_KEY not set in .env file")
            if not endpoint:
                raise ValueError("AZURE_OPENAI_ENDPOINT not set in .env file")
            
            # Get the correct API version for this deployment
            api_version = get_azure_api_version(deployment)
            
            return AzureOpenAI(
                api_key=api_key,
                azure_endpoint=endpoint,
                api_version=api_version,
            )
        
        elif backend == "openai":
            from openai import OpenAI
            
            api_key = os.environ.get("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OPENAI_API_KEY not set in .env file")
            
            base = os.getenv("OPENAI_API_BASE") or None
            return OpenAI(api_key=api_key, base_url=base)
        
        else:
            raise ValueError(
                f"❌ Invalid LLM_BACKEND: '{backend}'\n\n"
                "Valid options: 'openai' or 'azure'\n"
                "Update your .env file with: LLM_BACKEND=openai"
            )
    
    except ImportError as e:
        raise ImportError(
            f"❌ Failed to import OpenAI library: {e}\n\n"
            "Please install requirements:\n"
            "  pip install -r requirements.txt"
        )


def get_deployment_name():
    """Get the model deployment name based on backend."""
    backend = os.getenv("LLM_BACKEND", "").lower()
    
    if backend == "azure":
        deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT")
        if not deployment:
            raise ValueError("AZURE_OPENAI_DEPLOYMENT not set in .env file")
        return deployment
    elif backend == "openai":
        model = os.getenv("OPENAI_MODEL")
        if not model:
            raise ValueError("OPENAI_MODEL not set in .env file (e.g., gpt-4o-mini)")
        return model
    else:
        raise ValueError(f"Invalid LLM_BACKEND: '{backend}'")


# ============================================================
# Optional: Initialize client (commented out for v1)
# ============================================================

# Uncomment for v2 when LLM generation is needed:
# try:
#     client = get_llm_client()
#     evaluator_client = get_llm_client()  # Same client for evaluation
#     DEPLOYMENT = get_deployment_name()
#     print(f"✓ LLM Client initialized: {os.getenv('LLM_BACKEND')} - {DEPLOYMENT}")
# except Exception as e:
#     print(f"\n{'='*70}")
#     print("ERROR: Failed to initialize LLM client")
#     print(f"{'='*70}")
#     print(str(e))
#     print(f"{'='*70}\n")
#     raise

