"""
BentoML service for serving recommendation models.
Automatically detects available models and serves them appropriately.
"""

from __future__ import annotations

import logging
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import pickle
import torch

import bentoml
from pydantic import BaseModel

# --------------------------------------------------------------------------------------
# Import path tweak: allow `training.models.*` imports.
# --------------------------------------------------------------------------------------
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# --------------------------------------------------------------------------------------
# Logging
# --------------------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------------------
# Template arguments
# --------------------------------------------------------------------------------------
class ServiceArgs(BaseModel):
    models_dir: str = "models"
    preprocessed_dir: str = "preprocessed_data"

args = bentoml.use_arguments(ServiceArgs)

# --------------------------------------------------------------------------------------
# Core recommendation implementation
# --------------------------------------------------------------------------------------
class RecommenderCore:
    """Core class encapsulating model loading and inference logic."""

    def __init__(self):
        # Directories
        self.models_dir = Path(args.models_dir)
        self.preprocessed_dir = Path(args.preprocessed_dir)

        # Model availability flags
        self.has_baseline = False
        self.has_neural = False
        self.has_ensemble = False

        # Model instances / configs
        self.baseline_model = None
        self.neural_model = None
        self.ensemble_config = None

        # Preprocessor data
        self.label_encoders = None
        self.product_map = None
        self.locale_map = None

        # Load artifacts
        self._load_models()

    # ---------------------------- Loading & Preprocess ----------------------------
    def _load_models(self):
        """Load all available models and preprocessors."""
        logger.info("Loading models and preprocessors...")

        # Load preprocessor data
        try:
            with open(self.preprocessed_dir / "label_encoders.pkl", "rb") as f:
                self.label_encoders = pickle.load(f)
            with open(self.preprocessed_dir / "product_map.pkl", "rb") as f:
                self.product_map = pickle.load(f)
            with open(self.preprocessed_dir / "locale_map.pkl", "rb") as f:
                self.locale_map = pickle.load(f)
            logger.info("✓ Loaded preprocessor data")
        except Exception as e:
            logger.error(f"Failed to load preprocessor data: {e}")
            raise RuntimeError("Preprocessor data not found. Please run training first.")

        # Try to load baseline model
        baseline_path = self.models_dir / "baseline_model.pkl"
        if baseline_path.exists():
            try:
                from training.models.baseline_model import BaselineRecommender

                self.baseline_model = BaselineRecommender()
                self.baseline_model.load(str(baseline_path))
                self.has_baseline = True
                logger.info("✓ Loaded baseline model")
            except Exception as e:
                logger.warning(f"Failed to load baseline model: {e}")

        # Try to load neural model
        neural_path = self.models_dir / "neural_model.pth"
        if neural_path.exists():
            try:
                from training.models.neural_model import GRU4Rec

                checkpoint = torch.load(neural_path, map_location="cpu")
                config = checkpoint["model_config"]
                self.neural_model = GRU4Rec(
                    vocab_size=checkpoint["vocab_size"],
                    embed_dim=config["embed_dim"],
                    hidden_dim=config["hidden_dim"],
                    n_layers=config["n_layers"],
                    n_locales=checkpoint["n_locales"],
                )
                self.neural_model.load_state_dict(checkpoint["model_state_dict"])
                self.neural_model.eval()
                self.has_neural = True
                logger.info("✓ Loaded neural model")
            except Exception as e:
                logger.warning(f"Failed to load neural model: {e}")

        # Try to load ensemble config
        ensemble_path = self.models_dir / "ensemble_config.json"
        if ensemble_path.exists() and self.has_baseline and self.has_neural:
            try:
                import json

                with open(ensemble_path, "r") as f:
                    self.ensemble_config = json.load(f)
                self.has_ensemble = True
                logger.info("✓ Loaded ensemble config")
            except Exception as e:
                logger.warning(f"Failed to load ensemble config: {e}")

        # Check at least one model is available
        if not (self.has_baseline or self.has_neural):
            raise RuntimeError("No models found! Please train at least one model first.")

        logger.info(
            f"Available models: Baseline={self.has_baseline}, "
            f"Neural={self.has_neural}, Ensemble={self.has_ensemble}"
        )

    # --------------------------------- Encoding ---------------------------------
    def encode_session(self, session_items: List[str], locale: str) -> Dict[str, np.ndarray]:
        """
        Encode session data for model input.
        Args:
            session_items: List of product IDs in session
            locale: Locale code (UK, DE, JP)
        Returns:
            Dictionary with encoded data arrays
        """
        product_encoder = self.label_encoders["product"]

        # Fast lookup dict
        product_to_id = {prod: idx for idx, prod in enumerate(product_encoder.classes_)}

        # Encode items
        encoded_items: List[int] = []
        for item in session_items:
            if item in product_to_id:
                encoded_items.append(product_to_id[item])
            else:
                logger.warning(f"Unknown product: {item}")

        if not encoded_items:
            # If no valid items, use a dummy sequence
            encoded_items = [1]

        # Create sequence array (B=1, T=len(seq))
        sequence = np.zeros((1, len(encoded_items)), dtype=np.int32)
        sequence[0] = encoded_items

        # Encode locale
        locale_id = self.locale_map.get(locale, -1)

        return {
            "sequences": sequence,
            "lengths": np.array([len(encoded_items)], dtype=np.int32),
            "locales": np.array([locale_id], dtype=np.int32),
        }

    # --------------------------------- Decoding ---------------------------------
    def decode_predictions(self, predictions: np.ndarray) -> List[str]:
        """Decode model predictions to product IDs (ensures length 100)."""
        product_encoder = self.label_encoders["product"]
        id_to_product = {i: prod for i, prod in enumerate(product_encoder.classes_)}

        decoded: List[str] = []
        for pred in predictions[0]:  # First (and only) session
            if pred in id_to_product:
                decoded.append(id_to_product[pred])
            else:
                logger.warning(f"Unknown prediction ID: {pred}")

        # Ensure exactly 100 recommendations
        while len(decoded) < 100:
            decoded.append("")
        return decoded[:100]

    # -------------------------------- Predictors --------------------------------
    def predict_baseline(self, session_data: Dict[str, np.ndarray]) -> np.ndarray:
        return self.baseline_model.predict(session_data)

    def predict_neural(self, session_data: Dict[str, np.ndarray]) -> np.ndarray:
        with torch.no_grad():
            sequences = torch.LongTensor(session_data["sequences"])  # (B, T)
            lengths = torch.LongTensor(session_data["lengths"])  # (B,)
            locales = torch.LongTensor(session_data["locales"])  # (B,)
            predictions = self.neural_model.predict(
                sequences, lengths, locales, top_k=100
            )
        return predictions.numpy()

    def predict_ensemble(self, session_data: Dict[str, np.ndarray]) -> np.ndarray:
        # Get predictions from both models
        baseline_preds = self.predict_baseline(session_data)
        neural_preds = self.predict_neural(session_data)

        # Combine using ensemble weights
        neural_weight = self.ensemble_config["neural_weight"]
        baseline_weight = self.ensemble_config["baseline_weight"]

        # Weighted selection
        n_from_neural = int(100 * neural_weight)
        n_from_baseline = 100 - n_from_neural

        combined = np.zeros((1, 100), dtype=np.int32)

        items_neural = neural_preds[0][:n_from_neural]
        items_baseline = baseline_preds[0][:n_from_baseline]

        # Combine and remove duplicates
        all_items = np.concatenate([items_neural, items_baseline])
        unique_items: List[int] = []
        seen = set()
        for item in all_items:
            item_int = int(item)
            if item_int not in seen:
                unique_items.append(item_int)
                seen.add(item_int)
                if len(unique_items) >= 100:
                    break

        # Pad if needed using baseline order
        while len(unique_items) < 100:
            for item in baseline_preds[0]:
                item_int = int(item)
                if item_int not in unique_items:
                    unique_items.append(item_int)
                    if len(unique_items) >= 100:
                        break

        combined[0] = unique_items[:100]
        return combined

    # ------------------------------ Public Methods ------------------------------
    def get_recommendations(
        self,
        session_items: List[str],
        locale: str = "UK",
        model_type: Optional[str] = None,
    ) -> Dict[str, Any]:
        start_time = time.time()

        # Validate locale
        if locale not in ["UK", "DE", "JP"]:
            logger.warning(f"Invalid locale {locale}, defaulting to UK")
            locale = "UK"

        # Encode
        encoded_session = self.encode_session(session_items, locale)

        # Determine model to use (auto)
        if model_type is None or model_type == "auto":
            if self.has_ensemble:
                model_type = "ensemble"
            elif self.has_neural:
                model_type = "neural"
            else:
                model_type = "baseline"

        # Predict
        if model_type == "ensemble" and self.has_ensemble:
            predictions = self.predict_ensemble(encoded_session)
            used_model = "ensemble"
        elif model_type == "neural" and self.has_neural:
            predictions = self.predict_neural(encoded_session)
            used_model = "neural"
        else:
            predictions = self.predict_baseline(encoded_session)
            used_model = "baseline"

        # Decode
        recommendations = self.decode_predictions(predictions)
        latency_ms = (time.time() - start_time) * 1000

        return {
            "recommendations": recommendations,
            "model_used": used_model,
            "locale": locale,
            "session_length": len(session_items),
            "latency_ms": round(latency_ms, 2),
        }

    def get_model_info(self) -> Dict[str, Any]:
        info: Dict[str, Any] = {
            "available_models": {
                "baseline": self.has_baseline,
                "neural": self.has_neural,
                "ensemble": self.has_ensemble,
            },
            "preprocessor": {
                "vocab_size": len(self.label_encoders["product"].classes_)
                if self.label_encoders
                else 0,
                "locales": list(self.locale_map.keys()) if self.locale_map else [],
            },
        }

        if self.has_baseline and self.baseline_model:
            try:
                info["baseline_info"] = self.baseline_model.get_model_info()
            except Exception:
                pass

        if self.has_ensemble and self.ensemble_config:
            info["ensemble_weights"] = {
                "neural": self.ensemble_config["neural_weight"],
                "baseline": self.ensemble_config["baseline_weight"],
            }

        return info


# --------------------------------------------------------------------------------------
# BentoML Service definition
# --------------------------------------------------------------------------------------
@bentoml.service(name="recommendation_service")
class RecommendationService:
    """BentoML service class exposing HTTP APIs."""

    def __init__(self):
        try:
            self.core = RecommenderCore()
            logger.info("Service initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize service: {e}")
            raise

    # ------------------------------------ APIs ------------------------------------
    @bentoml.api(route="/recommend")
    def recommend(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generate recommendations for a session.

        Expected input format:
        {
            "session_items": ["product_id_1", "product_id_2", ...],
            "locale": "UK",  # Optional, defaults to UK
            "model_type": "auto"  # Optional: auto, baseline, neural, ensemble
        }
        """
        try:
            session_items = request.get("session_items", [])
            locale = request.get("locale", "UK")
            model_type = request.get("model_type", "auto")

            if not session_items:
                return {
                    "error": "No session items provided",
                    "recommendations": [""] * 100,
                }

            result = self.core.get_recommendations(
                session_items=session_items, locale=locale, model_type=model_type
            )
            return result

        except Exception as e:
            logger.error(f"Error generating recommendations: {e}")
            logger.error(traceback.format_exc())
            return {
                "error": str(e),
                "recommendations": [""] * 100,
                "model_used": "none",
                "latency_ms": 0,
            }

    @bentoml.api(route="/batch_recommend")
    def batch_recommend(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generate recommendations for multiple sessions.

        Expected input format:
        {
            "sessions": [
                {
                    "session_id": "123",
                    "session_items": ["product_id_1", "product_id_2", ...],
                    "locale": "UK"
                },
                ...
            ],
            "model_type": "auto"
        }
        """
        try:
            start_time = time.time()

            sessions = request.get("sessions", [])
            model_type = request.get("model_type", "auto")

            if not sessions:
                return {"error": "No sessions provided", "results": []}

            results: List[Dict[str, Any]] = []
            for session in sessions:
                session_id = session.get("session_id", len(results))
                session_items = session.get("session_items", [])
                locale = session.get("locale", "UK")

                reco = self.core.get_recommendations(
                    session_items=session_items, locale=locale, model_type=model_type
                )

                results.append(
                    {
                        "session_id": session_id,
                        "recommendations": reco["recommendations"],
                        "model_used": reco["model_used"],
                        "latency_ms": reco["latency_ms"],
                    }
                )

            total_latency = (time.time() - start_time) * 1000
            return {
                "results": results,
                "total_latency_ms": round(total_latency, 2),
                "average_latency_ms": round(total_latency / len(results), 2)
                if results
                else 0,
            }

        except Exception as e:
            logger.error(f"Error in batch recommendations: {e}")
            logger.error(traceback.format_exc())
            return {"error": str(e), "results": []}

    @bentoml.api(route="/model_info")
    def model_info(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Get information about available models."""
        try:
            return self.core.get_model_info()
        except Exception as e:
            logger.error(f"Error getting model info: {e}")
            return {"error": str(e)}

    @bentoml.api(route="/health")
    def health_check(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Health check endpoint."""
        try:
            info = self.core.get_model_info()
            return {
                "status": "healthy",
                "timestamp": pd.Timestamp.now().isoformat(),
                "models_available": info["available_models"],
                "vocab_size": info["preprocessor"]["vocab_size"],
            }
        except Exception as e:
            logger.error(f"Health check failed: {e}")
            return {
                "status": "unhealthy",
                "error": str(e),
                "timestamp": pd.Timestamp.now().isoformat(),
            }
