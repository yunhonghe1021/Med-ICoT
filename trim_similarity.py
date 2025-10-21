#!/usr/bin/env python3
"""
TRIM Similarity Module
Implements CLIP-based similarity computation for token selection.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional, Union
import warnings

try:
    from transformers import (
        CLIPModel, CLIPTextModelWithProjection,
        CLIPVisionModelWithProjection, AutoTokenizer
    )
except ImportError as e:
    raise ImportError(f"Required transformers library not available: {e}")


class TRIMSimilarityComputer:
    """CLIP-based similarity computation for vision token selection."""

    def __init__(self, clip_model_name: str = "openai/clip-vit-large-patch14-336"):
        self.clip_model_name = clip_model_name
        self.text_model = None
        self.vision_projection = None
        self.tokenizer = None
        self.device = None

    def initialize(self, device: torch.device):
        """Initialize CLIP models for similarity computation."""
        self.device = device

        try:
            # Load text encoder
            self.text_model = CLIPTextModelWithProjection.from_pretrained(
                self.clip_model_name, device_map=device
            )
            self.text_model.requires_grad_(False)
            self.text_model.eval()

            # Load vision projection (we'll use existing vision features)
            clip_full_model = CLIPModel.from_pretrained(self.clip_model_name)
            self.vision_projection = clip_full_model.visual_projection.to(device)
            self.vision_projection.requires_grad_(False)

            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(self.clip_model_name)

            print(f"✓ TRIM similarity computer initialized with {self.clip_model_name}")

        except Exception as e:
            raise RuntimeError(f"Failed to initialize TRIM similarity computer: {e}")

    def compute_text_embeddings(self, texts: Union[str, List[str]]) -> torch.Tensor:
        """Compute CLIP text embeddings."""
        if isinstance(texts, str):
            texts = [texts]

        # Tokenize texts
        text_inputs = self.tokenizer(
            text=texts,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=77  # CLIP max length
        )

        # Move to device
        text_inputs = {k: v.to(self.device) for k, v in text_inputs.items()}

        # Get text embeddings
        with torch.no_grad():
            text_outputs = self.text_model(**text_inputs)
            text_embeddings = text_outputs.text_embeds  # [batch_size, embed_dim]

        return text_embeddings

    def compute_vision_embeddings(self, vision_features: torch.Tensor) -> torch.Tensor:
        """Project vision features to CLIP embedding space."""
        # vision_features: [batch_size, num_tokens, vision_dim]
        batch_size, num_tokens, vision_dim = vision_features.shape

        # Flatten for projection
        flat_features = vision_features.view(-1, vision_dim)  # [batch_size * num_tokens, vision_dim]

        # Project to CLIP space
        with torch.no_grad():
            projected_features = self.vision_projection(flat_features)  # [batch_size * num_tokens, clip_dim]

        # Reshape back
        vision_embeddings = projected_features.view(batch_size, num_tokens, -1)

        return vision_embeddings

    def compute_similarity_scores(
        self,
        vision_features: torch.Tensor,
        text: str,
        normalize: bool = True
    ) -> torch.Tensor:
        """
        Compute similarity scores between vision tokens and text.

        Args:
            vision_features: [batch_size, num_tokens, vision_dim]
            text: Query text string
            normalize: Whether to apply softmax normalization

        Returns:
            similarity_scores: [batch_size, num_tokens]
        """
        # Get text embeddings
        text_embeddings = self.compute_text_embeddings(text)  # [1, clip_dim]

        # Project vision features
        vision_embeddings = self.compute_vision_embeddings(vision_features)  # [batch_size, num_tokens, clip_dim]

        # Compute cosine similarity
        # Normalize embeddings
        text_embeddings = F.normalize(text_embeddings, p=2, dim=-1)  # [1, clip_dim]
        vision_embeddings = F.normalize(vision_embeddings, p=2, dim=-1)  # [batch_size, num_tokens, clip_dim]

        # Compute similarity: [batch_size, num_tokens, clip_dim] @ [1, clip_dim, 1] -> [batch_size, num_tokens, 1]
        similarities = torch.matmul(vision_embeddings, text_embeddings.transpose(-2, -1)).squeeze(-1)  # [batch_size, num_tokens]

        if normalize:
            # Apply softmax to get probability distribution
            similarities = F.softmax(similarities, dim=-1)

        return similarities

    def select_tokens_by_similarity(
        self,
        vision_features: torch.Tensor,
        text: str,
        selection_ratio: float = 0.5,
        min_tokens: int = 32,
        max_tokens: int = 256,
        auto_ratio: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, List[int]]:
        """
        Select vision tokens based on text-image similarity.

        Args:
            vision_features: [batch_size, num_tokens, vision_dim]
            text: Query text
            selection_ratio: Ratio of tokens to keep (if not auto)
            min_tokens: Minimum tokens to keep
            max_tokens: Maximum tokens to keep
            auto_ratio: Whether to use outlier detection for automatic ratio

        Returns:
            selected_features: [batch_size, selected_tokens, vision_dim]
            similarity_scores: [batch_size, num_tokens]
            actual_dims: List of actual token counts per batch
        """
        batch_size, num_tokens, vision_dim = vision_features.shape

        # Compute similarity scores
        similarity_scores = self.compute_similarity_scores(vision_features, text, normalize=True)

        # Determine selection ratio
        if auto_ratio:
            selection_ratio = self._compute_auto_ratio(similarity_scores)

        # Determine number of tokens to keep
        num_tokens_to_keep = max(
            min_tokens,
            min(max_tokens, int(num_tokens * selection_ratio))
        )

        # Select top-k tokens
        topk_scores, topk_indices = torch.topk(
            similarity_scores,
            num_tokens_to_keep,
            dim=1,
            largest=True,
            sorted=False
        )

        # Gather selected tokens
        batch_indices = torch.arange(batch_size, device=vision_features.device).unsqueeze(1)
        selected_features = vision_features[batch_indices, topk_indices]  # [batch_size, num_tokens_to_keep, vision_dim]

        # Create mask for remaining tokens
        token_mask = torch.zeros(batch_size, num_tokens, device=vision_features.device, dtype=torch.bool)
        token_mask[batch_indices, topk_indices] = True
        remaining_mask = torch.logical_not(token_mask)

        # Compute mean of remaining tokens
        if remaining_mask.sum(dim=1).min().item() > 0:
            remaining_features = vision_features * remaining_mask.unsqueeze(-1)
            remaining_counts = remaining_mask.sum(dim=1, keepdim=True)
            remaining_mean = remaining_features.sum(dim=1) / remaining_counts  # [batch_size, vision_dim]
        else:
            remaining_mean = torch.zeros(batch_size, vision_dim, device=vision_features.device)

        # Concatenate selected tokens with aggregated token
        final_features = torch.cat([
            selected_features,
            remaining_mean.unsqueeze(1)
        ], dim=1)  # [batch_size, num_tokens_to_keep + 1, vision_dim]

        # Update actual dimensions
        actual_dims = [num_tokens_to_keep + 1] * batch_size

        return final_features, similarity_scores, actual_dims

    def _compute_auto_ratio(self, similarity_scores: torch.Tensor) -> float:
        """
        Compute automatic selection ratio using outlier detection.

        Args:
            similarity_scores: [batch_size, num_tokens]

        Returns:
            ratio: Selection ratio
        """
        # Use the first batch for ratio computation
        scores = similarity_scores[0].cpu().numpy()

        # Outlier detection using IQR
        Q1 = np.percentile(scores, 25)
        Q3 = np.percentile(scores, 75)
        IQR = Q3 - Q1
        upper_bound = Q3 + 1.5 * IQR

        # Count outliers (high similarity tokens)
        outlier_indices = np.where(scores > upper_bound)[0]
        ratio = len(outlier_indices) / len(scores)

        # Ensure reasonable bounds
        ratio = max(0.1, min(0.8, ratio))

        return ratio


class TRIMCombineSelector:
    """Combined TRIM + ICoT token selector."""

    def __init__(self, trim_computer: TRIMSimilarityComputer):
        self.trim_computer = trim_computer

    def extract_icot_coordinates(self, text: str) -> List[Tuple[int, int, int, int]]:
        """Extract ICoT coordinate tokens from text."""
        import re
        pattern = r'<image(\d+)-(\d+)-(\d+)-(\d+)>'
        matches = re.findall(pattern, text)

        coordinates = []
        for match in matches:
            try:
                start_h, end_h, start_w, end_w = map(int, match)
                # Validate coordinates (assuming 32x32 grid)
                if (0 <= start_h < end_h <= 32 and
                    0 <= start_w < end_w <= 32):
                    coordinates.append((start_h, end_h, start_w, end_w))
            except ValueError:
                continue

        return coordinates

    def coordinates_to_token_indices(
        self,
        coordinates: List[Tuple[int, int, int, int]],
        grid_size: int = 32
    ) -> List[int]:
        """Convert ICoT coordinates to flat token indices."""
        indices = []
        for start_h, end_h, start_w, end_w in coordinates:
            for h in range(start_h, end_h):
                for w in range(start_w, end_w):
                    idx = h * grid_size + w
                    if idx not in indices:
                        indices.append(idx)
        return indices

    def select_tokens_trim_combine(
        self,
        vision_features: torch.Tensor,
        text: str,
        icot_ratio: float = 0.3,
        trim_ratio: float = 0.4,
        aggregate_ratio: float = 0.3,
        grid_size: int = 32
    ) -> Tuple[torch.Tensor, Dict]:
        """
        Combined TRIM + ICoT token selection.

        Args:
            vision_features: [batch_size, num_tokens, vision_dim]
            text: Input text with potential ICoT tokens
            icot_ratio: Ratio for ICoT coordinate-based selection
            trim_ratio: Ratio for TRIM similarity-based selection
            aggregate_ratio: Ratio for aggregated tokens
            grid_size: Grid size for coordinate mapping

        Returns:
            selected_features: [batch_size, final_tokens, vision_dim]
            selection_info: Dictionary with selection details
        """
        batch_size, num_tokens, vision_dim = vision_features.shape

        # Extract ICoT coordinates
        icot_coords = self.extract_icot_coordinates(text)
        icot_indices = self.coordinates_to_token_indices(icot_coords, grid_size)

        selection_info = {
            'icot_coordinates': icot_coords,
            'icot_indices': icot_indices,
            'num_icot_tokens': len(icot_indices),
            'selection_strategy': 'trim_combine'
        }

        if icot_indices and len(icot_indices) > 0:
            # ICoT-based selection
            icot_indices = [idx for idx in icot_indices if idx < num_tokens]
            num_icot_tokens = len(icot_indices)

            if num_icot_tokens > 0:
                # Select ICoT tokens
                icot_mask = torch.zeros(num_tokens, dtype=torch.bool, device=vision_features.device)
                icot_mask[icot_indices] = True

                icot_features = vision_features[:, icot_mask]  # [batch_size, num_icot_tokens, vision_dim]
                remaining_features = vision_features[:, ~icot_mask]  # [batch_size, remaining_tokens, vision_dim]

                # Apply TRIM to remaining tokens
                if remaining_features.shape[1] > 0:
                    trim_features, trim_scores, _ = self.trim_computer.select_tokens_by_similarity(
                        remaining_features,
                        text,
                        selection_ratio=trim_ratio,
                        auto_ratio=False
                    )
                else:
                    trim_features = torch.empty(batch_size, 0, vision_dim, device=vision_features.device)

                # Combine ICoT and TRIM selections
                final_features = torch.cat([icot_features, trim_features], dim=1)

                selection_info.update({
                    'num_trim_tokens': trim_features.shape[1],
                    'final_tokens': final_features.shape[1]
                })

                return final_features, selection_info

        # Fallback to pure TRIM selection
        warnings.warn("No valid ICoT coordinates found, using pure TRIM selection")
        trim_features, trim_scores, actual_dims = self.trim_computer.select_tokens_by_similarity(
            vision_features,
            text,
            selection_ratio=trim_ratio + icot_ratio,  # Use combined ratio
            auto_ratio=True
        )

        selection_info.update({
            'num_trim_tokens': trim_features.shape[1],
            'final_tokens': trim_features.shape[1],
            'fallback_mode': True
        })

        return trim_features, selection_info


def create_trim_combine_selector(
    clip_model_name: str = "openai/clip-vit-large-patch14-336",
    device: Optional[torch.device] = None
) -> TRIMCombineSelector:
    """Factory function to create TRIM+ICoT combined selector."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Initialize TRIM computer
    trim_computer = TRIMSimilarityComputer(clip_model_name)
    trim_computer.initialize(device)

    # Create combined selector
    selector = TRIMCombineSelector(trim_computer)

    return selector


__all__ = [
    'TRIMSimilarityComputer',
    'TRIMCombineSelector',
    'create_trim_combine_selector'
]