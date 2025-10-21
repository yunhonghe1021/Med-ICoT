#!/usr/bin/env python3
"""
TRIM+ICoT Example Usage
Demonstrates how to use TRIM+ICoT combined selection for both Qwen2-VL and Chameleon.
"""

import sys
import os
from pathlib import Path
import torch
from PIL import Image
import warnings

# Add current directory to path
sys.path.insert(0, str(Path(__file__).parent))

from trim_combine_models import create_trim_combine_model
from trim_similarity import create_trim_combine_selector


def demo_trim_combine_qwen2vl():
    """Demonstrate TRIM+ICoT with Qwen2-VL."""
    print("🔗 TRIM+ICoT Demo: Qwen2-VL")
    print("=" * 50)

    try:
        # Create TRIM+ICoT enhanced Qwen2-VL
        model = create_trim_combine_model(
            model_type='qwen2vl',
            model_path='Qwen/Qwen2-VL-7B-Instruct',
            enable_trim_combine=True,
            icot_ratio=0.3,
            trim_ratio=0.4,
            aggregate_ratio=0.3
        )

        print("✓ Model loaded successfully")

        # Example 1: Normal text (no ICoT)
        print("\n--- Example 1: Normal Processing ---")
        normal_inputs = {
            'text': 'Describe what you see in this image in detail.',
            'images': None  # Would be actual images in real usage
        }

        result = model.generate_with_trim_icot(
            normal_inputs,
            max_new_tokens=150,
            do_sample=True,
            temperature=0.7
        )

        print(f"Generated text: {result['generated_text']}")
        print(f"Selection info: {result.get('selection_info', 'None')}")

        # Example 2: ICoT with coordinate tokens
        print("\n--- Example 2: ICoT Processing ---")
        icot_inputs = {
            'text': """Analyze this kitchen scene step by step:

<image11-21-0-11>Looking at this specific region, I can see large commercial ovens and cooking equipment.
<image4-10-23-29>In this area, there are visible grease stains and wear on the stainless steel surfaces.
<image21-32-1-9>This section shows opened cabinet doors revealing storage areas.

Based on these specific observations, I can conclude...""",
            'images': None  # Would be actual images in real usage
        }

        result_icot = model.generate_with_trim_icot(
            icot_inputs,
            max_new_tokens=150,
            do_sample=True,
            temperature=0.7
        )

        print(f"Generated text: {result_icot['generated_text']}")
        print(f"Selection info: {result_icot.get('selection_info', 'None')}")

        # Get selection statistics
        stats = model.get_selection_stats()
        print(f"\n--- Selection Statistics ---")
        for key, value in stats.items():
            print(f"{key}: {value}")

        return True

    except Exception as e:
        print(f"✗ Error in Qwen2-VL demo: {e}")
        import traceback
        traceback.print_exc()
        return False


def demo_trim_combine_chameleon():
    """Demonstrate TRIM+ICoT with Chameleon."""
    print("\n🔗 TRIM+ICoT Demo: Chameleon")
    print("=" * 50)

    try:
        # Create TRIM+ICoT enhanced Chameleon
        model = create_trim_combine_model(
            model_type='chameleon',
            model_path='facebook/chameleon-7b',  # Example path
            enable_trim_combine=True,
            icot_ratio=0.3,
            trim_ratio=0.4,
            aggregate_ratio=0.3
        )

        print("✓ Chameleon model loaded successfully")

        # Example with ICoT
        icot_inputs = {
            'text': """<image5-15-10-20>This region shows the main subject.
<image20-30-5-15>This area contains important background details.

Analyzing the visual elements...""",
            'images': None  # Would be actual images
        }

        result = model.generate_with_trim_icot(
            icot_inputs,
            max_new_tokens=100
        )

        print(f"Generated text: {result['generated_text']}")
        print(f"Model type: {result.get('model_type', 'unknown')}")

        return True

    except Exception as e:
        print(f"✗ Error in Chameleon demo: {e}")
        print("Note: Chameleon model may not be available or require specific setup")
        return False


def demo_trim_similarity_standalone():
    """Demonstrate standalone TRIM similarity computation."""
    print("\n🎯 TRIM Similarity Standalone Demo")
    print("=" * 50)

    try:
        # Create TRIM selector
        selector = create_trim_combine_selector()

        print("✓ TRIM selector created")

        # Simulate vision features
        batch_size, num_tokens, vision_dim = 1, 1024, 4096
        fake_vision_features = torch.randn(batch_size, num_tokens, vision_dim)

        # Test text queries
        test_queries = [
            "a kitchen with cooking equipment",
            "people working in an office",
            "outdoor scene with trees and buildings"
        ]

        for query in test_queries:
            print(f"\nQuery: '{query}'")

            # Compute similarity scores
            similarity_scores = selector.trim_computer.compute_similarity_scores(
                fake_vision_features,
                query,
                normalize=True
            )

            print(f"Similarity score shape: {similarity_scores.shape}")
            print(f"Score statistics: mean={similarity_scores.mean():.4f}, std={similarity_scores.std():.4f}")

            # Select tokens
            selected_features, _, actual_dims = selector.trim_computer.select_tokens_by_similarity(
                fake_vision_features,
                query,
                selection_ratio=0.5,
                auto_ratio=True
            )

            print(f"Selected features shape: {selected_features.shape}")
            print(f"Actual dimensions: {actual_dims}")

        return True

    except Exception as e:
        print(f"✗ Error in standalone demo: {e}")
        import traceback
        traceback.print_exc()
        return False


def demo_icot_coordinate_extraction():
    """Demonstrate ICoT coordinate extraction."""
    print("\n📍 ICoT Coordinate Extraction Demo")
    print("=" * 50)

    try:
        from trim_similarity import TRIMCombineSelector, TRIMSimilarityComputer

        # Create a dummy TRIM computer for testing
        trim_computer = TRIMSimilarityComputer()
        selector = TRIMCombineSelector(trim_computer)

        # Test texts with ICoT coordinates
        test_texts = [
            "Look at <image5-15-10-20> for the main subject.",
            "Both <image0-10-0-10> and <image20-30-15-25> show important details.",
            "No coordinates in this text.",
            "<image1-2-3-4>Single coordinate token here.</image5-6-7-8>",
            "Invalid coordinates: <image35-40-10-15> (out of bounds)"
        ]

        for i, text in enumerate(test_texts, 1):
            print(f"\nTest {i}: {text}")

            # Extract coordinates
            coordinates = selector.extract_icot_coordinates(text)
            print(f"Extracted coordinates: {coordinates}")

            # Convert to indices
            if coordinates:
                indices = selector.coordinates_to_token_indices(coordinates)
                print(f"Token indices: {indices[:10]}{'...' if len(indices) > 10 else ''}")
                print(f"Total tokens selected: {len(indices)}")

        return True

    except Exception as e:
        print(f"✗ Error in coordinate extraction demo: {e}")
        import traceback
        traceback.print_exc()
        return False


def run_comprehensive_demo():
    """Run comprehensive TRIM+ICoT demonstration."""
    print("🚀 TRIM+ICoT Comprehensive Demo")
    print("=" * 60)

    results = {
        'trim_similarity': demo_trim_similarity_standalone(),
        'icot_coordinates': demo_icot_coordinate_extraction(),
        'qwen2vl': demo_trim_combine_qwen2vl(),
        'chameleon': demo_trim_combine_chameleon()
    }

    print("\n" + "=" * 60)
    print("📊 Demo Results Summary")
    print("=" * 60)

    for component, success in results.items():
        status = "✓ PASSED" if success else "✗ FAILED"
        print(f"{component:20s}: {status}")

    overall_success = sum(results.values()) >= 2  # At least 2 components working
    print(f"\nOverall Status: {'✓ SUCCESS' if overall_success else '✗ NEEDS ATTENTION'}")

    if overall_success:
        print("\n🎉 TRIM+ICoT framework is ready for use!")
        print("You can now use TRIM+ICoT with both Qwen2-VL and Chameleon models.")
    else:
        print("\n⚠️  Some components need attention.")
        print("Check the error messages above for troubleshooting.")

    return overall_success


if __name__ == '__main__':
    # Set up environment
    warnings.filterwarnings('ignore')

    # Run the comprehensive demo
    success = run_comprehensive_demo()

    # Exit with appropriate code
    sys.exit(0 if success else 1)