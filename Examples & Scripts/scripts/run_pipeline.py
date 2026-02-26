#!/usr/bin/env python3
"""
Command-line interface for BioMedical NER & RE Pipeline

Usage:
    # Process text
    python scripts/run_pipeline.py --text "Patient has diabetes. Prescribed metformin."
    
    # Process image
    python scripts/run_pipeline.py --image path/to/prescription.png
    
    # With visualization
    python scripts/run_pipeline.py --text "..." --visualize --output graph.html
"""
import sys
from pathlib import Path
import argparse

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.pipeline import BiomedicalPipeline

def main():
    parser = argparse.ArgumentParser(
        description='BioMedical NER & RE Pipeline',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process text
  python run_pipeline.py --text "Patient diagnosed with hypertension. Prescribed amlodipine."
  
  # Process image
  python run_pipeline.py --image data/raw/prescription.png
  
  # With visualization
  python run_pipeline.py --text "..." --visualize --output graph.html
        """
    )
    
    # Input options (mutually exclusive)
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        '--text',
        type=str,
        help='Input text to process'
    )
    input_group.add_argument(
        '--image',
        type=str,
        help='Path to image file (prescription, report, etc.)'
    )
    
    # Optional arguments
    parser.add_argument(
        '--model',
        type=str,
        default=None,
        help='Path to NER model checkpoint (default from config)'
    )
    parser.add_argument(
        '--visualize',
        action='store_true',
        help='Create knowledge graph visualization'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='knowledge_graph.html',
        help='Output path for visualization (default: knowledge_graph.html)'
    )
    parser.add_argument(
        '--no-normalize',
        action='store_true',
        help='Disable fuzzy entity normalization'
    )
    
    args = parser.parse_args()
    
    # Initialize pipeline
    print("🚀 Initializing BioMedical Pipeline...")
    try:
        pipeline = BiomedicalPipeline(model_path=args.model)
    except Exception as e:
        print(f"❌ Error initializing pipeline: {e}")
        return 1
    
    # Process input
    try:
        if args.text:
            print("\n📝 Processing text input...")
            result = pipeline.run(
                input_data=args.text,
                input_type='text',
                normalize_entities=not args.no_normalize,
                visualize=args.visualize,
                output_path=args.output
            )
        else:  # args.image
            print(f"\n📷 Processing image: {args.image}")
            result = pipeline.run(
                input_data=args.image,
                input_type='image',
                normalize_entities=not args.no_normalize,
                visualize=args.visualize,
                output_path=args.output
            )
        
        # Print results
        pipeline.print_results(result)
        
        if result.get('status') == 'success':
            print("✅ Pipeline completed successfully!")
            if args.visualize:
                print(f"📊 Visualization saved to: {args.output}")
            return 0
        else:
            print(f"❌ Pipeline failed: {result.get('error', 'Unknown error')}")
            return 1
            
    except Exception as e:
        print(f"❌ Error during processing: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    sys.exit(main())
