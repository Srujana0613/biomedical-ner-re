"""
Example 2: Process Image Input (OCR)

This example shows how to process medical images (prescriptions, reports) through the pipeline.
"""
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.pipeline import BiomedicalPipeline

def main():
    # Path to sample image (update this to your actual image path)
    image_path = "data/raw/sample_prescription.png"
    
    # Check if image exists
    if not Path(image_path).exists():
        print(f"❌ Error: Image not found at {image_path}")
        print("\nPlease update the image_path variable with your actual image file.")
        return
    
    print("Initializing pipeline...")
    pipeline = BiomedicalPipeline()
    
    print(f"\nProcessing image: {image_path}")
    result = pipeline.run(
        input_data=image_path,
        input_type='image',
        visualize=True,
        output_path='examples/image_output_graph.html'
    )
    
    # Print results
    pipeline.print_results(result)
    
    if result.get('status') == 'success':
        print(f"\n✅ Success! View the interactive graph at: examples/image_output_graph.html")
    else:
        print(f"\n❌ Processing failed: {result.get('error', 'Unknown error')}")

if __name__ == "__main__":
    main()
