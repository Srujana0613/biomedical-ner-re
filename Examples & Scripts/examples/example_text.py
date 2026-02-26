"""
Example 1: Process Text Input

This example shows how to process plain text through the pipeline.
"""
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.pipeline import BiomedicalPipeline

def main():
    # Sample medical text
    text = """
    The patient was diagnosed with hypertension and type 2 diabetes. 
    The patient complained of headache and dizziness. 
    Treatment was initiated with metformin for diabetes control and 
    amlodipine for blood pressure management. 
    The medications effectively reduced blood pressure and improved glycemic control.
    """
    
    print("Initializing pipeline...")
    pipeline = BiomedicalPipeline()
    
    print("\nProcessing text...")
    result = pipeline.run(
        input_data=text,
        input_type='text',
        visualize=True,
        output_path='examples/text_output_graph.html'
    )
    
    # Print results
    pipeline.print_results(result)
    
    print(f"\n✅ Success! View the interactive graph at: examples/text_output_graph.html")

if __name__ == "__main__":
    main()
