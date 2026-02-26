from src.pipeline import BiomedicalPipeline

# Initialize pipeline
print("🚀 Initializing pipeline...")
pipeline = BiomedicalPipeline()

# Test medical text
text = """
The patient diagnosed with rheumatoid arthritis presented with joint swelling and morning stiffness, and was treated with Methotrexate to reduce inflammation and disease progression.
"""

print("\n📝 Processing medical text...")
result = pipeline.run(
    input_data=text,
    input_type='text',
    visualize=True,
    output_path='my_first_graph.html'
)

# Print results
pipeline.print_results(result)

print("\n✅ SUCCESS!")
print("📊 Open 'my_first_graph.html' in your browser to see the interactive graph!")