from src.pipeline import BiomedicalPipeline

pipeline = BiomedicalPipeline()

# Update this path to your actual image
image_path = "data/raw/1.png"

result = pipeline.run(
    input_data=image_path,
    input_type='image',
    visualize=True,
    output_path='prescription_graph.html'
)

pipeline.print_results(result)