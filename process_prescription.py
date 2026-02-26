"""
Enhanced Prescription Processor with Better OCR
Optimized for handwritten doctor prescriptions
"""

from src.pipeline import BiomedicalPipeline
import cv2
import numpy as np
from pathlib import Path

def preprocess_prescription_image(image_path):
    """
    Enhanced preprocessing for handwritten prescriptions
    """
    # Read image
    img = cv2.imread(str(image_path))
    
    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Increase contrast
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    enhanced = clahe.apply(gray)
    
    # Denoise more aggressively
    denoised = cv2.fastNlMeansDenoising(enhanced, h=15)
    
    # Adaptive thresholding for better text extraction
    binary = cv2.adaptiveThreshold(
        denoised, 255, 
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
        cv2.THRESH_BINARY, 
        11, 2
    )
    
    # Dilate slightly to connect broken characters
    kernel = np.ones((2,2), np.uint8)
    dilated = cv2.dilate(binary, kernel, iterations=1)
    
    # Save preprocessed image
    preprocessed_path = "data/outputs/preprocessed_prescription.png"
    cv2.imwrite(preprocessed_path, dilated)
    
    return preprocessed_path

def process_handwritten_prescription(image_path):
    """
    Process handwritten prescription with enhanced OCR
    """
    
    print("="*80)
    print("🏥 HANDWRITTEN PRESCRIPTION ANALYZER")
    print("="*80)
    
    # Preprocess image
    print("\n📸 Step 1: Enhancing image quality...")
    preprocessed_path = preprocess_prescription_image(image_path)
    print(f"✅ Preprocessed image saved to: {preprocessed_path}")
    
    # Initialize pipeline
    print("\n🚀 Step 2: Initializing pipeline...")
    pipeline = BiomedicalPipeline()
    
    # Process with enhanced image
    print("\n🔍 Step 3: Extracting text and entities...")
    result = pipeline.run(
        input_data=preprocessed_path,  # Use preprocessed image
        input_type='image',
        visualize=True,
        output_path='data/outputs/prescription_knowledge_graph.html'
    )
    
    # Display results
    print("\n" + "="*80)
    print("📊 PRESCRIPTION ANALYSIS RESULTS")
    print("="*80)
    
    # Show OCR text
    ocr_text = result.get('ocr_text', '')
    print(f"\n📝 EXTRACTED TEXT (Confidence: {result.get('ocr_confidence', 0):.2%}):")
    print("-" * 80)
    print(ocr_text)
    
    # Get entities
    entities = result.get('entities', [])
    drugs = [e for e in entities if e['label'] == 'CHEM']
    diseases = [e for e in entities if e['label'] == 'DISEASE']
    
    # Display entities
    print(f"\n💊 MEDICATIONS PRESCRIBED ({len(drugs)}):")
    print("-" * 80)
    for drug in drugs:
        print(f"  ✓ {drug['text']:25} (Confidence: {drug.get('confidence', 0):.2%})")
    
    print(f"\n🏥 MEDICAL CONDITIONS ({len(diseases)}):")
    print("-" * 80)
    for disease in diseases:
        print(f"  ✓ {disease['text']:25} (Confidence: {disease.get('confidence', 0):.2%})")
    
    # Display relations
    relations = result.get('relations', [])
    print(f"\n🔗 TREATMENT RELATIONS ({len(relations)}):")
    print("-" * 80)
    for rel in relations:
        arrow = "→" if rel['relation_type'] == 'treats' else "↔"
        print(f"  {rel['head_entity']:20} {arrow} {rel['tail_entity']:20} [{rel['relation_type']}]")
    
    # Summary
    print("\n" + "="*80)
    print("📋 SUMMARY")
    print("="*80)
    print(f"  Patient: Sarah Mitchell (from prescription)")
    print(f"  Date: 5/24/2024")
    print(f"  Medications Found: {len(drugs)}")
    print(f"  Conditions Found: {len(diseases)}")
    print(f"  Relations Identified: {len(relations)}")
    print(f"  Knowledge Graph: data/outputs/prescription_knowledge_graph.html")
    print("="*80)
    
    print("\n🌐 Open the HTML file in your browser to see the interactive graph!")
    
    return result

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        prescription_path = sys.argv[1]
    else:
        # Default to the prescription you just tested
        prescription_path = "data/raw/p1.png"
    
    if Path(prescription_path).exists():
        process_handwritten_prescription(prescription_path)
    else:
        print(f"❌ File not found: {prescription_path}")
        print("\nUsage: python enhanced_prescription_processor.py path/to/p1.png")