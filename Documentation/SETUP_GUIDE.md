# 🚀 Complete Setup Guide - Step by Step

This guide will walk you through setting up and running the BioMedical NER & RE pipeline from scratch.

## 📋 Prerequisites

- Python 3.8 or higher
- Your trained BioBERT model checkpoint (checkpoint-250)
- Sample images for testing (optional)

## 🔧 Step 1: Copy Your Project Files

You have two folders that need to be integrated:

### Copy the trained model:
```
YOUR_CURRENT_LOCATION/biobert_ner/checkpoint-250/
  → biomedical_ner_re/data/models/biobert_ner/checkpoint-250/
```

The checkpoint-250 folder should contain:
- config.json
- model.safetensors (420 MB)
- tokenizer files
- etc.

### Copy sample data (optional):
```
YOUR_CURRENT_LOCATION/doc_pri.png
  → biomedical_ner_re/data/raw/sample_prescription.png
```

### Copy CDR data (for reference):
```
YOUR_CURRENT_LOCATION/data/CDR_Data/
  → biomedical_ner_re/data/raw/CDR_Data/
```

## 📦 Step 2: Install Dependencies

Open terminal/command prompt in the project folder:

```bash
cd biomedical_ner_re

# Install all required packages
pip install -r requirements.txt
```

**Expected installation time**: 5-10 minutes

### Install individual packages if needed:
```bash
# Core packages
pip install pyyaml numpy torch transformers

# OCR
pip install easyocr opencv-python Pillow pytesseract

# NLP
pip install nltk

# Graph visualization
pip install networkx pyvis matplotlib

# Fuzzy matching
pip install fuzzywuzzy python-Levenshtein
```

### Download NLTK data:
```bash
python -c "import nltk; nltk.download('punkt')"
```

## ⚙️ Step 3: Update Configuration

Edit `config/config.yaml`:

```yaml
paths:
  # UPDATE THIS to your actual checkpoint path
  ner_model: "data/models/biobert_ner/checkpoint-250"
  
  # These are fine as-is
  data_raw: "data/raw"
  outputs: "data/outputs"

input_processing:
  ocr:
    printed_engine: "easyocr"
    handwritten_engine: "easyocr"
    gpu: false  # Set to true if you have GPU
```

**Important**: If your checkpoint is in a different location, update the `ner_model` path!

## ✅ Step 4: Verify Setup

Run this quick test:

```bash
python -c "
from src.pipeline import BiomedicalPipeline
print('✅ Pipeline imports successfully!')
pipeline = BiomedicalPipeline()
print('✅ Pipeline initialized successfully!')
"
```

Expected output:
```
Initializing BioMedical Pipeline...
Loading tokenizer from: dmis-lab/biobert-base-cased-v1.1
Loading model from: data/models/biobert_ner/checkpoint-250
Model loaded successfully. Labels: ['O', 'B-CHEM', 'I-CHEM', 'B-DISEASE', 'I-DISEASE']
Pipeline initialized successfully
✅ Pipeline imports successfully!
✅ Pipeline initialized successfully!
```

## 🎯 Step 5: Run Your First Test

### Test 1: Text Input

Create a file `test_text.py`:

```python
from src.pipeline import BiomedicalPipeline

pipeline = BiomedicalPipeline()

text = "Patient diagnosed with diabetes. Prescribed metformin 500mg."

result = pipeline.run(
    input_data=text,
    input_type='text',
    visualize=True,
    output_path='test_graph.html'
)

pipeline.print_results(result)
print("\n✅ Done! Open test_graph.html in your browser")
```

Run it:
```bash
python test_text.py
```

### Test 2: Image Input (if you have sample images)

```python
from src.pipeline import BiomedicalPipeline

pipeline = BiomedicalPipeline()

# Update this path to your actual image
result = pipeline.run(
    input_data='data/raw/sample_prescription.png',
    input_type='image',
    visualize=True,
    output_path='image_graph.html'
)

pipeline.print_results(result)
```

## 🎨 Step 6: View Results

Open the generated HTML file in your browser:
- Double-click `test_graph.html` or `image_graph.html`
- You'll see an interactive graph you can drag and zoom

**Graph Legend:**
- 🟩 Green boxes = Drugs (CHEM)
- 🌸 Pink circles = Diseases (DISEASE)
- 💎 Blue diamonds = Symptoms (SYMPTOM)

## 🚀 Step 7: Use the CLI

Now you can use the command-line interface:

```bash
# Process text
python scripts/run_pipeline.py \
  --text "Patient has hypertension. Prescribed amlodipine." \
  --visualize \
  --output results/graph1.html

# Process image
python scripts/run_pipeline.py \
  --image data/raw/sample_prescription.png \
  --visualize \
  --output results/graph2.html
```

## 📊 Step 8: Run Complete Examples

```bash
# Example 1: Text processing
python examples/example_text.py

# Example 2: Image processing (update image path first!)
python examples/example_image.py
```

## 🎓 Understanding Your Model

Your BioBERT model was trained on:
- **Dataset**: BC5CDR (Chemical-Disease Relations)
- **Entities**: CHEM (drugs/chemicals), DISEASE
- **NOT trained on**: SYMPTOM entities

This means:
✅ Will detect: aspirin, metformin, diabetes, hypertension
❌ Won't detect: headache, dizziness as entities (but can extract them via rules)

## 🔍 Troubleshooting

### Issue: "Model checkpoint not found"
```
FileNotFoundError: Model checkpoint not found at ...
```

**Solution**:
1. Check that checkpoint-250 folder exists in the correct location
2. Update `config/config.yaml` with the correct path
3. Or use: `pipeline = BiomedicalPipeline(model_path="YOUR_ACTUAL_PATH")`

### Issue: "CUDA out of memory"
```
RuntimeError: CUDA out of memory
```

**Solution**:
1. Set `gpu: false` in config.yaml
2. The model will run on CPU (slower but works)

### Issue: "EasyOCR not working"
```
ModuleNotFoundError: No module named 'easyocr'
```

**Solution**:
```bash
pip install easyocr
```

### Issue: Low entity detection from images

**Solutions**:
1. Check OCR quality: print `result['ocr_text']` to see extracted text
2. Lower confidence threshold in config: `confidence_threshold: 0.3`
3. Enable fuzzy matching: `fuzzy_matching.enabled: true`
4. Try different OCR engine: change to "tesseract"

### Issue: No relations found

**Possible reasons**:
1. Entities too far apart in text (relation extraction is sentence-level)
2. No keyword patterns matched (check `relation_extraction.keywords` in config)
3. Add more relation keywords if needed

## 📝 Next Steps

Now that your pipeline is working, you can:

1. **Test with your own data**:
   - Put medical images in `data/raw/`
   - Run pipeline on them
   - Check results

2. **Customize for your needs**:
   - Add more drugs/diseases to fuzzy normalizer
   - Add more relation keywords
   - Adjust confidence thresholds

3. **Batch processing**:
   ```python
   import glob
   images = glob.glob('data/raw/*.png')
   for img in images:
       result = pipeline.run(img, input_type='image', visualize=True)
   ```

4. **Export results**:
   ```python
   import json
   
   # Save to JSON
   with open('results.json', 'w') as f:
       json.dump({
           'entities': result['entities'],
           'relations': result['relations']
       }, f, indent=2)
   ```

## ✨ You're All Set!

Your pipeline is now ready to:
- ✅ Process medical text
- ✅ Extract text from printed images
- ✅ Extract text from handwritten prescriptions  
- ✅ Identify drugs and diseases
- ✅ Extract relations between them
- ✅ Visualize knowledge graphs

Congratulations! 🎉

---

## 📞 Need Help?

If you encounter issues:
1. Check the error message carefully
2. Verify all paths in config.yaml
3. Ensure all dependencies are installed
4. Check that your checkpoint-250 folder is complete

## 🎯 Quick Reference

**Run text pipeline**:
```bash
python scripts/run_pipeline.py --text "YOUR TEXT" --visualize
```

**Run image pipeline**:
```bash
python scripts/run_pipeline.py --image path/to/image.png --visualize
```

**Python API**:
```python
from src.pipeline import BiomedicalPipeline
pipeline = BiomedicalPipeline()
result = pipeline.run("YOUR TEXT", visualize=True)
```
