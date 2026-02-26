# ⚡ QUICK START - Get Running in 5 Minutes

This is the FASTEST way to get your pipeline working. Follow these steps in order.

## 🎯 What You'll Achieve

In 5 minutes, you'll have a working pipeline that can:
- ✅ Process medical text → Extract entities → Find relations → Visualize graph
- ✅ Process medical images → OCR → Extract entities → Find relations → Visualize graph

## 📋 Before You Start

You need:
1. ✅ Your trained model: `biobert_ner/checkpoint-250/` folder
2. ✅ Python 3.8+ installed
3. ✅ (Optional) Sample medical images

## 🚀 5-Minute Setup

### Step 1: Copy Your Model (1 minute)

Copy your trained model checkpoint:

**Windows**:
```cmd
mkdir biomedical_ner_re\data\models\biobert_ner
xcopy /E /I "YOUR_PATH\biobert_ner\checkpoint-250" "biomedical_ner_re\data\models\biobert_ner\checkpoint-250"
```

**Linux/Mac**:
```bash
mkdir -p biomedical_ner_re/data/models/biobert_ner
cp -r YOUR_PATH/biobert_ner/checkpoint-250 biomedical_ner_re/data/models/biobert_ner/
```

Replace `YOUR_PATH` with the actual path to your checkpoint folder.

### Step 2: Install Packages (2 minutes)

```bash
cd biomedical_ner_re
pip install torch transformers easyocr opencv-python Pillow networkx pyvis matplotlib pyyaml fuzzywuzzy python-Levenshtein nltk
python -c "import nltk; nltk.download('punkt')"
```

### Step 3: Create Test File (30 seconds)

Create a file called `quick_test.py`:

```python
from src.pipeline import BiomedicalPipeline

# Initialize pipeline
pipeline = BiomedicalPipeline()

# Test with medical text
text = "Patient diagnosed with diabetes mellitus. Prescribed metformin 500mg twice daily."

# Run pipeline
result = pipeline.run(
    input_data=text,
    input_type='text',
    visualize=True,
    output_path='my_first_graph.html'
)

# Print results
pipeline.print_results(result)

print("\n✅ SUCCESS! Open my_first_graph.html in your browser to see the graph!")
```

### Step 4: Run It! (30 seconds)

```bash
python quick_test.py
```

### Step 5: View Results (30 seconds)

Open `my_first_graph.html` in your web browser (Chrome, Firefox, Edge, etc.)

You should see an interactive graph with:
- 🟩 Green boxes (drugs like "metformin")
- 🌸 Pink circles (diseases like "diabetes")
- ➡️ Arrows showing relations ("metformin treats diabetes")

## 🎉 You're Done!

If you see the graph, **congratulations** - your pipeline is working! 

## 🔥 Try These Next

### Test with Your Own Text

Edit `quick_test.py` and change the `text` variable:

```python
text = """
Your actual medical text here...
Patient has hypertension and diabetes.
Prescribed amlodipine 5mg and metformin 500mg.
"""
```

### Test with an Image

If you have a medical image (prescription, report):

```python
from src.pipeline import BiomedicalPipeline

pipeline = BiomedicalPipeline()

# Process image
result = pipeline.run(
    input_data='path/to/your/image.png',  # UPDATE THIS PATH
    input_type='image',
    visualize=True,
    output_path='image_graph.html'
)

pipeline.print_results(result)
```

### Use Command Line

```bash
# Process text
python scripts/run_pipeline.py --text "Patient has diabetes. Prescribed metformin." --visualize

# Process image
python scripts/run_pipeline.py --image path/to/image.png --visualize --output result.html
```

## ❌ Troubleshooting

### "Model checkpoint not found"

**Problem**: Can't find your trained model

**Solution**: 
1. Check the model exists at: `biomedical_ner_re/data/models/biobert_ner/checkpoint-250/`
2. It should contain files like `model.safetensors`, `config.json`, etc.
3. If it's elsewhere, update `config/config.yaml`:
   ```yaml
   paths:
     ner_model: "YOUR/ACTUAL/PATH/checkpoint-250"
   ```

### "No module named 'easyocr'"

**Problem**: Missing package

**Solution**: 
```bash
pip install easyocr
```

### "CUDA out of memory"

**Problem**: Not enough GPU memory

**Solution**: Edit `config/config.yaml`:
```yaml
input_processing:
  ocr:
    gpu: false  # Use CPU instead
```

### No entities found in text

**Problem**: Model not detecting entities

**Solutions**:
1. Check if text has medical terms (drugs, diseases)
2. Lower confidence threshold in `config/config.yaml`:
   ```yaml
   ner:
     confidence_threshold: 0.3  # Lower = more sensitive
   ```
3. Make sure text is in English

### OCR returns empty text from image

**Problem**: Can't extract text from image

**Solutions**:
1. Check image quality (clear, readable)
2. Try different OCR engine in `config/config.yaml`:
   ```yaml
   input_processing:
     ocr:
       printed_engine: "tesseract"  # Instead of easyocr
   ```
3. Print OCR output to debug:
   ```python
   print("OCR Text:", result['ocr_text'])
   ```

## 📚 What's Next?

Now that it's working, explore:

1. **Read the full README**: `README.md`
2. **Follow setup guide**: `SETUP_GUIDE.md` 
3. **Run examples**: `examples/example_text.py` and `examples/example_image.py`
4. **Customize config**: `config/config.yaml`

## 💡 Pro Tips

1. **Process multiple images**:
   ```python
   import glob
   pipeline = BiomedicalPipeline()
   
   for img in glob.glob('data/raw/*.png'):
       result = pipeline.run(img, input_type='image', visualize=True)
   ```

2. **Save results to JSON**:
   ```python
   import json
   with open('results.json', 'w') as f:
       json.dump({
           'entities': result['entities'],
           'relations': result['relations']
       }, f, indent=2)
   ```

3. **Adjust visualization**:
   Edit `config/config.yaml`:
   ```yaml
   knowledge_graph:
     visualization:
       engine: "pyvis"  # Interactive HTML
       # or "networkx"  # Static matplotlib
   ```

## ✅ Success Checklist

- [ ] Model copied to correct folder
- [ ] Packages installed
- [ ] `quick_test.py` runs without errors
- [ ] `my_first_graph.html` opens and shows graph
- [ ] Can see entities (green boxes, pink circles)
- [ ] Can see relations (arrows between entities)

If all ✅, you're ready to process your real data! 🚀

---

**Need help?** Check:
- `SETUP_GUIDE.md` - Detailed setup instructions
- `INTEGRATION_CHECKLIST.md` - Complete integration guide
- `README.md` - Full documentation

**Working?** Time to:
- Process your actual medical texts/images
- Customize the pipeline for your specific needs
- Build a web interface (optional)
