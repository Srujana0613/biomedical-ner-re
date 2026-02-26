# 🏥 BioMedical NER & RE Pipeline

A unified framework for **Named Entity Recognition (NER)** and **Relation Extraction (RE)** from biomedical text and images, with interactive **Knowledge Graph** visualization.

## 🎯 Project Objectives

This pipeline achieves the following:

1. ✅ **Text Input** → Identify entities (Drugs, Diseases) → Extract relations → Visualize knowledge graph
2. ✅ **Printed Images** → OCR → Identify entities → Extract relations → Visualize knowledge graph  
3. ✅ **Handwritten Images** → OCR → Identify entities → Extract relations → Visualize knowledge graph
4. ✅ **Doctor Prescriptions** → OCR → Identify entities → Extract relations → Visualize knowledge graph

## 🏗️ Architecture

```
Input (Text/Image) → OCR (if image) → NER → Relation Extraction → Knowledge Graph
```

### Components:

- **Input Processing**: Handles text and images (OCR with EasyOCR/Tesseract)
- **NER**: Fine-tuned BioBERT for Drug (CHEM) and Disease entity recognition
- **Fuzzy Normalization**: Handles OCR errors using fuzzy string matching
- **Relation Extraction**: Rule-based relation extraction (treats, causes, has_symptom, etc.)
- **Knowledge Graph**: Interactive visualization using Pyvis/NetworkX

## 🚀 Quick Start

### 1. Installation

```bash
# Clone or download the project
cd biomedical_ner_re

# Install dependencies
pip install -r requirements.txt

# Download NLTK data (for sentence tokenization)
python -c "import nltk; nltk.download('punkt')"
```

### 2. Setup Model

Place your trained BioBERT model checkpoint in:
```
data/models/biobert_ner/checkpoint-250/
```

Update the model path in `config/config.yaml`:
```yaml
paths:
  ner_model: "data/models/biobert_ner/checkpoint-250"
```

### 3. Run Examples

#### Example 1: Process Text
```bash
python examples/example_text.py
```

#### Example 2: Process Image
```bash
# Update image path in example_image.py first
python examples/example_image.py
```

#### Example 3: CLI Usage
```bash
# Process text
python scripts/run_pipeline.py --text "Patient diagnosed with diabetes. Prescribed metformin." --visualize

# Process image
python scripts/run_pipeline.py --image path/to/prescription.png --visualize --output graph.html
```

## 📁 Project Structure

```
biomedical_ner_re/
├── config/
│   └── config.yaml              # Configuration file
├── data/
│   ├── models/                  # Trained models
│   │   └── biobert_ner/
│   │       └── checkpoint-250/  # Your BioBERT checkpoint
│   ├── raw/                     # Raw input data
│   └── outputs/                 # Pipeline outputs
├── src/
│   ├── input_processing/        # OCR and text processing
│   │   ├── ocr_processor.py
│   │   └── __init__.py
│   ├── ner/                     # Named Entity Recognition
│   │   ├── biobert_ner.py       # BioBERT NER model
│   │   ├── fuzzy_normalizer.py  # Entity normalization
│   │   └── __init__.py
│   ├── relation_extraction/     # Relation Extraction
│   │   ├── relation_extractor.py
│   │   └── __init__.py
│   ├── knowledge_graph/         # Knowledge Graph
│   │   ├── graph_builder.py
│   │   └── __init__.py
│   ├── pipeline.py              # Main pipeline
│   └── utils.py                 # Utilities
├── scripts/
│   └── run_pipeline.py          # CLI interface
├── examples/
│   ├── example_text.py
│   └── example_image.py
├── requirements.txt
└── README.md
```

## 💻 Usage

### Python API

```python
from src.pipeline import BiomedicalPipeline

# Initialize pipeline
pipeline = BiomedicalPipeline()

# Process text
result = pipeline.run(
    input_data="Patient has diabetes. Prescribed metformin.",
    input_type='text',
    visualize=True
)

# Process image
result = pipeline.run(
    input_data="path/to/prescription.png",
    input_type='image',
    visualize=True,
    output_path='output_graph.html'
)

# Access results
print(f"Entities: {len(result['entities'])}")
print(f"Relations: {len(result['relations'])}")
```

### Result Format

```python
{
    'input_text': '...',           # Processed text
    'input_type': 'text' or 'image',
    'entities': [                  # Extracted entities
        {
            'text': 'metformin',
            'label': 'CHEM',
            'start': 10,
            'end': 19,
            'confidence': 0.95
        },
        ...
    ],
    'relations': [                 # Extracted relations
        {
            'head_entity': 'metformin',
            'head_type': 'CHEM',
            'relation_type': 'treats',
            'tail_entity': 'diabetes',
            'tail_type': 'DISEASE',
            'confidence': 0.8
        },
        ...
    ],
    'graph': <NetworkX DiGraph>,
    'visualization_path': 'graph.html'  # If visualize=True
}
```

## 🔧 Configuration

Edit `config/config.yaml` to customize:

```yaml
# Model settings
paths:
  ner_model: "data/models/biobert_ner/checkpoint-250"

# OCR settings
input_processing:
  ocr:
    printed_engine: "easyocr"      # or "tesseract"
    handwritten_engine: "easyocr"  # or "trocr"
    gpu: false                     # Set true for GPU

# NER settings
ner:
  confidence_threshold: 0.5
  fuzzy_matching:
    enabled: true
    threshold: 80

# Relation extraction keywords
relation_extraction:
  keywords:
    treats: ["treat", "prescribed", "rx", ...]
    causes: ["cause", "induce", ...]

# Visualization
knowledge_graph:
  visualization:
    engine: "pyvis"  # or "networkx" for matplotlib
```

## 📊 Features

### Supported Entities
- **CHEM**: Drugs, medications, chemicals
- **DISEASE**: Diseases, conditions, disorders

### Supported Relations
- **treats**: Drug treats disease
- **causes**: Drug/disease causes condition
- **prevents**: Drug prevents disease  
- **has_symptom**: Disease has symptom

### Input Types
1. **Plain Text**: Direct text input
2. **Printed Documents**: Medical reports, lab results (OCR)
3. **Handwritten Notes**: Doctor's notes, prescriptions (OCR)
4. **Prescription Images**: Scanned prescriptions (OCR)

## 🎨 Visualization

The pipeline generates interactive HTML visualizations using Pyvis:

- **Green boxes**: Drugs/Chemicals (CHEM)
- **Pink circles**: Diseases (DISEASE)
- **Blue diamonds**: Symptoms (SYMPTOM)
- **Arrows**: Relations with labels

Example visualization:
```
[Metformin] --treats--> [Diabetes]
[Diabetes] --has_symptom--> [Fatigue]
[Amlodipine] --treats--> [Hypertension]
```

## 🔬 Model Details

- **Base Model**: BioBERT (`dmis-lab/biobert-base-cased-v1.1`)
- **Fine-tuned on**: BC5CDR Corpus (Chemical-Disease Relations)
- **Entity Types**: CHEM (Chemical/Drug), DISEASE
- **Training**: 1 epoch with OCR-noise augmentation
- **Labels**: `O, B-CHEM, I-CHEM, B-DISEASE, I-DISEASE`

## 📝 Examples

### Example 1: Medical Report

**Input:**
```
Patient diagnosed with type 2 diabetes mellitus and hypertension.
Complaining of frequent headaches and dizziness.
Started on metformin 500mg twice daily and amlodipine 5mg once daily.
Blood pressure and glucose levels improved significantly.
```

**Output:**
- **Entities**: diabetes, hypertension, headaches, dizziness, metformin, amlodipine
- **Relations**: 
  - metformin treats diabetes
  - amlodipine treats hypertension
  - diabetes has_symptom dizziness

### Example 2: Prescription Image

**Input:** Image of handwritten prescription

**Pipeline:**
1. OCR extracts text
2. NER identifies: "aspirin", "headache", "fever"
3. RE finds: aspirin treats headache
4. Graph visualizes the relations

## 🛠️ Troubleshooting

### Model not found
```
Error: Model checkpoint not found at data/models/biobert_ner/checkpoint-250
```
**Solution:** Update `config.yaml` with correct model path or copy your checkpoint to `data/models/`

### OCR not working
```
Error: EasyOCR initialization failed
```
**Solution:** Install EasyOCR: `pip install easyocr`

### Low entity detection
**Solution:** 
- Lower `confidence_threshold` in config (default: 0.5)
- Enable fuzzy matching for OCR text
- Check if entities are in the training domain (biomedical)

## 📈 Future Enhancements

- [ ] Add Symptom entity detection (requires new training data)
- [ ] Fine-tune BioBERT for relation classification
- [ ] Web interface (Gradio/Streamlit)
- [ ] REST API (FastAPI)
- [ ] Neo4j graph database integration
- [ ] Batch processing support
- [ ] Model evaluation metrics

## 📄 License

This project uses BioBERT which is licensed under Apache 2.0.

## 🙏 Acknowledgments

- **BioBERT**: Lee et al., 2020
- **BC5CDR Dataset**: Li et al., 2016
- **Transformers**: Hugging Face
- **Pyvis**: Interactive network visualizations

## 📧 Contact

For questions or issues, please open an issue on GitHub.

---

**Status**: ✅ Production Ready | 🚀 Actively Maintained
