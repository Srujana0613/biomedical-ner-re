import os
import sys
from pathlib import Path

print("🔍 Checking your setup...\n")

# Check current directory
current_dir = Path.cwd()
print(f"📁 Current directory: {current_dir}")

# Check if src folder exists
src_folder = current_dir / "src"
if src_folder.exists():
    print(f"✅ src/ folder found at: {src_folder}")
else:
    print(f"❌ src/ folder NOT found!")
    print(f"   Please navigate to the biomedical_ner_re folder first")
    sys.exit(1)

# Check if pipeline.py exists
pipeline_file = src_folder / "pipeline.py"
if pipeline_file.exists():
    print(f"✅ pipeline.py found")
else:
    print(f"❌ pipeline.py NOT found!")
    sys.exit(1)

# Try importing
try:
    from src.pipeline import BiomedicalPipeline
    print(f"✅ Successfully imported BiomedicalPipeline")
except Exception as e:
    print(f"❌ Import failed: {e}")
    sys.exit(1)

# Try initializing
try:
    pipeline = BiomedicalPipeline()
    print(f"✅ Successfully initialized pipeline!")
    print(f"\n🎉 Your setup is PERFECT! Ready to use!")
except Exception as e:
    print(f"❌ Initialization failed: {e}")
    print(f"\nCheck if your model is at: data/models/biobert_ner/checkpoint-250/")