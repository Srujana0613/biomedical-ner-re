"""
Named Entity Recognition using fine-tuned BioBERT
"""
import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification
from pathlib import Path
from typing import List, Tuple, Dict
import sys
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.utils import logger

class BioBERTNER:
    """BioBERT-based Named Entity Recognition for biomedical entities"""
    
    def __init__(
        self,
        model_path: str,
        base_model: str = "dmis-lab/biobert-base-cased-v1.1",
        device: str = None
    ):
        """
        Initialize BioBERT NER model
        
        Args:
            model_path: Path to fine-tuned model checkpoint
            base_model: Base BioBERT model name
            device: Device to use (cuda/cpu)
        """
        self.model_path = Path(model_path)
        self.base_model = base_model
        
        # Set device
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        
        logger.info(f"Using device: {self.device}")
        
        # Load model and tokenizer
        self._load_model()
    
    def _load_model(self):
        """Load the fine-tuned model and tokenizer"""
        try:
            logger.info(f"Loading tokenizer from: {self.base_model}")
            self.tokenizer = AutoTokenizer.from_pretrained(self.base_model)
            
            logger.info(f"Loading model from: {self.model_path}")
            self.model = AutoModelForTokenClassification.from_pretrained(
                str(self.model_path),
                local_files_only=True
            )
            
            self.model.to(self.device)
            self.model.eval()
            
            # Get label mapping
            self.id2label = self.model.config.id2label
            self.label2id = self.model.config.label2id
            
            logger.info(f"Model loaded successfully. Labels: {list(self.id2label.values())}")
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def predict(self, text: str, confidence_threshold: float = 0.5) -> List[Dict]:
        """
        Predict entities in text
        
        Args:
            text: Input text
            confidence_threshold: Minimum confidence for entity
            
        Returns:
            List of entities with format:
            [
                {
                    'text': 'aspirin',
                    'label': 'CHEM',
                    'start': 0,
                    'end': 7,
                    'confidence': 0.95
                },
                ...
            ]
        """
        # Tokenize
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            return_offsets_mapping=True
        )
        
        offset_mapping = inputs.pop("offset_mapping")[0]
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Predict
        with torch.no_grad():
            outputs = self.model(**inputs)
            predictions = torch.argmax(outputs.logits, dim=-1)[0]
            probabilities = torch.softmax(outputs.logits, dim=-1)[0]
        
        # Extract entities
        entities = []
        current_entity = {
            'text': '',
            'label': None,
            'start': None,
            'end': None,
            'confidence': 0.0
        }
        
        tokens = self.tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
        
        for idx, (token, pred_id, offset) in enumerate(zip(tokens, predictions, offset_mapping)):
            if token in ["[CLS]", "[SEP]", "[PAD]"]:
                continue
            
            label = self.id2label[int(pred_id)]
            confidence = float(probabilities[idx][pred_id])
            
            # Skip low confidence or 'O' labels
            if label == "O" or confidence < confidence_threshold:
                if current_entity['text']:
                    entities.append(current_entity.copy())
                    current_entity = {'text': '', 'label': None, 'start': None, 'end': None, 'confidence': 0.0}
                continue
            
            # Handle B- (beginning) tags
            if label.startswith("B-"):
                if current_entity['text']:
                    entities.append(current_entity.copy())
                
                entity_type = label[2:]  # Remove B- prefix
                start, end = offset
                
                current_entity = {
                    'text': text[start:end],
                    'label': entity_type,
                    'start': int(start),
                    'end': int(end),
                    'confidence': confidence
                }
            
            # Handle I- (inside) tags
            elif label.startswith("I-") and current_entity['text']:
                entity_type = label[2:]
                
                # Continue if same entity type
                if entity_type == current_entity['label']:
                    start, end = offset
                    current_entity['end'] = int(end)
                    current_entity['text'] = text[current_entity['start']:current_entity['end']]
                    # Update confidence (average)
                    current_entity['confidence'] = (current_entity['confidence'] + confidence) / 2
        
        # Add last entity
        if current_entity['text']:
            entities.append(current_entity)
        
        logger.info(f"Extracted {len(entities)} entities from text")
        
        return entities
    
    def predict_simple(self, text: str) -> List[Tuple[str, str]]:
        """
        Simple prediction returning (entity_text, label) tuples
        
        Args:
            text: Input text
            
        Returns:
            List of (entity, label) tuples
        """
        entities = self.predict(text)
        return [(e['text'], e['label']) for e in entities]


def predict_entities(
    text: str,
    model_path: str,
    confidence_threshold: float = 0.5
) -> List[Dict]:
    """
    Convenience function to predict entities
    
    Args:
        text: Input text
        model_path: Path to model checkpoint
        confidence_threshold: Minimum confidence
        
    Returns:
        List of entity dictionaries
    """
    ner = BioBERTNER(model_path)
    return ner.predict(text, confidence_threshold)
