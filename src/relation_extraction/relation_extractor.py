"""
Rule-based Relation Extraction for biomedical entities
"""
import re
from typing import List, Dict
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.utils import logger

# Import nltk sentence tokenizer
try:
    import nltk
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        logger.info("Downloading NLTK punkt tokenizer...")
        nltk.download('punkt', quiet=True)
    from nltk.tokenize import sent_tokenize
except Exception as e:
    logger.warning(f"NLTK not available: {e}. Using simple sentence splitting.")
    def sent_tokenize(text):
        return text.split('.')


class RelationExtractor:
    """Extract relations between biomedical entities using rule-based patterns"""
    
    def __init__(self, keywords: Dict[str, List[str]] = None):
        """
        Initialize relation extractor
        
        Args:
            keywords: Dictionary of relation types and their keywords
        """
        # Default keyword patterns
        self.keywords = keywords or {
            'treats': [
                'treat', 'treated', 'treatment', 'reduce', 'reduced',
                'improve', 'improved', 'control', 'controlled',
                'prescribed', 'initiated', 'given', 'administered',
                'rx', 'tab', 'tablet', 'capsule', 'for', 'for the treatment'
            ],
            'causes': [
                'cause', 'caused', 'induce', 'induced', 'lead to',
                'leads to', 'responsible for', 'result in', 'results in'
            ],
            'prevents': [
                'prevent', 'prevents', 'prevented', 'prevention',
                'prophylaxis', 'prophylactic'
            ],
            'has_symptom': [
                'complain', 'complained', 'symptom', 'symptoms',
                'presented with', 'presents with', 'associated with',
                'c o', 'c/o', 'suffering from', 'suffers from',
                'characterized by', 'manifests as'
            ]
        }
    
    def normalize_text(self, text: str) -> str:
        """Normalize text for pattern matching"""
        text = text.lower()
        text = re.sub(r'[^a-z0-9\s/]', ' ', text)
        text = re.sub(r'\s+', ' ', text)
        return text.strip()
    
    def extract_relations(
        self,
        entities: List[Dict],
        text: str
    ) -> List[Dict]:
        """
        Extract relations between entities
        
        Args:
            entities: List of entity dictionaries from NER
            text: Original text
            
        Returns:
            List of relation dictionaries with format:
            [
                {
                    'head_entity': 'aspirin',
                    'head_type': 'CHEM',
                    'relation_type': 'treats',
                    'tail_entity': 'headache',
                    'tail_type': 'DISEASE',
                    'confidence': 0.9
                },
                ...
            ]
        """
        relations = []
        text_norm = self.normalize_text(text)
        
        # Split into sentences for context
        try:
            sentences = sent_tokenize(text_norm)
        except:
            sentences = [text_norm]
        
        # Separate entities by type
        chem_entities = [e for e in entities if e['label'] == 'CHEM']
        disease_entities = [e for e in entities if e['label'] == 'DISEASE']
        
        # Extract CHEM -> DISEASE relations
        for chem in chem_entities:
            for disease in disease_entities:
                chem_text = self.normalize_text(chem['text'])
                disease_text = self.normalize_text(disease['text'])
                
                # Check if both entities appear in same sentence
                for sentence in sentences:
                    if chem_text in sentence and disease_text in sentence:
                        
                        # Check for relation keywords
                        relation_type = self._find_relation_type(sentence)
                        
                        if relation_type:
                            relations.append({
                                'head_entity': chem['text'],
                                'head_type': 'CHEM',
                                'relation_type': relation_type,
                                'tail_entity': disease['text'],
                                'tail_type': 'DISEASE',
                                'confidence': 0.8,  # Rule-based confidence
                                'context': sentence
                            })
        
        # Extract DISEASE -> symptom relations
        # Note: Since we don't have symptom entities, we'll extract general symptom patterns
        for disease in disease_entities:
            disease_text = self.normalize_text(disease['text'])
            
            for sentence in sentences:
                if disease_text in sentence:
                    # Check for symptom keywords
                    if any(kw in sentence for kw in self.keywords['has_symptom']):
                        # Extract potential symptom words after disease
                        symptom = self._extract_symptom_from_sentence(sentence, disease_text)
                        
                        if symptom:
                            relations.append({
                                'head_entity': disease['text'],
                                'head_type': 'DISEASE',
                                'relation_type': 'has_symptom',
                                'tail_entity': symptom,
                                'tail_type': 'SYMPTOM',
                                'confidence': 0.6,  # Lower confidence for extracted symptoms
                                'context': sentence
                            })
        
        # Remove duplicates
        unique_relations = self._remove_duplicates(relations)
        
        logger.info(f"Extracted {len(unique_relations)} relations")
        
        return unique_relations
    
    def _find_relation_type(self, sentence: str) -> str:
        """Find relation type based on keywords in sentence"""
        for relation_type, keywords in self.keywords.items():
            if any(kw in sentence for kw in keywords):
                return relation_type
        return None
    
    def _extract_symptom_from_sentence(self, sentence: str, disease: str) -> str:
        """Extract symptom description from sentence"""
        # Common symptom words
        symptom_words = [
            'pain', 'ache', 'fever', 'nausea', 'vomiting', 'dizziness',
            'headache', 'fatigue', 'weakness', 'cough', 'breathlessness',
            'swelling', 'rash', 'itching', 'bleeding', 'numbness'
        ]
        
        words = sentence.split()
        for word in words:
            if word in symptom_words:
                return word
        
        return None
    
    def _remove_duplicates(self, relations: List[Dict]) -> List[Dict]:
        """Remove duplicate relations"""
        unique = []
        seen = set()
        
        for rel in relations:
            key = (
                rel['head_entity'],
                rel['relation_type'],
                rel['tail_entity']
            )
            
            if key not in seen:
                unique.append(rel)
                seen.add(key)
        
        return unique


def extract_relations(
    entities: List[Dict],
    text: str,
    keywords: Dict[str, List[str]] = None
) -> List[Dict]:
    """
    Convenience function to extract relations
    
    Args:
        entities: List of entities from NER
        text: Original text
        keywords: Optional custom keywords
        
    Returns:
        List of relations
    """
    extractor = RelationExtractor(keywords)
    return extractor.extract_relations(entities, text)
