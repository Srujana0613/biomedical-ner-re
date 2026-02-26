"""
Fuzzy matching for entity normalization (handles OCR errors)
"""
from typing import Optional, Dict, List
from fuzzywuzzy import fuzz, process
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.utils import logger

# Drug dictionary for normalization
DRUG_DICTIONARY = [
    # Common drugs
    "aspirin", "ibuprofen", "paracetamol", "acetaminophen",
    "metformin", "insulin", "lisinopril", "amlodipine",
    "atorvastatin", "simvastatin", "omeprazole", "losartan",
    "levothyroxine", "albuterol", "gabapentin", "hydrochlorothiazide",
    "metoprolol", "sertraline", "montelukast", "escitalopram",
    
    # Antibiotics
    "amoxicillin", "azithromycin", "ciprofloxacin", "doxycycline",
    "cephalexin", "penicillin", "erythromycin", "clindamycin",
    
    # Pain medications
    "morphine", "codeine", "tramadol", "oxycodone", "hydrocodone",
    "naproxen", "diclofenac", "celecoxib",
    
    # Cardiovascular
    "warfarin", "clopidogrel", "digoxin", "furosemide", "spironolactone",
    
    # Diabetes
    "glipizide", "glyburide", "sitagliptin", "pioglitazone",
    
    # Mental health
    "fluoxetine", "paroxetine", "venlafaxine", "bupropion",
    "alprazolam", "lorazepam", "clonazepam", "diazepam",
    
    # Others
    "prednisone", "methylprednisolone", "allopurinol", "ranitidine",
    "pantoprazole", "esomeprazole", "cetirizine", "loratadine",
    "fexofenadine", "diphenhydramine"
]

# Disease dictionary for normalization
DISEASE_DICTIONARY = [
    # Common diseases
    "diabetes", "hypertension", "asthma", "copd",
    "heart failure", "coronary artery disease", "myocardial infarction",
    "stroke", "atrial fibrillation", "pneumonia", "bronchitis",
    
    # Chronic conditions
    "arthritis", "osteoarthritis", "rheumatoid arthritis",
    "chronic kidney disease", "chronic liver disease",
    "depression", "anxiety", "bipolar disorder", "schizophrenia",
    
    # Infections
    "urinary tract infection", "tuberculosis", "malaria",
    "dengue fever", "covid-19", "influenza",
    
    # Metabolic
    "obesity", "hyperlipidemia", "hypercholesterolemia",
    "hypothyroidism", "hyperthyroidism",
    
    # Others
    "migraine", "headache", "back pain", "osteoporosis",
    "gastroesophageal reflux disease", "gerd", "peptic ulcer",
    "anemia", "thrombocytopenia", "leukemia", "cancer"
]


class FuzzyNormalizer:
    """Normalize entities using fuzzy matching"""
    
    def __init__(
        self,
        drug_dict: List[str] = None,
        disease_dict: List[str] = None,
        threshold: int = 80
    ):
        """
        Initialize fuzzy normalizer
        
        Args:
            drug_dict: List of standard drug names
            disease_dict: List of standard disease names
            threshold: Minimum fuzzy match score (0-100)
        """
        self.drug_dict = drug_dict or DRUG_DICTIONARY
        self.disease_dict = disease_dict or DISEASE_DICTIONARY
        self.threshold = threshold
        
        # Convert to lowercase for matching
        self.drug_dict_lower = [d.lower() for d in self.drug_dict]
        self.disease_dict_lower = [d.lower() for d in self.disease_dict]
    
    def normalize_entity(
        self,
        entity_text: str,
        entity_type: str
    ) -> Optional[str]:
        """
        Normalize entity using fuzzy matching
        
        Args:
            entity_text: Raw entity text
            entity_type: Entity type (CHEM or DISEASE)
            
        Returns:
            Normalized entity or None if no match
        """
        entity_lower = entity_text.lower().strip()
        
        # Select appropriate dictionary
        if entity_type == "CHEM":
            dictionary = self.drug_dict_lower
        elif entity_type == "DISEASE":
            dictionary = self.disease_dict_lower
        else:
            return entity_text
        
        # Find best match
        result = process.extractOne(
            entity_lower,
            dictionary,
            scorer=fuzz.ratio
        )
        
        if result and result[1] >= self.threshold:
            matched_term, score = result[0], result[1]
            logger.debug(f"Normalized '{entity_text}' → '{matched_term}' (score: {score})")
            return matched_term
        
        # Return original if no good match
        return entity_text
    
    def normalize_entities(
        self,
        entities: List[Dict]
    ) -> List[Dict]:
        """
        Normalize a list of entities
        
        Args:
            entities: List of entity dictionaries
            
        Returns:
            Normalized entities
        """
        normalized = []
        
        for entity in entities:
            entity_copy = entity.copy()
            
            # Try to normalize
            normalized_text = self.normalize_entity(
                entity['text'],
                entity['label']
            )
            
            if normalized_text:
                entity_copy['text'] = normalized_text
                entity_copy['original_text'] = entity['text']
            
            normalized.append(entity_copy)
        
        return normalized


def normalize_entity(
    entity_text: str,
    entity_type: str,
    threshold: int = 80
) -> str:
    """
    Convenience function to normalize single entity
    
    Args:
        entity_text: Entity text
        entity_type: CHEM or DISEASE
        threshold: Fuzzy match threshold
        
    Returns:
        Normalized entity text
    """
    normalizer = FuzzyNormalizer(threshold=threshold)
    return normalizer.normalize_entity(entity_text, entity_type) or entity_text
