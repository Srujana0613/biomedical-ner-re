"""
Named Entity Recognition module
"""
from .biobert_ner import BioBERTNER, predict_entities
from .fuzzy_normalizer import FuzzyNormalizer, normalize_entity

__all__ = ['BioBERTNER', 'predict_entities', 'FuzzyNormalizer', 'normalize_entity']
