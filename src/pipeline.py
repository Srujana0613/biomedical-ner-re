"""
Unified BioMedical NER & RE Pipeline

This pipeline handles:
1. Text input
2. Printed text images (OCR)
3. Handwritten text images (OCR)
4. Doctor prescriptions (OCR)

Pipeline flow: Input → NER → RE → Knowledge Graph
"""
from pathlib import Path
from typing import Union, Dict, List, Tuple
import sys
sys.path.append(str(Path(__file__).parent.parent))

from src.utils import logger, load_config
from src.input_processing import extract_text_from_image
from src.ner import BioBERTNER, FuzzyNormalizer
from src.relation_extraction import RelationExtractor
from src.knowledge_graph import KnowledgeGraph


class BiomedicalPipeline:
    """
    Unified pipeline for biomedical NER and relation extraction
    """
    
    def __init__(
        self,
        config_path: str = "config/config.yaml",
        model_path: str = None
    ):
        """
        Initialize pipeline
        
        Args:
            config_path: Path to configuration file
            model_path: Path to NER model (overrides config)
        """
        # Load configuration
        self.config = load_config(config_path)
        
        # Get model path
        if model_path is None:
            model_path = self.config['paths']['ner_model']
        
        self.model_path = model_path
        
        # Initialize components
        logger.info("Initializing BioMedical Pipeline...")
        
        # NER model
        self.ner_model = BioBERTNER(model_path=model_path)
        
        # Fuzzy normalizer
        fuzzy_config = self.config['ner'].get('fuzzy_matching', {})
        self.normalizer = FuzzyNormalizer(
            threshold=fuzzy_config.get('threshold', 80)
        ) if fuzzy_config.get('enabled', True) else None
        
        # Relation extractor
        re_keywords = self.config['relation_extraction'].get('keywords', None)
        self.relation_extractor = RelationExtractor(keywords=re_keywords)
        
        # Knowledge graph
        self.knowledge_graph = KnowledgeGraph()
        
        logger.info("Pipeline initialized successfully")
    
    def process_text(
        self,
        text: str,
        normalize_entities: bool = True
    ) -> Dict:
        """
        Process text input
        
        Args:
            text: Input text
            normalize_entities: Apply fuzzy normalization
            
        Returns:
            Dictionary with entities, relations, and graph
        """
        logger.info("Processing text input...")
        
        # 1. NER
        entities = self.ner_model.predict(
            text,
            confidence_threshold=self.config['ner'].get('confidence_threshold', 0.5)
        )
        
        logger.info(f"Extracted {len(entities)} entities")
        
        # 2. Normalize entities
        if normalize_entities and self.normalizer:
            entities = self.normalizer.normalize_entities(entities)
            logger.info("Entities normalized")
        
        # 3. Relation extraction
        relations = self.relation_extractor.extract_relations(entities, text)
        logger.info(f"Extracted {len(relations)} relations")
        
        # 4. Build knowledge graph
        graph = self.knowledge_graph.build_graph(entities, relations)
        
        return {
            'input_text': text,
            'input_type': 'text',
            'entities': entities,
            'relations': relations,
            'graph': graph,
            'status': 'success'
        }
    
    def process_image(
        self,
        image_path: Union[str, Path],
        ocr_engine: str = None,
        normalize_entities: bool = True
    ) -> Dict:
        """
        Process image input (printed or handwritten)
        
        Args:
            image_path: Path to image file
            ocr_engine: OCR engine to use (default from config)
            normalize_entities: Apply fuzzy normalization
            
        Returns:
            Dictionary with OCR text, entities, relations, and graph
        """
        logger.info(f"Processing image: {image_path}")
        
        # Get OCR engine from config if not specified
        if ocr_engine is None:
            ocr_engine = self.config['input_processing']['ocr']['printed_engine']
        
        # 1. OCR
        text, ocr_confidence = extract_text_from_image(
            image_path,
            engine=ocr_engine,
            gpu=self.config['input_processing']['ocr'].get('gpu', False)
        )
        
        if not text.strip():
            logger.warning("No text extracted from image")
            return {
                'input_type': 'image',
                'ocr_text': '',
                'ocr_confidence': 0.0,
                'entities': [],
                'relations': [],
                'graph': None,
                'status': 'failed',
                'error': 'No text extracted from image'
            }
        
        logger.info(f"OCR confidence: {ocr_confidence:.2%}")
        
        # 2. Process extracted text
        result = self.process_text(text, normalize_entities)
        
        # Add OCR info
        result['input_type'] = 'image'
        result['image_path'] = str(image_path)
        result['ocr_text'] = text
        result['ocr_confidence'] = ocr_confidence
        
        return result
    
    def run(
        self,
        input_data: Union[str, Path],
        input_type: str = 'auto',
        normalize_entities: bool = True,
        visualize: bool = False,
        output_path: str = None
    ) -> Dict:
        """
        Run complete pipeline
        
        Args:
            input_data: Text string or path to image
            input_type: 'text', 'image', or 'auto' (detect automatically)
            normalize_entities: Apply fuzzy normalization
            visualize: Create visualization
            output_path: Path to save visualization
            
        Returns:
            Complete pipeline results
        """
        # Auto-detect input type
        if input_type == 'auto':
            if isinstance(input_data, (str, Path)) and Path(input_data).exists():
                input_type = 'image'
            else:
                input_type = 'text'
        
        # Process based on type
        if input_type == 'text':
            result = self.process_text(input_data, normalize_entities)
        elif input_type == 'image':
            result = self.process_image(input_data, normalize_entities=normalize_entities)
        else:
            raise ValueError(f"Invalid input_type: {input_type}")
        
        # Visualize if requested
        if visualize and result.get('graph'):
            if output_path is None:
                output_path = "knowledge_graph.html"
            
            viz_method = self.config['knowledge_graph']['visualization']['engine']
            
            if viz_method == 'pyvis':
                self.knowledge_graph.visualize_pyvis(output_path)
            else:
                self.knowledge_graph.visualize_matplotlib(output_path)
            
            result['visualization_path'] = output_path
        
        return result
    
    def print_results(self, result: Dict):
        """
        Print pipeline results in a readable format
        
        Args:
            result: Pipeline result dictionary
        """
        print("\n" + "="*80)
        print("BIOMEDICAL NER & RE PIPELINE RESULTS")
        print("="*80)
        
        if result.get('input_type') == 'image':
            print(f"\n📷 IMAGE: {result.get('image_path', 'N/A')}")
            print(f"   OCR Confidence: {result.get('ocr_confidence', 0):.2%}")
            print(f"\n📝 EXTRACTED TEXT:")
            print(f"   {result.get('ocr_text', '')[:200]}...")
        else:
            print(f"\n📝 INPUT TEXT:")
            print(f"   {result.get('input_text', '')[:200]}...")
        
        print(f"\n🏷️  ENTITIES ({len(result.get('entities', []))}):")
        for entity in result.get('entities', []):
            print(f"   • {entity['text']:20} | {entity['label']:10} | Confidence: {entity.get('confidence', 0):.2%}")
        
        print(f"\n🔗 RELATIONS ({len(result.get('relations', []))}):")
        for rel in result.get('relations', []):
            print(f"   • {rel['head_entity']} --[{rel['relation_type']}]--> {rel['tail_entity']}")
        
        if result.get('visualization_path'):
            print(f"\n📊 VISUALIZATION: {result['visualization_path']}")
        
        print("\n" + "="*80 + "\n")
