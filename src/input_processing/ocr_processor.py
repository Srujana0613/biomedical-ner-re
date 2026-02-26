"""
OCR module for extracting text from images (printed and handwritten)
"""
import cv2
import numpy as np
from PIL import Image
from pathlib import Path
from typing import Union, Tuple
import sys
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.utils import logger

class OCRProcessor:
    """Handle OCR for both printed and handwritten text"""
    
    def __init__(self, engine: str = "easyocr", languages: list = ["en"], gpu: bool = False):
        """
        Initialize OCR processor
        
        Args:
            engine: 'easyocr' or 'tesseract'
            languages: List of languages
            gpu: Use GPU for processing
        """
        self.engine = engine
        self.languages = languages
        self.gpu = gpu
        self.reader = None
        
        if engine == "easyocr":
            self._init_easyocr()
    
    def _init_easyocr(self):
        """Initialize EasyOCR reader"""
        try:
            import easyocr
            logger.info(f"Initializing EasyOCR with languages: {self.languages}")
            self.reader = easyocr.Reader(self.languages, gpu=self.gpu)
        except Exception as e:
            logger.error(f"Failed to initialize EasyOCR: {e}")
            raise
    
    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess image for better OCR results
        
        Args:
            image: Input image as numpy array
            
        Returns:
            Preprocessed image
        """
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Denoise
        denoised = cv2.fastNlMeansDenoising(gray, h=10)
        
        # Increase contrast
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(denoised)
        
        # Binarization
        _, binary = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        return binary
    
    def extract_text(self, image_path: Union[str, Path]) -> Tuple[str, float]:
        """
        Extract text from image
        
        Args:
            image_path: Path to image file
            
        Returns:
            Tuple of (extracted_text, confidence)
        """
        try:
            # Load image
            if isinstance(image_path, (str, Path)):
                image = cv2.imread(str(image_path))
            else:
                image = image_path
            
            if image is None:
                raise ValueError(f"Failed to load image: {image_path}")
            
            # Preprocess
            processed = self.preprocess_image(image)
            
            # Extract text based on engine
            if self.engine == "easyocr":
                return self._extract_with_easyocr(processed)
            elif self.engine == "tesseract":
                return self._extract_with_tesseract(processed)
            else:
                raise ValueError(f"Unknown OCR engine: {self.engine}")
                
        except Exception as e:
            logger.error(f"OCR extraction failed: {e}")
            return "", 0.0
    
    def _extract_with_easyocr(self, image: np.ndarray) -> Tuple[str, float]:
        """Extract text using EasyOCR"""
        if self.reader is None:
            self._init_easyocr()
        
        results = self.reader.readtext(image)
        
        if not results:
            return "", 0.0
        
        # Combine all detected text
        text_parts = []
        confidences = []
        
        for detection in results:
            bbox, text, confidence = detection
            text_parts.append(text)
            confidences.append(confidence)
        
        combined_text = " ".join(text_parts)
        avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0
        
        return combined_text, avg_confidence
    
    def _extract_with_tesseract(self, image: np.ndarray) -> Tuple[str, float]:
        """Extract text using Tesseract"""
        try:
            import pytesseract
            
            # Get text and confidence
            text = pytesseract.image_to_string(image)
            data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)
            
            # Calculate average confidence
            confidences = [int(conf) for conf in data['conf'] if int(conf) > 0]
            avg_confidence = sum(confidences) / len(confidences) / 100.0 if confidences else 0.0
            
            return text.strip(), avg_confidence
            
        except Exception as e:
            logger.error(f"Tesseract OCR failed: {e}")
            return "", 0.0
    
    def clean_ocr_text(self, text: str) -> str:
        """
        Clean OCR output text
        
        Args:
            text: Raw OCR text
            
        Returns:
            Cleaned text
        """
        import re
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special OCR artifacts
        text = re.sub(r'[|`~]', '', text)
        
        # Fix common OCR mistakes
        replacements = {
            'l0': '10',
            'O0': '00',
            'rn': 'm',
        }
        
        for wrong, correct in replacements.items():
            text = text.replace(wrong, correct)
        
        return text.strip()


def extract_text_from_image(
    image_path: Union[str, Path],
    engine: str = "easyocr",
    gpu: bool = False
) -> Tuple[str, float]:
    """
    Convenience function to extract text from image
    
    Args:
        image_path: Path to image
        engine: OCR engine to use
        gpu: Use GPU
        
    Returns:
        Tuple of (text, confidence)
    """
    ocr = OCRProcessor(engine=engine, gpu=gpu)
    text, confidence = ocr.extract_text(image_path)
    cleaned_text = ocr.clean_ocr_text(text)
    
    logger.info(f"OCR extracted text (confidence: {confidence:.2%}): {cleaned_text[:100]}...")
    
    return cleaned_text, confidence
