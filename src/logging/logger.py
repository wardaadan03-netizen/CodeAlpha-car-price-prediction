import logging
import logging.config
import json
import yaml
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional
import traceback
import sys

class StructuredLogger:
    """Production-grade structured logging with JSON output"""
    
    def __init__(self, name: str, config_path: Optional[str] = None):
        self.logger = logging.getLogger(name)
        self.name = name
        
        if config_path and Path(config_path).exists():
            self._load_config(config_path)
        else:
            self._setup_default_config()
        
        # Add structured logging adapter
        self.structured = logging.LoggerAdapter(self.logger, {})
        
    def _setup_default_config(self):
        """Setup default logging configuration"""
        self.logger.setLevel(logging.INFO)
        
        # Console handler with JSON format
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(self._json_formatter())
        self.logger.addHandler(console_handler)
        
        # File handler for persistent logs
        file_handler = logging.FileHandler('logs/app.log')
        file_handler.setFormatter(self._json_formatter())
        self.logger.addHandler(file_handler)
        
        # Error file handler
        error_handler = logging.FileHandler('logs/error.log')
        error_handler.setLevel(logging.ERROR)
        error_handler.setFormatter(self._json_formatter())
        self.logger.addHandler(error_handler)
    
    def _load_config(self, config_path: str):
        """Load logging config from YAML file"""
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
            logging.config.dictConfig(config)
    
    def _json_formatter(self):
        """Create JSON formatter"""
        class JSONFormatter(logging.Formatter):
            def format(self, record):
                log_entry = {
                    'timestamp': datetime.utcnow().isoformat(),
                    'level': record.levelname,
                    'logger': record.name,
                    'message': record.getMessage(),
                    'module': record.module,
                    'function': record.funcName,
                    'line': record.lineno
                }
                
                # Add exception info if present
                if record.exc_info:
                    log_entry['exception'] = {
                        'type': record.exc_info[0].__name__,
                        'message': str(record.exc_info[1]),
                        'traceback': traceback.format_exc()
                    }
                
                # Add extra fields
                if hasattr(record, 'extra_data'):
                    log_entry['extra'] = record.extra_data
                
                return json.dumps(log_entry)
        
        return JSONFormatter()
    
    def _add_extra(self, extra: Dict[str, Any] = None):
        """Add extra context to log record"""
        if extra:
            return {'extra_data': extra}
        return {}
    
    def info(self, message: str, extra: Dict[str, Any] = None):
        """Log info level with structured data"""
        self.logger.info(message, extra=self._add_extra(extra))
    
    def warning(self, message: str, extra: Dict[str, Any] = None):
        """Log warning level with structured data"""
        self.logger.warning(message, extra=self._add_extra(extra))
    
    def error(self, message: str, extra: Dict[str, Any] = None):
        """Log error level with structured data"""
        self.logger.error(message, extra=self._add_extra(extra))
    
    def debug(self, message: str, extra: Dict[str, Any] = None):
        """Log debug level with structured data"""
        self.logger.debug(message, extra=self._add_extra(extra))
    
    def critical(self, message: str, extra: Dict[str, Any] = None):
        """Log critical level with structured data"""
        self.logger.critical(message, extra=self._add_extra(extra))
    
    def log_model_training(self, model_name: str, params: Dict, metrics: Dict):
        """Specialized logging for model training"""
        self.info(
            f"Model training completed: {model_name}",
            extra={
                'event_type': 'model_training',
                'model_name': model_name,
                'parameters': params,
                'metrics': metrics
            }
        )
    
    def log_prediction(self, input_features: Dict, prediction: float, confidence: float):
        """Specialized logging for predictions"""
        self.info(
            "Prediction made",
            extra={
                'event_type': 'prediction',
                'input_summary': {k: v for k, v in input_features.items() if k in ['Brand', 'Year', 'Kms_Driven']},
                'prediction': prediction,
                'confidence': confidence
            }
        )
    
    def log_api_call(self, endpoint: str, method: str, status_code: int, duration_ms: float):
        """Specialized logging for API calls"""
        self.info(
            f"API call: {method} {endpoint}",
            extra={
                'event_type': 'api_call',
                'endpoint': endpoint,
                'method': method,
                'status_code': status_code,
                'duration_ms': duration_ms
            }
        )
    
    def log_data_validation(self, dataset_name: str, validation_report: Dict):
        """Specialized logging for data validation"""
        is_valid = validation_report.get('overall_valid', False)
        level = logging.INFO if is_valid else logging.WARNING
        
        self.logger.log(
            level,
            f"Data validation: {dataset_name}",
            extra=self._add_extra({
                'event_type': 'data_validation',
                'dataset': dataset_name,
                'valid': is_valid,
                'num_errors': len(validation_report.get('schema_validation', {}).get('errors', [])),
                'num_warnings': len(validation_report.get('schema_validation', {}).get('warnings', []))
            })
        )

# Global logger instance
logger = StructuredLogger('car_price_predictor')

# Convenience functions
def get_logger(name: str = None) -> StructuredLogger:
    """Get logger instance"""
    if name:
        return StructuredLogger(name)
    return logger

                