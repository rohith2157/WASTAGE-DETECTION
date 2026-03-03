"""
Waste Classification - Configuration Arguments
===============================================
Centralized configuration for webcam inference.

Usage:
    from argument import get_config
    config = get_config()
    
    # Or use command line:
    python argument.py --help
"""

import argparse

# ============================================
# RECOMMENDED THRESHOLD VALUES
# ============================================
# Based on Session 6 Evaluation Results:
#
# Threshold | Accuracy | Coverage | Rejected
# ---------|----------|----------|----------
#   50%    |  94.2%   |  98.4%   |   1.6%
#   60%    |  95.2%   |  96.4%   |   3.6%
#   70%    |  95.9%   |  94.3%   |   5.7%    <- Balanced
#   75%    |  ~96%    |  ~93%    |   ~7%     <- RECOMMENDED
#   80%    |  96.6%   |  91.5%   |   8.5%
#   90%    |  97.5%   |  87.3%   |  12.7%    <- High accuracy
#
# RECOMMENDATION: Use 0.75 for best balance of accuracy and coverage
# ============================================

# Default configuration values
DEFAULTS = {
    # Model paths
    'model_path': 'trained_model_local/waste_classifier.keras',
    'tflite_path': 'trained_model_local/waste_classifier.tflite',
    'labels_path': 'trained_model_local/labels.txt',
    
    # Inference settings
    'threshold': 0.75,  # RECOMMENDED: Best balance
    'image_size': (224, 224),
    
    # Camera settings
    'camera_index': 0,
    'camera_width': 640,
    'camera_height': 480,
    'target_fps': 30,
    
    # Display settings
    'show_fps': True,
    'show_legend': False,
    'smoothing_window': 5,
    
    # Class names
    'class_names': [
        'battery',
        'biological', 
        'clothes',
        'metal',
        'paper',
        'plastic',
        'white-glass'
    ],
    
    # Class colors (BGR for OpenCV)
    'class_colors': {
        'battery': (0, 165, 255),      # Orange
        'biological': (0, 255, 0),     # Green
        'clothes': (255, 0, 255),      # Magenta
        'metal': (128, 128, 128),      # Gray
        'paper': (0, 255, 255),        # Yellow
        'plastic': (255, 0, 0),        # Blue
        'white-glass': (255, 255, 255) # White
    }
}


def get_argument_parser():
    """Create and return argument parser."""
    parser = argparse.ArgumentParser(
        description='Waste Classification Configuration',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Model arguments
    model_group = parser.add_argument_group('Model Settings')
    model_group.add_argument(
        '--model', '-m',
        type=str,
        default=DEFAULTS['model_path'],
        help='Path to Keras model file'
    )
    model_group.add_argument(
        '--tflite',
        type=str,
        default=DEFAULTS['tflite_path'],
        help='Path to TFLite model file'
    )
    model_group.add_argument(
        '--labels', '-l',
        type=str,
        default=DEFAULTS['labels_path'],
        help='Path to labels text file'
    )
    
    # Inference arguments
    inference_group = parser.add_argument_group('Inference Settings')
    inference_group.add_argument(
        '--threshold', '-t',
        type=float,
        default=DEFAULTS['threshold'],
        help='Confidence threshold (0.0-1.0). Recommended: 0.75'
    )
    inference_group.add_argument(
        '--smoothing', '-s',
        type=int,
        default=DEFAULTS['smoothing_window'],
        help='Prediction smoothing window (frames)'
    )
    
    # Camera arguments
    camera_group = parser.add_argument_group('Camera Settings')
    camera_group.add_argument(
        '--camera', '-c',
        type=int,
        default=DEFAULTS['camera_index'],
        help='Camera device index'
    )
    camera_group.add_argument(
        '--width', '-W',
        type=int,
        default=DEFAULTS['camera_width'],
        help='Camera width'
    )
    camera_group.add_argument(
        '--height', '-H',
        type=int,
        default=DEFAULTS['camera_height'],
        help='Camera height'
    )
    camera_group.add_argument(
        '--fps', '-f',
        type=int,
        default=DEFAULTS['target_fps'],
        help='Target FPS'
    )
    
    # Display arguments
    display_group = parser.add_argument_group('Display Settings')
    display_group.add_argument(
        '--no-fps',
        action='store_true',
        help='Hide FPS counter'
    )
    display_group.add_argument(
        '--legend',
        action='store_true',
        help='Show class legend'
    )
    
    # Output arguments
    output_group = parser.add_argument_group('Output Settings')
    output_group.add_argument(
        '--save',
        type=str,
        default=None,
        help='Save video to file (e.g., output.mp4)'
    )
    output_group.add_argument(
        '--output-dir',
        type=str,
        default='output',
        help='Output directory for saved files'
    )
    
    return parser


def get_config():
    """Parse arguments and return configuration dictionary."""
    parser = get_argument_parser()
    args = parser.parse_args()
    
    # Merge with defaults
    config = DEFAULTS.copy()
    config.update({
        'model_path': args.model,
        'tflite_path': args.tflite,
        'labels_path': args.labels,
        'threshold': args.threshold,
        'smoothing_window': args.smoothing,
        'camera_index': args.camera,
        'camera_width': args.width,
        'camera_height': args.height,
        'target_fps': args.fps,
        'show_fps': not args.no_fps,
        'show_legend': args.legend,
        'save_path': args.save,
        'output_dir': args.output_dir
    })
    
    return config


def print_config(config):
    """Print configuration in a formatted way."""
    print("\n" + "="*50)
    print("WASTE CLASSIFICATION CONFIGURATION")
    print("="*50)
    print(f"Model:      {config['model_path']}")
    print(f"Labels:     {config['labels_path']}")
    print(f"Threshold:  {config['threshold']:.0%}")
    print(f"Image Size: {config['image_size']}")
    print(f"Camera:     {config['camera_index']}")
    print(f"Resolution: {config['camera_width']}x{config['camera_height']}")
    print(f"Target FPS: {config['target_fps']}")
    print(f"Smoothing:  {config['smoothing_window']} frames")
    print("="*50 + "\n")


# Main execution for testing
if __name__ == "__main__":
    config = get_config()
    print_config(config)
    
    print("Threshold Recommendations:")
    print("-" * 40)
    print("0.50 - Low:  More detections, less accurate (94%)")
    print("0.70 - Med:  Balanced (96% accuracy)")
    print("0.75 - BEST: Recommended balance (96%+ accuracy)")
    print("0.80 - High: Fewer uncertain, more accurate (97%)")
    print("0.90 - Max:  Highest accuracy, rejects more (97.5%)")
