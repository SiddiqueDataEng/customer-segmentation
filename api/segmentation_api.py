"""
Customer Segmentation REST API
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.segmentation_model import CustomerSegmentation

app = Flask(__name__)
CORS(app)

# Load model (in production, load from persistent storage)
model = None

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'healthy', 'service': 'Customer Segmentation API'})

@app.route('/api/v1/segment/predict', methods=['POST'])
def predict_segment():
    """Predict customer segment"""
    try:
        data = request.get_json()
        df = pd.DataFrame([data])
        
        if model is None:
            return jsonify({'error': 'Model not loaded'}), 500
        
        segment = model.predict(df)[0]
        segment_names = model.assign_segment_names(df)
        
        return jsonify({
            'success': True,
            'segment_id': int(segment),
            'segment_name': segment_names.get(segment, f'Segment {segment}'),
            'recommendations': model.get_segment_recommendations(segment_names.get(segment, ''))
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
