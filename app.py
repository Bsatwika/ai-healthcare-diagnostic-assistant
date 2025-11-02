from flask import Flask, request, render_template_string
import tensorflow as tf, numpy as np
from PIL import Image
import io, os

MODEL_PATH = 'models/cnn.keras'
app = Flask(__name__)
model = tf.keras.models.load_model(MODEL_PATH)

HTML = """
<!doctype html><title>Healthcare Diagnostic Assistant</title>
<h3>Upload Chest X-ray (jpg/png)</h3>
<form method=post enctype=multipart/form-data>
<input type=file name=file><button>Predict</button>
</form>
{% if p is not none %}
<p><b>Prediction:</b> {{ 'Pneumonia' if p>0.5 else 'Normal' }} (score={{ '%.2f' % p }})</p>
{% endif %}
"""

def prep(img, size=180):
    img = img.resize((size,size)).convert('RGB')
    arr = np.array(img)/255.0
    return np.expand_dims(arr, 0)

@app.route('/', methods=['GET','POST'])
def home():
    p = None
    if request.method=='POST' and 'file' in request.files:
        img = Image.open(io.BytesIO(request.files['file'].read()))
        x = prep(img); p = float(model.predict(x, verbose=0)[0][0])
    return render_template_string(HTML, p=p)

if __name__ == '__main__':
    app.run(debug=True)
