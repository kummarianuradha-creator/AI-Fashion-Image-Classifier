
import gradio as gr
import tensorflow as tf
import numpy as np
from PIL import Image, ImageOps

model = tf.keras.models.load_model(
    "fashion_mnist_model.keras"
)

class_names = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot"
]

def predict(image):

    if image is None:
        return {}

    image = ImageOps.grayscale(image)
    image = image.resize((28, 28))

    image = np.array(image).astype("float32")
    image = image / 255.0
    image = image.reshape(1, 28, 28, 1)

    predictions = model.predict(image)[0]

    return {
        class_names[i]: float(predictions[i])
        for i in range(10)
    }

app = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil"),
    outputs=gr.Label(num_top_classes=3),
    title="AI Fashion Image Classifier",
    description="Upload a clothing image to predict its category."
)

app.launch(share=True)
