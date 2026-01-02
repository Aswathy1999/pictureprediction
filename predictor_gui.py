import tkinter as tk
from PIL import ImageGrab, Image, ImageOps, ImageDraw, ImageFilter, ImageChops, ImageStat, ImageEnhance
import numpy as np
from tensorflow.keras.models import load_model
import pyttsx3

# Load trained model
model = load_model("models/digit_fruit_model.h5")

# Map model output labels
label_map = {
    0: '0', 1: '1', 2: '2', 3: '3', 4: '4',
    5: '5', 6: '6', 7: '7', 8: '8', 9: '9',
    10: 'Apple', 11: 'Banana', 12: 'Grapes', 13: 'Pineapple', 14: 'Strawberry'
}

# Initialize text-to-speech
engine = pyttsx3.init()

def speak_result(label):
    engine.say(label)
    engine.runAndWait()

# GUI Setup
CANVAS_SIZE = 400

window = tk.Tk()
window.title("✏️ Sketch to Predict")
canvas = tk.Canvas(window, width=CANVAS_SIZE, height=CANVAS_SIZE, bg='white')
canvas.pack()

# Drawing function
def draw(event):
    x1, y1 = (event.x - 8), (event.y - 8)
    x2, y2 = (event.x + 8), (event.y + 8)
    canvas.create_oval(x1, y1, x2, y2, fill='black')

canvas.bind("<B1-Motion>", draw)

# Clear canvas
def clear_canvas():
    canvas.delete("all")
    result_label.config(text="Draw and Predict")

# Prediction function
def predict():
    # Capture the canvas image
    x = window.winfo_rootx() + canvas.winfo_x()
    y = window.winfo_rooty() + canvas.winfo_y()
    x1 = x + canvas.winfo_width()
    y1 = y + canvas.winfo_height()

    # Convert canvas to image
    img = ImageGrab.grab().crop((x, y, x1, y1)).convert('L')
    img = Image.eval(img, lambda px: 255 - px)  # Invert: white bg, black line

    # Convert to array and crop to content
    img_np = np.array(img)
    coords = np.column_stack(np.where(img_np < 255))  # Detect drawn pixels

    if coords.size == 0:
        result_label.config(text="Draw something first!")
        return

    # Crop tight to content
    x_min, y_min = coords.min(axis=0)
    x_max, y_max = coords.max(axis=0)
    cropped = img_np[x_min:x_max+1, y_min:y_max+1]

    # Resize while keeping aspect ratio & pad to 28x28
    img_pil = Image.fromarray(cropped)
    img_pil = ImageOps.pad(img_pil, (28, 28), color=255)
    img_pil = img_pil.filter(ImageFilter.SHARPEN)

    # Normalize
    img_np = np.array(img_pil).reshape(1, 28, 28, 1) / 255.0

    # Predict
    prediction = model.predict(img_np)
    label_index = np.argmax(prediction)
    label = label_map[label_index]

    # Show and speak
    result_label.config(text=f"Prediction: {label}")
    speak_result(label)

# Buttons
btn_predict = tk.Button(window, text="Predict 🎯", command=predict)
btn_predict.pack(pady=5)

btn_clear = tk.Button(window, text="Clear 🧹", command=clear_canvas)
btn_clear.pack(pady=5)

result_label = tk.Label(window, text="Draw and Predict", font=("Helvetica", 16))
result_label.pack(pady=10)

window.mainloop()
