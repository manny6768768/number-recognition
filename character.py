import tkinter as tk
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image, ImageDraw

# =====================
# CONFIG
# =====================
CANVAS_SIZE = 280
IMG_SIZE = 28
BRUSH_SIZE = 6
MODEL_PATH = "emnist_model.h5"

# EMNIST ByClass labels (62 classes)
LABELS = (
    list("0123456789") +
    list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") +
    list("abcdefghijklmnopqrstuvwxyz")
)

# =====================
# LOAD MODEL
# =====================
model = load_model(MODEL_PATH)

# =====================
# GUI SETUP
# =====================
root = tk.Tk()
root.title("Handwritten Character Recognition")
root.geometry("400x500")
root.resizable(False, False)

phrase = ""

phrase_label = tk.Label(root, text="", font=("Arial", 14))
phrase_label.pack(pady=10)

canvas = tk.Canvas(root, width=CANVAS_SIZE, height=CANVAS_SIZE, bg="white")
canvas.pack(pady=20)

# =====================
# DRAW STATE
# =====================
last_x, last_y = None, None
canvas_image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), 255)
canvas_draw = ImageDraw.Draw(canvas_image)

# =====================
# DRAW FUNCTIONS
# =====================
def start_draw(event):
    global last_x, last_y
    last_x, last_y = event.x, event.y

def draw(event):
    global last_x, last_y
    if last_x is None:
        last_x, last_y = event.x, event.y
        return

    canvas.create_line(
        last_x, last_y,
        event.x, event.y,
        width=BRUSH_SIZE,
        fill="black",
        capstyle=tk.ROUND,
        smooth=True
    )

    canvas_draw.line(
        (last_x, last_y, event.x, event.y),
        fill=0,
        width=BRUSH_SIZE
    )

    last_x, last_y = event.x, event.y

def stop_draw(event):
    global last_x, last_y
    last_x, last_y = None, None

# =====================
# CANVAS UTILS
# =====================
def clear_canvas_image():
    global canvas_image, canvas_draw
    canvas.delete("all")
    canvas_image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), 255)
    canvas_draw = ImageDraw.Draw(canvas_image)

def reset():
    global phrase
    phrase = ""
    phrase_label.config(text=phrase)
    clear_canvas_image()

def add_space():
    global phrase
    phrase += " "
    phrase_label.config(text=phrase)

# =====================
# PREPROCESSING
# =====================
def preprocess_image(image):
    img = np.array(image)
    img = 255 - img  # invert

    img = img > 30
    coords = np.column_stack(np.where(img))

    if coords.size == 0:
        return None

    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0)

    img = img[y0:y1+1, x0:x1+1].astype(np.uint8) * 255
    img = Image.fromarray(img)

    # Resize preserving aspect ratio
    img.thumbnail((20, 20), Image.Resampling.LANCZOS)
    
    # Center it in 28x28
    new_img = Image.new('L', (IMG_SIZE, IMG_SIZE), 0)
    paste_x = (IMG_SIZE - img.width) // 2
    paste_y = (IMG_SIZE - img.height) // 2
    new_img.paste(img, (paste_x, paste_y))
    
    img = np.array(new_img) / 255.0
    
    # Flip both vertically and horizontally to match EMNIST orientation
    img = np.flipud(img)
    img = np.fliplr(img)
    
    img = img.reshape(1, IMG_SIZE, IMG_SIZE, 1)

    return img
# =====================
# PREDICTION
# =====================
def predict_character(image):
    processed = preprocess_image(image)
    if processed is None:
        return ""

    predictions = model.predict(processed, verbose=0)
    idx = int(np.argmax(predictions[0]))

    if idx >= len(LABELS):
        return "?"

    return LABELS[idx]

def on_submit():
    global phrase
    char = predict_character(canvas_image)
    phrase += char
    phrase_label.config(text=phrase)
    clear_canvas_image()

# =====================
# BUTTONS
# =====================
tk.Button(root, text="Submit", command=on_submit).pack(padx=20)
tk.Button(root, text="Delete", command=reset).pack(padx=20)
tk.Button(root, text="Space", command=add_space).pack(padx=20)

# =====================
# EVENTS
# =====================
canvas.bind("<Button-1>", start_draw)
canvas.bind("<B1-Motion>", draw)
canvas.bind("<ButtonRelease-1>", stop_draw)

root.mainloop()