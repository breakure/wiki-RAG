import os

model_dir = os.environ["MODEL_DIR"]
model_path = os.path.join(model_dir, "model.bin")
print(model_path)