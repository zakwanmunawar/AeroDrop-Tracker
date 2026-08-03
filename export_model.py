from ultralytics import YOLO

# 1. Load the model you want to export
model = YOLO("best.pt")

# 2. Export to ONNX format for edge deployment
print("Starting ONNX export...")
success = model.export(format="onnx")
print(f"Export successful: {success}")