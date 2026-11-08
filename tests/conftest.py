import os

# The API tests run with a fake model, so they need neither the checkpoint nor the dataset.
os.environ.setdefault("MOCK", "1")
