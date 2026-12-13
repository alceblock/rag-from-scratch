"""
Check RAM available.
"""
import psutil

memory = psutil.virtual_memory()

print(f"RAM total: {memory.total / (1024**3):.2f} GB")
print(f"RAM available: {memory.available / (1024**3):.2f} GB")
print(f"RAM used: {memory.used / (1024**3):.2f} GB")
print(f"Percentage of RAM used: {memory.percent}%")